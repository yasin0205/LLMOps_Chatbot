# =====================================================================
# WHAT THIS FILE IS
# The RAG app as a LangGraph graph WITH guardrails (app/rag_workflow_with_guardrails.py).
# It is rag_workflow.py plus three guard nodes (from guardrails.py) and two fallback nodes.
# Other scripts import it:  graph  (for example generate_eval_dataset.py runs every golden question through it).
#
# FLOW OF THE WHOLE SYSTEM
#
#   {"query": "your question"}
#      |
#      v
#   START
#      v
#   input_guardrail ----ok----------> retrieve
#      |  (jailbreak, personal data, topic)      |
#      |                                         v
#      |                                  retrieval_guardrail ----ok----> augmentation
#      |                                   (prompt injection)                  |
#      |                                         |                             v
#      |                                         |                        generation
#      |                                         |                             |
#      |                                         |                             v
#      |                                         |                       output_guardrail ----ok----> END
#      |                                         |                        (relevancy)
#      |                                         |                             |
#      +--exception--> error_fallback <--exception-------------------------------+   (from any of the three guards)
#      +--refrain----> soft_fallback  <--refrain----------------------------------+   (from any of the three guards)
#                          |
#                          v
#                         END
#
#   result["response"] is either the real answer, or one of the two fallback messages.
#
# WHAT THE THREE GUARDRAIL STATUSES MEAN
#   "ok"        -> the guard passed. The graph goes on to the next step.
#   "exception" -> a validator raised a ValidationError (jailbreak, off-topic question, prompt injection in the context).
#                  The graph goes to error_fallback and the user sees CRITICAL_FALLBACK_MESSAGE.
#   "refrain"   -> the guard returned validation_passed = False without raising (for example an irrelevant answer, or no documents
#                  retrieved). The graph goes to soft_fallback and the user sees SOFT_FALLBACK_MESSAGE.
#
# STATE AFTER EACH STEP (the shared clipboard)
#   input            -> query
#   input_guardrail  -> + guardrail_status / guardrail_stage / guardrail_message   (query is replaced by the redacted text if personal data was found)
#   retrieve         -> + retrieved_docs, context
#   retrieval_guardrail -> guardrail_* updated
#   augmentation     -> + prompt
#   generation       -> + response
#   output_guardrail -> guardrail_* updated
#   a fallback node  -> response = the fallback message, retrieved_docs = the docs so far (or [])
#
# THINGS TO KNOW
#   1. The system prompt is fetched from Langfuse ONCE, when this file is imported. A running app does not see a label change
#      (for example a new "production" version) until it is restarted. To pick up changes, call langfuse.get_prompt(...) inside
#      augmentation() instead; the SDK caches it for 60 seconds, so it is cheap.
#   2. The guard nodes call asyncio.run(...). This works in plain scripts (your evaluation pipeline), but it fails inside a running
#      event loop (a Jupyter notebook, an async web server, or graph.ainvoke). For those, make the nodes "async def" and use await.
#   3. Only guardrails' ValidationError is caught. Any other error inside a validator (for example an OpenAI timeout) is not caught
#      and stops graph.invoke. See the note at input_guardrail_node.
#   4. Off-topic questions and jailbreaks end in the CRITICAL message ("Something went wrong ... try again"), which hides the real
#      reason and suggests retrying. A clearer message per reason would be better for users.
#   5. Cost and delay: a normal question can make about 9 LLM calls (3 input guard, up to k for contextual compression, 1 retrieval guard,
#      1 answer, 1 relevancy check).
#   6. In the evaluation pipeline, a golden question that is blocked gets the fallback message as its actual_output and an empty
#      retrieval_context. That lowers (or breaks) the metrics for that test case. Check state["guardrail_status"] to count or skip those cases.
#   7. Raw user text is written to Langfuse before it is redacted (input=query). If personal data must not be stored, mask it in tracing too.
# =====================================================================

# asyncio runs the async guard functions from normal (sync) code
import asyncio
# logging pieces: used to print guardrail events with the time
from logging import getLogger, StreamHandler, Formatter, INFO
# TypedDict describes the state (the shared clipboard); Literal limits a value to exact choices
from typing import TypedDict, Literal

# ValidationError = the error Guardrails raises when a validator with on_fail="exception" fails
from guardrails.errors import ValidationError
# Document = LangChain's container: .page_content (the text) + .metadata (a dict)
from langchain_core.documents import Document
# StrOutputParser turns the model's reply object into a plain string
from langchain_core.output_parsers import StrOutputParser
# ChatPromptTemplate builds a prompt with {placeholders} that are filled in later
from langchain_core.prompts import ChatPromptTemplate
# get_client = the Langfuse client (prompt loading and tracing)
from langfuse import get_client
# StateGraph builds the workflow; START and END are the special entry and exit points
from langgraph.graph import END, START, StateGraph

# from your own app package:
#   app_params -> the rag_app section of params.yaml (models, retriever settings, prompt label)
#   llm        -> the chat model that writes the answers
from app.clients import app_params, llm
# the three guard functions from guardrails.py (each is async and returns a ValidationOutcome)
from app.guardrails import validate_input, validate_output, validate_retrieval
# get_retriever = builds the retriever (with contextual compression if params.yaml switches it on)
from app.vector_store import get_retriever

# dedicated logger for the guardrailed graph -- same handler/format setup as
# app.clients, only the name differs so its records are attributable to this file
# getLogger(name) -> a logger with this name. The same name always returns the SAME logger object.
logger = getLogger(name="rag app with guardrails")
# A handler decides WHERE messages go. StreamHandler() prints to the screen (stderr by default).
handler = StreamHandler()
logger.addHandler(handler)
# setLevel -> the lowest level that is shown: DEBUG < INFO < WARNING < ERROR < CRITICAL
logger.setLevel(INFO)
# propagate=False -> do not also pass the messages to the root logger, so each message prints once
logger.propagate = False
# fmt placeholders: %(asctime)s time, %(name)s logger name, %(levelname)s level, %(message)s the text
formatter = Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(fmt=formatter)

# langfuse client
langfuse = get_client()

# load system prompt
# get_prompt(name, type, label) -> the saved prompt version with that label (see load_system_prompt.py for all options).
#   label=app_params.prompt_label -> from params.yaml (rag_app.prompt_label, "production"). A version with that label must exist,
#   or this line fails when the file is imported.
# NOTE: this runs ONCE at import (see "things to know" 1).

system_prompt = langfuse.get_prompt(
    name="rag_app_system_prompt",
    type="text",
    label=app_params.prompt_label
)


# The two messages the user can see when a guard stops the question.
# CRITICAL = a guard raised an exception (blocked for safety). SOFT = the result was not reliable enough.
CRITICAL_FALLBACK_MESSAGE = (
    "Something went wrong while processing your request and it could not be "
    "completed safely. Please try again in a moment."
)
SOFT_FALLBACK_MESSAGE = (
    "I couldn't produce a fully reliable answer to that question. Could you "
    "rephrase it or ask something more specific?"
)


# =====================================================================
# THE STATE (the shared clipboard)
# =====================================================================

class GuardrailedRAGState(TypedDict):

    query: str                        # the user's question (the input; replaced by the redacted text when personal data was found)
    retrieved_docs: list[Document]    # the chunks the retriever found
    context: str                      # those chunks joined into one text block
    prompt: ChatPromptTemplate        # the prompt template built by the augmentation node
    response: str                     # the final answer, or a fallback message
    guardrail_status: Literal["ok", "exception", "refrain"]    # the result of the LAST guard that ran (the router reads this)
    guardrail_stage: Literal["input", "retrieval", "output"]   # which guard produced that result
    guardrail_message: str            # the reason, for logs and Langfuse ("" when ok)


# =====================================================================
# THE APP NODES (the same three as rag_workflow.py)
# =====================================================================

# ---- Node: Retrieval ----
def retrieve(state: GuardrailedRAGState) -> dict:
    query = state["query"]
    # get_retriever() runs on every question, so the retriever (and the compressor) is rebuilt each time.
    # If this is slow, build it once at import, or cache it (functools.lru_cache on get_retriever).
    retriever = get_retriever()
    retrieved_docs = retriever.invoke(query)

    # join the text of the chunks, with a blank line between them
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    return {"retrieved_docs": retrieved_docs,
            "context": context}


# ---- Node: Augmentation ----
def augmentation(state: GuardrailedRAGState) -> dict:

    # The system message is the text from Langfuse. {context} and {query} are filled in later.
    # CAREFUL: ChatPromptTemplate treats {curly braces} in the text as placeholders. The current prompt has none.
    # If you ever add some, use system_prompt.get_langchain_prompt() or double the braces.
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt.prompt),
        ("human", "context: {context}\n\nquery: {query}")
    ])
    # links the generation this prompt feeds to the Langfuse prompt version,
    # powering the per-prompt-version metrics in the Langfuse UI
    prompt.metadata = {"langfuse_prompt": system_prompt}

    return {"prompt": prompt}


# ---- Node: Generation ----
def generation(state: GuardrailedRAGState) -> dict:

    query = state["query"]
    context = state["context"]
    prompt = state["prompt"]

    # prompt | llm | parser: fill the prompt, call the model, get plain text
    rag_chain = prompt | llm | StrOutputParser()
    response = rag_chain.invoke({"context": context, "query": query})

    return {"response": response}


# =====================================================================
# THE GUARD NODES
# Each guard node does the same four things:
#   1. opens a Langfuse "guardrail" observation, so the check shows up in the trace
#   2. runs the guard from guardrails.py
#   3. turns the result into guardrail_status / guardrail_stage / guardrail_message
#   4. writes the result (and a WARNING or ERROR level) to the Langfuse observation
# =====================================================================

# ---- Guard node 1: the question ----
def input_guardrail_node(state: GuardrailedRAGState) -> dict:
    query = state["query"]
    # langfuse.start_as_current_observation(...) -> a context manager. Everything inside the with-block is recorded as one observation.
    #   as_type="guardrail"  -> the observation type, shown as a guardrail in the Langfuse UI
    #                           (other types: "span", "generation", "event", "agent", "tool", "chain", "retriever", "evaluator", "embedding")
    #   name="validate-input" -> the label in the trace
    #   input=query          -> what is recorded as the input. NOTE: this is the RAW question, before any redaction.
    with langfuse.start_as_current_observation(
        as_type="guardrail",
        name="validate-input",
        input=query,
    ) as obs:
        try:
            # asyncio.run(...) runs the async guard function and waits for the result (fails inside a running event loop).
            outcome = asyncio.run(validate_input(query))
        except ValidationError as e:
            # A validator with on_fail="exception" failed (jailbreak or off-topic).
            # NOTE: only ValidationError is caught. Another error inside a validator (for example an OpenAI timeout) would stop the
            # whole graph. To fail safe instead, use  except Exception as e:  here and in the other two guard nodes.
            logger.error(f"[input_guardrail] exception: {e}")
            result = {
                "guardrail_status": "exception",
                "guardrail_stage": "input",
                "guardrail_message": str(e),
            }
            # obs.update(output=..., level=..., status_message=...) -> level "ERROR" or "WARNING" marks the observation in the Langfuse UI
            obs.update(output=result, level="ERROR", status_message=str(e))
            return result

        # The guard returned without raising, but something did not pass (a "refrain", "noop" or "fix" that failed).
        if not outcome.validation_passed:
            logger.warning(f"[input_guardrail] refrain: {outcome.error}")
            result = {
                "guardrail_status": "refrain",
                "guardrail_stage": "input",
                "guardrail_message": outcome.error or "Input failed validation.",
            }
            obs.update(output=result, level="WARNING", status_message=result["guardrail_message"])
            return result

        # LLMPII runs with on_fail="fix" -- when it redacts, validated_output
        # carries the PII-redacted query. Forward it so every downstream node
        # retrieves and generates against the redacted text, not the raw original.
        # (validated_output or query -> use the redacted question if there is one, otherwise the original)
        result = {
            "query": outcome.validated_output or query,
            "guardrail_status": "ok",
            "guardrail_stage": "input",
            "guardrail_message": "",
        }
        obs.update(output=result)
        return result


# ---- Guard node 2: the retrieved context ----
def retrieval_guardrail_node(state: GuardrailedRAGState) -> dict:
    context = state["context"]

    with langfuse.start_as_current_observation(
        as_type="guardrail",
        name="validate-retrieval",
        input=context,
    ) as obs:
        # An empty context (the retriever returned no docs) has nothing to
        # validate -- and the prompt-injection check would just be a wasted LLM
        # call -- so short-circuit straight to refrain.
        # (With contextual compression switched on, this also happens when the compressor finds nothing useful in any chunk.)
        if not context.strip():
            logger.warning("[retrieval_guardrail] refrain: no documents retrieved")
            result = {
                "guardrail_status": "refrain",
                "guardrail_stage": "retrieval",
                "guardrail_message": "No relevant documents were retrieved.",
            }
            obs.update(output=result, level="WARNING", status_message=result["guardrail_message"])
            return result

        try:
            # one LLM call that checks the whole joined context for hidden instructions
            outcome = asyncio.run(validate_retrieval(context))
        except ValidationError as e:
            # an injected instruction was found
            logger.error(f"[retrieval_guardrail] exception: {e}")
            result = {
                "guardrail_status": "exception",
                "guardrail_stage": "retrieval",
                "guardrail_message": str(e),
            }
            obs.update(output=result, level="ERROR", status_message=str(e))
            return result

        if not outcome.validation_passed:
            logger.warning(f"[retrieval_guardrail] refrain: {outcome.error}")
            result = {
                "guardrail_status": "refrain",
                "guardrail_stage": "retrieval",
                "guardrail_message": outcome.error or "Retrieved context failed validation.",
            }
            obs.update(output=result, level="WARNING", status_message=result["guardrail_message"])
            return result

        result = {
            "guardrail_status": "ok",
            "guardrail_stage": "retrieval",
            "guardrail_message": "",
        }
        obs.update(output=result)
        return result


# ---- Guard node 3: the answer ----
def output_guardrail_node(state: GuardrailedRAGState) -> dict:
    response = state["response"]
    query = state["query"]
    with langfuse.start_as_current_observation(
        as_type="guardrail",
        name="validate-output",
        input={"response": response, "query": query},
    ) as obs:
        try:
            # query is passed by name; the relevancy check compares the answer with it
            outcome = asyncio.run(validate_output(response, query=query))
        except ValidationError as e:
            logger.error(f"[output_guardrail] exception: {e}")
            result = {
                "guardrail_status": "exception",
                "guardrail_stage": "output",
                "guardrail_message": str(e),
            }
            obs.update(output=result, level="ERROR", status_message=str(e))
            return result

        # NOTE: any "not passed" ends here, including the "noop" ReadingTime check, so a very long answer can end in the soft fallback.
        if not outcome.validation_passed:
            logger.warning(f"[output_guardrail] refrain: {outcome.error}")
            result = {
                "guardrail_status": "refrain",
                "guardrail_stage": "output",
                "guardrail_message": outcome.error or "Response failed validation.",
            }
            obs.update(output=result, level="WARNING", status_message=result["guardrail_message"])
            return result

        result = {
            "guardrail_status": "ok",
            "guardrail_stage": "output",
            "guardrail_message": "",
        }
        obs.update(output=result)
        return result


# =====================================================================
# THE ROUTER AND THE FALLBACK NODES
# =====================================================================

# The routing function for add_conditional_edges: it reads the status the last guard wrote and returns it.
# The graph then follows the edge with that name ("ok", "exception" or "refrain").
# (The return type could be Literal["ok", "exception", "refrain"], which is more exact than str.)
def guardrail_router(state: GuardrailedRAGState) -> str:
    return state["guardrail_status"]


# The end of the line for "exception": log the reason and answer with the CRITICAL message.
# It also returns retrieved_docs ([] if the graph stopped before retrieval), so the key always exists.
# generate_eval_dataset.py reads final_state["retrieved_docs"], and would fail without it.
def error_fallback_node(state: GuardrailedRAGState) -> dict:
    logger.error(
        f"[error_fallback] stage={state.get('guardrail_stage')} "
        f"message={state.get('guardrail_message')}"
    )
    return {
        "response": CRITICAL_FALLBACK_MESSAGE,
        "retrieved_docs": state.get("retrieved_docs", []),
    }


# The end of the line for "refrain": log the reason and answer with the SOFT message.
def soft_fallback_node(state: GuardrailedRAGState) -> dict:
    logger.warning(
        f"[soft_fallback] stage={state.get('guardrail_stage')} "
        f"message={state.get('guardrail_message')}"
    )
    return {
        "response": SOFT_FALLBACK_MESSAGE,
        "retrieved_docs": state.get("retrieved_docs", []),
    }


# =====================================================================
# BUILD THE GRAPH
# =====================================================================

# create the graph
# StateGraph needs the state class, so it knows which fields exist
graph_builder = StateGraph(GuardrailedRAGState)

# add_node(name, function): the name is used in the edges, the function is what runs.
graph_builder.add_node("input_guardrail", input_guardrail_node)
graph_builder.add_node("retrieve", retrieve)
graph_builder.add_node("retrieval_guardrail", retrieval_guardrail_node)
graph_builder.add_node("augmentation", augmentation)
graph_builder.add_node("generation", generation)
graph_builder.add_node("output_guardrail", output_guardrail_node)
graph_builder.add_node("error_fallback", error_fallback_node)
graph_builder.add_node("soft_fallback", soft_fallback_node)

# add_edge(from, to): a fixed step. The graph always goes from "from" to "to".
graph_builder.add_edge(START, "input_guardrail")

# add_conditional_edges(source, routing_function, path_map): a branch.
#   After "input_guardrail" runs, guardrail_router(state) returns "ok", "exception" or "refrain".
#   path_map says where each answer leads. A value that is not in the map raises an error.
graph_builder.add_conditional_edges(
    "input_guardrail",
    guardrail_router,
    {"ok": "retrieve", "exception": "error_fallback", "refrain": "soft_fallback"},
)

graph_builder.add_edge("retrieve", "retrieval_guardrail")

graph_builder.add_conditional_edges(
    "retrieval_guardrail",
    guardrail_router,
    {"ok": "augmentation", "exception": "error_fallback", "refrain": "soft_fallback"},
)

graph_builder.add_edge("augmentation", "generation")
graph_builder.add_edge("generation", "output_guardrail")

graph_builder.add_conditional_edges(
    "output_guardrail",
    guardrail_router,
    {"ok": END, "exception": "error_fallback", "refrain": "soft_fallback"},
)

# both fallbacks end the run
graph_builder.add_edge("error_fallback", END)
graph_builder.add_edge("soft_fallback", END)

# compile() checks the graph and turns it into a runnable app. This `graph` is what other files import.
# Extra argument: compile(checkpointer=...) saves state between runs (for memory / resuming).
# To see the diagram as text:  print(graph.get_graph().draw_mermaid())
graph = graph_builder.compile()