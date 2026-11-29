# =====================================================================
# WHAT THIS FILE IS
# The RAG app as a LangGraph graph, WITHOUT guardrails (the app/rag_workflow.py module).
# It is the plain version of rag_workflow_with_guardrails.py: the same retrieve -> augmentation -> generation steps,
# but no guard nodes and no fallback messages. Other scripts import it:  graph
# (generate_eval_dataset.py runs every golden question through it, so your evaluation scores describe THIS version).
#
# FLOW OF THE WHOLE SYSTEM
#
#   At import time:
#     app.clients      -> load_dotenv (API keys), app_params, llm
#     app.vector_store -> the Chroma store and get_retriever()
#     langfuse.get_prompt(...) -> the system prompt, fetched ONCE
#
#   On every question (graph.invoke):
#
#   {"query": "your question"}
#      |
#      v
#   START
#      v
#   retrieve        get_retriever() -> the top k chunks (trimmed by contextual compression if switched on) -> context
#      v
#   augmentation    system prompt (from Langfuse) + "context: ... query: ..." -> the prompt template
#      v
#   generation      prompt | llm | StrOutputParser  -> the answer text
#      v
#   END
#      v
#   result["response"]   (result also keeps query, retrieved_docs, context, prompt)
#
# STATE AFTER EACH STEP (the shared clipboard)
#   input         -> query
#   retrieve      -> query, retrieved_docs, context
#   augmentation  -> + prompt
#   generation    -> + response
#
# HOW IT DIFFERS FROM rag_workflow_with_guardrails.py
#   - no input, retrieval or output guard nodes, and no fallback nodes. A jailbreak, an off-topic question or an injected
#     instruction in a document goes straight through.
#   - no logger.
#   - augmentation does not set prompt.metadata = {"langfuse_prompt": system_prompt}. That line links the generation to the
#     Langfuse prompt version for the per-version metrics in the Langfuse UI. Add it here if you want the same links.
#   - the state has no guardrail_* fields.
#   Evaluation (generate_eval_dataset.py) runs on this unguarded graph, while the guarded graph may be what runs in production.
#   So the scores do not include the effect of the guards (blocked questions, fallback messages).
#
# THINGS TO KNOW
#   1. The system prompt is fetched from Langfuse ONCE, when this file is imported. A running app does not see a label change
#      (for example a new "production" version) until it is restarted. To pick up changes, call langfuse.get_prompt(...) inside
#      augmentation() instead; the SDK caches it for 60 seconds, so it is cheap.
#   2. The label comes from params.yaml (rag_app.prompt_label, "production"). A version with that label must exist, or importing this file
#      fails. (Earlier, the versioning script only put the label "staging" on versions.)
#   3. The order of the imports matters: load_dotenv runs inside app.clients, so it must be imported BEFORE get_client() is called.
#      get_client() reads the Langfuse keys from the environment.
#   4. Nothing here sends the LangChain steps (retrieval, prompt, LLM call) to Langfuse. Tracing only happens if the caller adds a handler,
#      for example:
#          from langfuse.langchain import CallbackHandler
#          graph.invoke({"query": "..."}, config={"callbacks": [CallbackHandler()]})
#   5. get_retriever() runs on every question, so the retriever (and the compressor) is rebuilt each time.
#   6. If the vector store is empty (nothing was ingested yet, see vector_store.py), retrieved_docs is empty, the context is an empty
#      string, and the LLM is asked to answer from nothing. The system prompt tells it to say "I don't know".
# =====================================================================

# TypedDict describes the state (the shared clipboard): a dict with fixed keys and types
from typing import TypedDict

# Document = LangChain's container: .page_content (the text) + .metadata (a dict)
from langchain_core.documents import Document
# StrOutputParser turns the model's reply object (AIMessage) into a plain string
from langchain_core.output_parsers import StrOutputParser
# ChatPromptTemplate builds a prompt with {placeholders} that are filled in later
from langchain_core.prompts import ChatPromptTemplate
# get_client = the Langfuse client (used here to load the system prompt)
from langfuse import get_client
# StateGraph builds the workflow; START and END are the special entry and exit points
from langgraph.graph import END, START, StateGraph

# from your own app package:
#   app_params -> the rag_app section of params.yaml (prompt label, k, models, ...)
#   llm        -> the chat model that writes the answers
from app.clients import app_params, llm
# get_retriever = builds the retriever from the settings in params.yaml
from app.vector_store import get_retriever

# langfuse client
# Returns the Langfuse client. It reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST from the environment
# (which app.clients has already loaded from .env).
langfuse = get_client()

# load system prompt
# get_prompt(name, type, label) -> the saved prompt version with that label (see load_system_prompt.py for all options:
#   version=..., fallback=..., cache_ttl_seconds=..., max_retries=...).
#   name  -> the prompt name, exactly as it was created
#   type  -> "text" (one string)
#   label -> from params.yaml (rag_app.prompt_label): "production", "staging" or "latest"
# The result is a prompt OBJECT. The text is system_prompt.prompt.
system_prompt = langfuse.get_prompt(
    name="rag_app_system_prompt",
    type="text",
    label=app_params.prompt_label
)


# =====================================================================
# THE STATE (the shared clipboard)
# =====================================================================

# Each field is one named slot. Nodes return only the slots they changed.
# A returned key OVERWRITES the old value by default (it does not append).
class RAGState(TypedDict):

    query: str                        # the user's question (the only input you give)
    retrieved_docs: list[Document]    # the chunks the retriever found
    context: str                      # those chunks joined into one text block
    prompt: ChatPromptTemplate        # the prompt template built by the augmentation node
    response: str                     # the final answer from the LLM


# =====================================================================
# THE NODES
# A node is a normal function: it receives the state and returns a dict with only the keys it changed.
# =====================================================================

# ---- Node 1: Retrieval ----
def retrieve(state: RAGState) -> dict:
    # read the question from the state
    query = state["query"]
    # builds the retriever from params.yaml (search type, k, contextual compression) on every question
    retriever = get_retriever()
    # embeds the query, searches Chroma, and returns the top k Documents (trimmed ones when compression is on).
    # The list can be shorter than k, or empty.
    retrieved_docs = retriever.invoke(query)

    # join the text of the chunks, with a blank line between them
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    # these two keys are added to the state
    return {"retrieved_docs":retrieved_docs,
            "context":context}



# ---- Node 2: Augmentation ----
def augmentation(state: RAGState) -> dict:

    # from_messages takes a list of (role, text) pairs.
    # Roles: "system" (rules for the model), "human" (the user), "ai" (a previous model reply).
    # The system message is the text from Langfuse. {context} and {query} are placeholders, filled in later when the chain is invoked.
    # CAREFUL: ChatPromptTemplate treats {curly braces} in the text as placeholders. The current prompt has none.
    # If you ever add some (for example a JSON example), use system_prompt.get_langchain_prompt() or double the braces.
    # Other options: ChatPromptTemplate.from_template("...") for a single message,
    #                MessagesPlaceholder("history") to insert earlier chat messages.
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt.prompt),
        ("human", "context: {context}\n\nquery: {query}")
    ])

    # save the prompt into the state
    return {"prompt": prompt}



# ---- Node 3: Generation ----
def generation(state: RAGState) -> dict:

    # read what earlier nodes saved in the state
    query = state["query"]
    context = state["context"]
    prompt = state["prompt"]

    # The | operator chains steps, left to right:
    #   prompt            -> fills {context} and {query} and makes the messages
    #   llm               -> sends the messages to the model (the shared llm from clients.py), returns an AIMessage
    #   StrOutputParser() -> pulls out the text, so you get a plain str
    rag_chain = prompt | llm | StrOutputParser()
    # The dict keys must match the placeholder names in the prompt.
    # Other ways to run a chain: .stream({...}) to get the answer piece by piece,
    #                            .batch([{...}, {...}]) for several questions, .ainvoke({...}) for async.
    response = rag_chain.invoke({"context":context, "query":query})

    return {"response":response}



# =====================================================================
# BUILD THE GRAPH
# =====================================================================

# create the graph
# StateGraph needs the state class, so it knows which fields exist
graph_builder = StateGraph(RAGState)

# add_node(name, function): the name is used in the edges, the function is what runs.
graph_builder.add_node("retrieve", retrieve)
graph_builder.add_node("augmentation", augmentation)
graph_builder.add_node("generation", generation)

# add_edge(from, to): run "to" after "from" finishes. This creates the fixed order:
# START -> retrieve -> augmentation -> generation -> END
graph_builder.add_edge(START,"retrieve")
graph_builder.add_edge("retrieve","augmentation")
graph_builder.add_edge("augmentation","generation")
graph_builder.add_edge("generation",END)

# compile() checks the graph and turns it into a runnable app. This `graph` is what other files import.
# Use it like:  result = graph.invoke({"query": "..."})   (result["response"] is the answer, result["context"] is what the LLM saw)
# Extra argument: compile(checkpointer=...) saves state between runs (for memory / resuming).
# To see the diagram as text:  print(graph.get_graph().draw_mermaid())
graph = graph_builder.compile()