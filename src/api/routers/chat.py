# =====================================================================
# WHAT THIS FILE IS
# api/routers/chat.py: the endpoints your users call.
#   POST /chat        asks a question and gets the answer back (streamed as plain text)
#   GET  /chat/files  lists the transcript files that are in the knowledge base
#
# FLOW OF POST /chat
#
#   client:  POST /chat  {"query": "What is contextual recall?", "session_id": "demo-1"}
#      |
#      v
#   FastAPI checks the body against ChatRequest (schemas.py)
#      |
#      v
#   Langfuse: open a root span "chat-response" (input = the question) and attach the session id to the trace
#      |
#      v
#   graph.invoke({"query": ...}, config={"callbacks": [langfuse_handler], "run_name": "rag-graph"})
#      |     the GUARDED graph: input guard -> retrieve -> retrieval guard -> augmentation -> generation -> output guard
#      |     (or a fallback message when a guard stops it). The callback handler sends every LangChain step to Langfuse.
#      |     an unexpected error -> the span is marked ERROR and the client gets HTTP 500 "Failed to process chat request."
#      v
#   result["response"]  (the real answer, or a fallback message; this key is set on every path)
#      |
#      v
#   Langfuse: the root span gets the response as its output
#      |
#      v
#   StreamingResponse: the text is sent back word by word (media type text/plain)
#
# THINGS TO KNOW
#   - The graph runs to the END first. Only then is the text streamed, with a 20 ms pause per word, to look like typing.
#     It is not real token streaming, and it cannot be: the output guard must see the complete answer before any of it is shown.
#     The pause adds time: a 300-word answer takes about 6 extra seconds. Lower or remove the sleep to speed it up.
#   - chat() is a normal "def", not "async def". FastAPI then runs it in a worker thread. That matters: the guard nodes call asyncio.run(),
#     which only works when no event loop is running in the thread. If you change chat() to "async def", the guards fail.
#   - Only the guarded graph is served here. The plain graph (app/rag_workflow.py) is used for evaluation and in the debug endpoint.
#   - The root span records the RAW question (input=request.query), before any personal data is redacted.
#   - session_id only groups the traces in Langfuse. It gives no chat memory.
#   - No key and no rate limit on these endpoints. Each question makes about 9 LLM calls.
# =====================================================================

# re splits the file names for natural sorting; time makes the pause between words; Iterator is a type hint; Path handles file names
import re
import time
from collections.abc import Iterator
from pathlib import Path

# APIRouter = a group of endpoints; HTTPException = stops the request with an HTTP error; status = named HTTP status codes
from fastapi import APIRouter, HTTPException, status
# StreamingResponse = sends the body piece by piece, from a generator
from fastapi.responses import StreamingResponse
# get_client = the Langfuse client
# propagate_attributes = sets attributes (session id, trace name, ...) on every observation created inside its with-block
from langfuse import get_client, propagate_attributes
# CallbackHandler = sends the LangChain / LangGraph steps to Langfuse as nested observations
from langfuse.langchain import CallbackHandler

# from the app package: the shared logger, the guarded graph, the rag_app settings and the vector store
from app.clients import logger
from app.rag_workflow_with_guardrails import graph
from app.vector_store import app_params, vs

# the request and response shapes
from api.schemas import ChatRequest, UploadedFilesResponse

# APIRouter(prefix, tags): every endpoint below starts with /chat, and shows under the group "chat" on /docs
router = APIRouter(prefix="/chat", tags=["chat"])

# the Langfuse client, and one callback handler that is reused for all requests.
# The handler attaches to the Langfuse span that is current when the graph runs, so each request still gets its own trace.
langfuse = get_client()
langfuse_handler = CallbackHandler()


# A generator: each `yield` sends one piece to the client.
# It splits the text at every space and sends the words one by one, with a short pause.
# (The last piece also ends with a space. A newline inside a word is kept as it is.)
def stream_response(text: str) -> Iterator[str]:
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.02)


# @router.post("") -> POST on the router's prefix, so the path is /chat
@router.post("")
def chat(request: ChatRequest) -> StreamingResponse:
    # Serves the guardrailed graph (app/rag_workflow_with_guardrails.py):
    # input/retrieval/output guardrail nodes wrapped around retrieve ->
    # augmentation -> generation, with canned fallback messages on a trip.
    # The plain graph (app/rag_workflow.py) is kept for evaluation only.
    #
    # Root span sets explicit input/output for Langfuse instead of letting
    # the raw graph state become the trace I/O -- that state carries
    # non-serializable objects (e.g. ChatPromptTemplate) and internal fields
    # no one needs to see at the trace level.
    # start_as_current_observation(...) -> a context manager; everything inside the with-block is recorded under this span.
    #   as_type="span" -> the observation type. name -> the label in the trace. input -> what is recorded as the input.
    with langfuse.start_as_current_observation(
        as_type="span",
        name="chat-response",
        input=request.query,
    ) as root_span:
        # propagate_attributes(...) -> the values are added to every observation created inside this block
        #   session_id  -> groups traces of one conversation in Langfuse (None when the client did not send one)
        #   trace_name  -> the name of the whole trace
        # Other attributes you can set: user_id=..., tags=[...], metadata={...}, version=...
        with propagate_attributes(
            session_id=request.session_id,
            trace_name="chat-response",
        ):
            try:
                # graph.invoke(input, config):
                #   "callbacks" -> the Langfuse handler, so the retrieval, prompt and LLM steps show up in the trace
                #   "run_name"  -> the name of the graph run in the trace
                result = graph.invoke(
                    {"query": request.query},
                    config={"callbacks": [langfuse_handler], "run_name": "rag-graph"},
                )
            except Exception as e:
                # An unexpected error (for example an OpenAI timeout inside a guard). Log it, mark the span, and answer with HTTP 500.
                # `from e` keeps the original error attached for debugging. The client only sees the short message.
                logger.error(f"[chat] graph invocation failed: {e}")
                root_span.update(level="ERROR", status_message=str(e))
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to process chat request.",
                ) from e
        # the answer, or a fallback message from a guard
        response_text = result["response"]
        root_span.update(output=response_text)
    # StreamingResponse(generator, media_type): "text/plain" is plain text. For browser Server-Sent Events you would use "text/event-stream".
    return StreamingResponse(stream_response(response_text), media_type="text/plain")


# Makes "2.txt" come before "10.txt". re.split(r"(\d+)", "10.txt") gives ["", "10", ".txt"]; the digit parts become numbers,
# so the list compares number against number and text against text.
def natural_sort_key(filename: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", filename)]


# GET /chat/files: which transcript files are in the knowledge base.
# response_model=UploadedFilesResponse -> the answer always has this shape (and /docs shows it).
@router.get("/files", response_model=UploadedFilesResponse)
def list_uploaded_files() -> UploadedFilesResponse:
    try:
        # vs.get(include=["metadatas"]) -> the metadata of ALL stored chunks (it can be large when the store is big)
        records = vs.get(include=["metadatas"])
    except Exception as e:
        logger.error(f"[chat] failed to read vector store: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve uploaded files.",
        ) from e
    # a set { ... } keeps each file name once (many chunks come from the same file); the key sorts them naturally.
    # Path(meta["source"]).name -> only the file name, without any folder.
    filenames = sorted(
        {
            Path(meta["source"]).name
            for meta in records["metadatas"]
            if meta and meta.get("source")
        },
        key=natural_sort_key,
    )
    return UploadedFilesResponse(
        collection=app_params.collection_name,
        unique_files=len(filenames),
        filenames=filenames,
    )