# =====================================================================
# WHAT THIS FILE IS
# api/routers/debug.py: two endpoints for YOU, not for users. They run the RAG app and return the WHOLE final state of the
# graph, so you can see what happened inside: the retrieved chunks, the context, the full prompt, the answer and, for the
# guarded graph, what the guards decided.
#   POST /internal/debug/rag                   the plain graph (no guards)
#   POST /internal/debug/rag_with_guardrails   the guarded graph (the one /chat serves)
# Both need the header X-Admin-Key (see security.py). The router adds the check to every endpoint at once.
#
# FLOW
#
#   POST /internal/debug/rag_with_guardrails  {"query": "..."}      (header: X-Admin-Key)
#      |
#      v
#   require_admin_key (security.py)   wrong or missing key -> 401
#      |
#      v
#   guardrailed_graph.invoke({"query": ...})
#      |
#      v
#   _common_state(state)   picks the shared keys out of the final state and makes them JSON-friendly
#      |                   (chunks -> SerializedDocument, the prompt object -> text)
#      v
#   DebugGuardrailedRAGStateResponse(... + guardrail_status / stage / message)
#
# WHEN TO USE THEM
#   - an answer looks wrong: check retrieved_docs and context. Was the right information retrieved?
#   - a question gets a fallback message: check guardrail_stage and guardrail_message to see which guard stopped it and why.
#   - compare the two endpoints on the same question to see what the guards change.
#   Try them on the /docs page (fill the x-admin-key box), or with curl.
#
# THINGS TO KNOW
#   - The responses contain the full prompt, including your system prompt, and the retrieved text. That is why they need the admin key. Keep it that way.
#   - These endpoints are NOT traced to Langfuse (no callback handler is passed), unlike /chat.
#   - They are normal "def" functions, which FastAPI runs in a worker thread. The guard nodes call asyncio.run(), which only works there.
#   - Each call costs the same as a normal question: about 9 LLM calls for the guarded graph.
#   - When a guard stops the graph early, the later keys are missing from the state, so they come back as null (or an empty list).
# =====================================================================

# APIRouter = a group of endpoints; Depends = run a function before the endpoint;
# HTTPException = stops the request with an HTTP error; status = named HTTP status codes
from fastapi import APIRouter, Depends, HTTPException, status
# Document = LangChain's container: .page_content (the text) + .metadata (a dict)
from langchain_core.documents import Document

# the shared logger
from app.clients import logger
# the two graphs, with names that say which is which:
#   app.rag_workflow                    -> the plain graph (no guards)
#   app.rag_workflow_with_guardrails    -> the guarded graph
from app.rag_workflow import graph as plain_graph
from app.rag_workflow_with_guardrails import graph as guardrailed_graph

# the request and response shapes
from api.schemas import (
    ChatRequest,
    DebugGuardrailedRAGStateResponse,
    DebugRAGStateResponse,
    SerializedDocument,
)
# the admin key check
from api.security import require_admin_key

# APIRouter(prefix, tags, dependencies):
#   prefix       -> every endpoint starts with /internal/debug
#   tags         -> the group name on /docs
#   dependencies -> the checks that run before EVERY endpoint of this router: here the admin key
router = APIRouter(
    prefix="/internal/debug",
    tags=["debug"],
    dependencies=[Depends(require_admin_key)],
)


# Turns LangChain Documents into SerializedDocument objects (which can be sent as JSON).
# `docs or []` -> a missing list (None) becomes an empty list.
def _serialize_docs(docs: list[Document] | None) -> list[SerializedDocument]:
    return [
        SerializedDocument(page_content=d.page_content, metadata=d.metadata)
        for d in (docs or [])
    ]


def _common_state(state: dict) -> dict:
    # Pull the shared RAG-state keys out of whatever the graph produced.
    # Nodes that didn't run simply leave their keys absent -> None / [].
    # state.get(key) returns None when the key is missing (instead of raising an error).
    prompt = state.get("prompt")
    return {
        "query": state.get("query", ""),
        "retrieved_docs": _serialize_docs(state.get("retrieved_docs")),
        "context": state.get("context"),
        # str(prompt) -> the prompt template as text (the object itself cannot be turned into JSON)
        "prompt": str(prompt) if prompt is not None else None,
        "response": state.get("response"),
    }


# response_model=DebugRAGStateResponse -> the answer is checked against this class, and /docs shows it
@router.post("/rag", response_model=DebugRAGStateResponse)
def debug_rag(request: ChatRequest) -> DebugRAGStateResponse:
    # Runs the plain retrieve -> augmentation -> generation graph (no guardrails)
    # and returns its complete final state as a validated, non-streamed payload.
    try:
        state = plain_graph.invoke({"query": request.query})
    except Exception as e:
        # any error becomes HTTP 500 with a short message; the details go to the log
        logger.error(f"[debug] plain graph invocation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to run the RAG graph.",
        ) from e
    # ** unpacks the dict into keyword arguments: query=..., retrieved_docs=..., and so on
    return DebugRAGStateResponse(**_common_state(state))


@router.post("/rag_with_guardrails", response_model=DebugGuardrailedRAGStateResponse)
def debug_rag_with_guardrails(
    request: ChatRequest,
) -> DebugGuardrailedRAGStateResponse:
    # Runs the guardrailed graph (the one the /chat endpoint serves) and returns
    # its complete final state, including the guardrail status/stage/message.
    try:
        state = guardrailed_graph.invoke({"query": request.query})
    except Exception as e:
        logger.error(f"[debug] guardrailed graph invocation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to run the guardrailed RAG graph.",
        ) from e
    # the shared keys, plus the three guardrail fields
    return DebugGuardrailedRAGStateResponse(
        **_common_state(state),
        guardrail_status=state.get("guardrail_status"),
        guardrail_stage=state.get("guardrail_stage"),
        guardrail_message=state.get("guardrail_message"),
    )