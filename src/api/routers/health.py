# =====================================================================
# WHAT THIS FILE IS
# api/routers/health.py: two endpoints that tell you whether the app works.
#   GET /health               "is the app running?"       (does nothing except answer)
#   GET /health/dependencies  "do the parts it needs work?" (really calls the LLM and the retriever)
#
# FLOW OF GET /health/dependencies
#
#   request
#      |
#      v
#   check 1: llm.invoke("Hi")                              one real call to the chat model
#      |        ok -> "healthy"      any error -> "unhealthy" + the error text
#      v
#   check 2: get_retriever().invoke("What is contextual recall")     one real search in the vector store
#      |        documents came back -> "healthy"
#      |        nothing came back   -> "unhealthy" ("No documents returned")
#      |        any error           -> "unhealthy" + the error text
#      v
#   DependencyHealthResponse: llm_health, retriever_health, their errors, and overall_health
#                             (overall_health is "healthy" only when BOTH are healthy)
#
# THINGS TO KNOW
#   - /health/dependencies costs money and time on every call: one LLM call, one embedding call, and (with contextual compression switched on)
#     one more LLM call per retrieved chunk. If a monitoring tool or a container platform calls it every few seconds, the cost adds up.
#     Use /health for frequent checks, and call /dependencies rarely, or cache its result for a minute.
#   - Both endpoints always answer with HTTP 200, even when something is "unhealthy". A load balancer that looks only at the status code
#     will not notice. To return 503 when unhealthy, add a  response: Response  argument and set  response.status_code = 503.
#   - The retriever check returns "unhealthy" when no document comes back. That correctly catches an EMPTY store (nothing ingested yet,
#     see vector_store.py). But with contextual compression switched on, the question "What is contextual recall" can also come back with
#     zero chunks after trimming, even though the store is fine. The probe question is typed in the code; use a question your documents answer.
#   - Neither endpoint needs the admin key. /dependencies in particular can be used by anyone to run up costs.
# =====================================================================

# APIRouter = a group of endpoints
from fastapi import APIRouter

# the shared chat model, and the function that builds the retriever
from app.clients import llm
from app.vector_store import get_retriever

# the response shapes
from api.schemas import AppHealthResponse, DependencyHealthResponse

# APIRouter(prefix, tags): every endpoint below starts with /health, and shows under the group "health" on /docs
router = APIRouter(prefix="/health", tags=["health"])


# GET /health. response_model=AppHealthResponse -> the answer always looks like {"message": "..."}.
@router.get("", response_model=AppHealthResponse)
def application_health() -> AppHealthResponse:
    return AppHealthResponse(message="welcome to campusx chatbot")


# GET /health/dependencies. The checks run one after the other; one failing check does not stop the other.
@router.get("/dependencies", response_model=DependencyHealthResponse)
def dependency_health() -> DependencyHealthResponse:
    llm_health: str = "healthy"
    llm_error: str | None = None
    try:
        # one tiny real call to the model. It proves the API key, the network and the model name work.
        llm.invoke("Hi")
    except Exception as e:
        # any problem (bad key, no network, rate limit, wrong model name) is reported, not raised
        llm_health = "unhealthy"
        llm_error = str(e)

    retriever_health: str = "healthy"
    retriever_error: str | None = None
    try:
        # builds the retriever from params.yaml and searches once
        docs = get_retriever().invoke("What is contextual recall")
        if not docs:
            retriever_health = "unhealthy"
            retriever_error = "No documents returned"
    except Exception as e:
        retriever_health = "unhealthy"
        retriever_error = str(e)

    # the response class adds overall_health by itself (see schemas.py)
    return DependencyHealthResponse(
        llm_health=llm_health,
        llm_error=llm_error,
        retriever_health=retriever_health,
        retriever_error=retriever_error,
    )