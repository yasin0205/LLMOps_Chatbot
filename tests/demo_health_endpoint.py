"""Manual demo: calls GET /health/dependencies and prints retriever + generator status.

Not a pytest test (no assertions, needs a live server) -- named `demo_*`
instead of `test_*` so pytest doesn't try to collect and run it.

Usage:
    1. Start the API:  uvicorn api.main:app --reload --app-dir src
    2. Run this file:  python tests/demo_health_endpoint.py
"""

# =====================================================================
# WHAT THIS SCRIPT DOES
# It asks the running API whether its two key parts work, and prints the answer in a readable form.
# The two parts: the RETRIEVER (searches the vector store) and the GENERATOR (the chat LLM).
#
# FLOW
#
#   this script                                      the API (health.py)
#   -----------                                      -------------------
#   requests.get("/health/dependencies")          -> llm.invoke("Hi")                          -> llm_health, llm_error
#                                                 -> get_retriever().invoke("What is ...")      -> retriever_health, retriever_error
#   response.json() = a dict                      <- {"llm_health", "llm_error", "retriever_health", "retriever_error", "overall_health"}
#   print the retriever line, the generator line, the overall line
#
# WHAT THE ANSWER MEANS
#   HEALTHY    the check worked
#   UNHEALTHY  the check failed; the line under it shows the error text. Typical reasons:
#              generator: a wrong API key, no network, a rate limit
#              retriever: an EMPTY vector store (nothing ingested yet: run the transcript sync demo first), or an error while searching
#   OVERALL    HEALTHY only when both are healthy
#
# THINGS TO KNOW
#   - The endpoint really calls the LLM and runs a search, so each run costs a little money.
#   - The API answers with HTTP 200 even when something is unhealthy, so raise_for_status() does not fail then. Read the printed lines.
#   - With contextual compression switched on, the probe question can come back with zero chunks and show the retriever as UNHEALTHY
#     even though the store is fine (see health.py).
#   - requests has no time limit by default. Add timeout=60 to the get call if you do not want to wait forever.
# =====================================================================

# requests = the library that sends HTTP requests
import requests

# the address of the running API
BASE_URL = "http://127.0.0.1:8000"


def demo_dependency_health() -> None:
    # requests.get(url) -> sends a GET request. Extra arguments: timeout=60, headers={...}, params={...}
    response = requests.get(f"{BASE_URL}/health/dependencies")
    # raise_for_status() -> raises an error for HTTP 4xx and 5xx
    response.raise_for_status()
    # .json() -> turns the JSON body into a Python dict. The keys come from DependencyHealthResponse (schemas.py).
    status = response.json()

    # .upper() -> "healthy" becomes "HEALTHY"
    print(f"Retriever : {status['retriever_health'].upper()}")
    # the error fields are None when everything is fine, so the line is only printed when there is an error
    if status["retriever_error"]:
        print(f"            error: {status['retriever_error']}")

    print(f"Generator : {status['llm_health'].upper()}")
    if status["llm_error"]:
        print(f"            error: {status['llm_error']}")

    print(f"\nOverall   : {status['overall_health'].upper()}")


# runs only when you start this file directly, not when it is imported
if __name__ == "__main__":
    demo_dependency_health()