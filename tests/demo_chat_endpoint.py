"""Manual demo: calls POST /chat and prints the response as it streams in.

Not a pytest test (no assertions, needs a live server) -- named `demo_*`
instead of `test_*` so pytest doesn't try to collect and run it.

Usage:
    1. Start the API:  uvicorn api.main:app --reload --app-dir src
    2. Run this file:  python tests/demo_chat_endpoint.py
"""

# =====================================================================
# WHAT THIS SCRIPT DOES
# It plays the role of a client. It sends one question to your running API (POST /chat) and prints the answer as it arrives.
# Use it to check by hand that the whole chain works: API -> guarded graph -> answer streamed back.
#
# FLOW
#
#   this script                                   the API (chat.py)
#   -----------                                   ------------------
#   requests.post("/chat", json={"query": ...}) -> validates the body (ChatRequest)
#        (stream=True: do not wait for the end)     runs the guarded graph (about 9 LLM calls, a few seconds)
#                                                   streams the answer word by word (20 ms per word)
#   for each piece that arrives:                <- word, word, word, ...
#        print(piece, end="", flush=True)
#
# WHAT YOU WILL SEE
#   First a pause (the graph is working), then the words appear quickly one after another.
#   The pause is normal: the API sends nothing until the output guard has checked the complete answer.
#
# THINGS TO KNOW
#   - Start the API from the project root with the command in the docstring above (--app-dir src makes "api" and "app" importable).
#   - A question that a guard stops still gets HTTP 200, and the "answer" is a fallback message. This script cannot tell it from a real answer.
#     To see why a guard stopped it, call POST /internal/debug/rag_with_guardrails (needs the admin key), or look at the API's log.
#   - requests has no time limit by default. If the server hangs, the script waits forever. Add timeout=(5, 120) to the post call
#     (5 seconds to connect, 120 seconds to wait for data).
#   - The "requests" library must be installed (for example: uv add requests --dev).
# =====================================================================

# requests = the library that sends HTTP requests
import requests

# the address of the running API
BASE_URL = "http://127.0.0.1:8000"
# the question to ask (change it to try others)
QUERY = "What is the difference between online and offline evals"


def demo_chat_streaming(query: str) -> None:
    print(f"Query: {query}\n")
    # end="" -> no new line after "Response: ", so the answer continues on the same line
    # flush=True -> print at once, without waiting for the line to end (needed to see the streaming)
    print("Response: ", end="", flush=True)

    # requests.post(url, json=..., stream=True):
    #   json=...    -> sends the dict as JSON. The body must match ChatRequest: {"query": "..."} and, optionally, {"session_id": "..."}.
    #   stream=True -> do not download the whole body first; keep the connection open and read it piece by piece.
    # Extra arguments: timeout=(5, 120), headers={...}
    # `with ... as response` closes the connection when the block ends.
    with requests.post(
        f"{BASE_URL}/chat",
        json={"query": query},
        stream=True,
    ) as response:
        # raise_for_status() -> raises an error for HTTP 4xx and 5xx (for example 422 for a bad body, 500 for a failure inside the API)
        response.raise_for_status()
        # iter_content(chunk_size, decode_unicode):
        #   chunk_size=None    -> give each piece as soon as it arrives, whatever its size (best for streaming)
        #   decode_unicode=True -> turn the bytes into text (the API sends text/plain in UTF-8)
        for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
            print(chunk, end="", flush=True)

    print("\n")


# runs only when you start this file directly, not when it is imported
if __name__ == "__main__":
    demo_chat_streaming(QUERY)