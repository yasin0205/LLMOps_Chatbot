# =====================================================================
# WHAT THIS FILE IS
# frontend/api_client.py: the only place where the Streamlit front end talks to the backend API.
# app.py never calls requests itself. It calls these three small functions, and they call the API.
#
#   Function                  Calls                       Used for
#   stream_chat               POST /chat                  sending a question and receiving the answer piece by piece
#   check_dependency_health   GET  /health/dependencies   the health dots at the top of the page
#   list_uploaded_files       GET  /chat/files            the "Loaded Documents" list in the sidebar
#
# FLOW
#
#   app.py  ->  api_client.py  ->  the API (api/routers/...)  ->  the RAG app
#
#   stream_chat(query, session_id)
#      |  requests.post(".../chat", json={"query", "session_id"}, stream=True)
#      |  the API runs the guarded graph, then sends the answer word by word
#      v
#   a generator: yields the pieces as they arrive. app.py gives it to st.write_stream, which shows them live.
#
# WHY A SEPARATE FILE?
#   - The front end has ONE list of API addresses and calls. If the API changes, only this file changes.
#   - None of these endpoints needs the admin key. The front end never has it, so the /internal endpoints cannot be reached from it.
#
# THINGS TO KNOW
#   - API_BASE_URL is read from the environment ONCE, when this file is imported. In app.py, this file is imported BEFORE load_dotenv() runs,
#     so a value that exists only in the .env file is NOT seen, and the default address is used. Set API_BASE_URL as a real environment
#     variable, or call load_dotenv() at the top of this file (from dotenv import load_dotenv; load_dotenv()), before the line below.
#   - stream_chat has no time limit, while the other two have one. If the backend hangs, the page waits forever.
#     Add timeout=(5, 120) to the post call (5 seconds to connect, 120 seconds to wait for data).
# =====================================================================

# os.environ.get reads an environment variable
import os
# Iterator = the type hint of a function that yields values one by one
from collections.abc import Iterator

# requests = the library that sends HTTP requests
import requests

# The address of the backend API. The default is the API on your own computer.
# To use another server, set the environment variable API_BASE_URL (see the note above).
API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")


# Sends the question and gives back the answer piece by piece.
# query      -> the user's question
# session_id -> the id of the chat session. The backend only uses it to group the traces in Langfuse; it gives no chat memory.
# It is a generator (it uses yield), so NOTHING is sent until someone starts reading from it. That is why an error such as
# "backend not reachable" appears when st.write_stream begins to read, inside the try block of app.py.
def stream_chat(query: str, session_id: str) -> Iterator[str]:
    # requests.post(url, json=..., stream=True):
    #   json=...    -> sends the dict as JSON. It must match ChatRequest in schemas.py.
    #   stream=True -> do not download the whole body first; keep the connection open and read it piece by piece.
    # `with ... as response` closes the connection when the block ends.
    with requests.post(
        f"{API_BASE_URL}/chat",
        json={"query": query, "session_id": session_id},
        stream=True,
    ) as response:
        # raise_for_status() -> raises requests.exceptions.HTTPError for HTTP 4xx and 5xx (for example 500 when the backend fails).
        # HTTPError is a kind of RequestException, which is what app.py catches.
        response.raise_for_status()
        # iter_content(chunk_size, decode_unicode):
        #   chunk_size=None     -> give each piece as soon as it arrives, whatever its size (best for streaming)
        #   decode_unicode=True -> turn the bytes into text (the API sends text/plain in UTF-8)
        for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
            # skip empty pieces
            if chunk:
                yield chunk


# Asks the backend whether the LLM and the retriever work. Returns the answer as a dict:
# {"llm_health", "llm_error", "retriever_health", "retriever_error", "overall_health"} (see DependencyHealthResponse in schemas.py).
def check_dependency_health() -> dict:
    # The retriever check runs a contextual-compression LLM extraction pass,
    # which can take tens of seconds -- give it real headroom.
    # timeout=90 -> give up after 90 seconds (raises requests.exceptions.Timeout, a kind of RequestException).
    response = requests.get(f"{API_BASE_URL}/health/dependencies", timeout=90)
    response.raise_for_status()
    # .json() -> turns the JSON body into a Python dict
    return response.json()


# Asks the backend which transcript files are indexed. Returns a dict:
# {"collection", "unique_files", "filenames"} (see UploadedFilesResponse in schemas.py).
def list_uploaded_files() -> dict:
    response = requests.get(f"{API_BASE_URL}/chat/files", timeout=15)
    response.raise_for_status()
    return response.json()