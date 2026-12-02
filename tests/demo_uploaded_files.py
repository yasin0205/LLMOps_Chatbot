"""Manual demo: calls GET /chat/files and prints the indexed source filenames.

Not a pytest test (no assertions, needs a live server) -- named `demo_*`
instead of `test_*` so pytest doesn't try to collect and run it.

Usage:
    1. Start the API:  uvicorn api.main:app --reload --app-dir src
    2. Run this file:  python tests/demo_uploaded_files.py
"""

# =====================================================================
# WHAT THIS SCRIPT DOES
# It asks the running API which transcript files are in the knowledge base, and prints them.
# Use it after the transcript sync to check that every file you expected is really indexed.
#
# FLOW
#
#   this script                              the API (chat.py)
#   -----------                              ------------------
#   requests.get("/chat/files")           -> reads the metadata of all stored chunks (vs.get(include=["metadatas"]))
#                                            takes the file name ("source") of each chunk, keeps each name once, sorts them naturally
#   response.json() = a dict              <- {"collection": "rag_demo", "unique_files": 14, "filenames": ["1.txt", "2.txt", ..., "14.txt"]}
#   print the collection name, the number of files, and one file name per line
#
# THINGS TO KNOW
#   - The list is sorted "naturally": 2.txt comes before 10.txt.
#   - An empty list means nothing is ingested yet (run the transcript sync demo first).
#   - The list is built from the chunks that are stored. A file that was removed from data/raw but whose chunks were never deleted is still listed
#     (the sync does not delete old chunks, see app/vector_store.py).
#   - The endpoint needs no admin key.
#   - requests has no time limit by default. Add timeout=30 to the get call if you do not want to wait forever.
# =====================================================================

# requests = the library that sends HTTP requests
import requests

# the address of the running API
BASE_URL = "http://127.0.0.1:8000"


def demo_uploaded_files() -> None:
    # requests.get(url) -> sends a GET request. Extra arguments: timeout=30, headers={...}, params={...}
    response = requests.get(f"{BASE_URL}/chat/files")
    # raise_for_status() -> raises an error for HTTP 4xx and 5xx
    response.raise_for_status()
    # .json() -> turns the JSON body into a Python dict. The keys come from UploadedFilesResponse (schemas.py).
    data = response.json()

    print(f"Collection   : {data['collection']}")
    print(f"Unique files : {data['unique_files']}\n")
    for filename in data["filenames"]:
        print(f"  - {filename}")


# runs only when you start this file directly, not when it is imported
if __name__ == "__main__":
    demo_uploaded_files()