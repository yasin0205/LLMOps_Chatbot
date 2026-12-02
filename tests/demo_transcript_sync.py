"""Manual demo: calls POST /internal/vector-store/transcripts/sync and prints ingestion stats.

Two-step manual demo (done by hand, this script just runs the sync each time):
    1. Delete `saved-embeddings/`, run this file -> syncs all transcripts from scratch.
    2. Drop 1-2 new transcripts into `data/raw/`, run this file again -> only the new
       files' chunks get embedded and added (existing ones are skipped via content hash).

Not a pytest test (no assertions, needs a live server, mutates the vector store) --
named `demo_*` instead of `test_*` so pytest doesn't try to collect and run it.

Usage:
    1. Start the API:  uvicorn api.main:app --reload --app-dir src
    2. Run this file:  python tests/demo_transcript_sync.py
       (reads ADMIN_API_KEY from .env)
"""

# =====================================================================
# WHAT THIS SCRIPT DOES
# It triggers the knowledge base sync on your running API and shows what changed: how many chunks were in the store before,
# what the sync reported, and how many chunks are in the store after.
#
# FLOW
#
#   this script                                              the API (vector_store router, admin key needed)
#   -----------                                              ------------------------------------------------
#   GET  /internal/vector-store/chunks/count               -> the number of chunks now (before_count)
#   POST /internal/vector-store/transcripts/sync           -> cleans data/raw into data/processed, then upsert_documents(...)
#                                                           -> {"files_scanned", "files_ingested", "chunks_added", "skipped_files"}
#   GET  /internal/vector-store/chunks/count               -> the number of chunks after (after_count)
#   print the stats and the difference
#
# THE TWO-STEP DEMO FROM THE DOCSTRING (what it proves)
#   Step 1  empty store -> every chunk is new, so chunks_added is the full number and the count jumps from 0.
#   Step 2  add 1 or 2 raw files and run again -> only the chunks of the NEW files are embedded. The old chunks are skipped because their
#           content fingerprint (chunk_hash) has not changed. This is the saving of the hash check: no repeated embedding cost.
#
# DELETING saved-embeddings SAFELY
#   The running API keeps the Chroma store open. Deleting the folder while the API is running can fail (Windows often refuses: the files
#   are in use) or leave the API pointing at files that no longer exist. Do it in this order:
#       stop the API -> delete saved-embeddings/ -> start the API again -> run this script.
#   (Starting the API creates a new EMPTY collection, which is what step 1 needs.)
#
# THINGS TO KNOW
#   - ADMIN_API_KEY must be in .env (the same value the API uses). If it is missing, the header value is None, requests leaves the header out,
#     and the API answers 401, which raise_for_status() turns into an error. A quick check before the calls:
#         if not HEADERS["X-Admin-Key"]: raise SystemExit("ADMIN_API_KEY is not set in .env")
#   - "chunks_added" counts new AND changed chunks (a changed chunk overwrites the old one under the same id).
#     "Net new chunks added" below is only the change in the stored count. A changed chunk adds to the first number but not to the second.
#   - The sync request waits until the embedding is done, so with many new files it can take a while. requests has no time limit by default.
#   - Old chunks are never deleted by the sync. If you REMOVE a file from data/raw, its chunks stay in the store (see app/vector_store.py).
# =====================================================================

# os.environ reads environment variables (the ADMIN_API_KEY)
import os

# requests = the library that sends HTTP requests
import requests
# load_dotenv reads the .env file and puts each KEY=value line into the environment variables
from dotenv import load_dotenv

load_dotenv()

# the address of the running API
BASE_URL = "http://127.0.0.1:8000"
# the header that carries the admin key (see security.py). The same dict is sent with every call below.
HEADERS = {"X-Admin-Key": os.environ.get("ADMIN_API_KEY")}


# asks the API how many chunks are in the store
def get_chunk_count() -> int:
    # headers=HEADERS -> sends the admin key. Without the right key the API answers 401.
    response = requests.get(f"{BASE_URL}/internal/vector-store/chunks/count", headers=HEADERS)
    # raise_for_status() -> raises an error for HTTP 4xx and 5xx
    response.raise_for_status()
    # the answer looks like {"collection": "rag_demo", "count": 123}
    return response.json()["count"]


def demo_transcript_sync() -> None:
    before_count = get_chunk_count()
    print(f"Chunks in vector store before sync: {before_count}")

    # POST (it changes data). No body is needed. Extra argument: timeout=600 (seconds) for a big sync.
    response = requests.post(
        f"{BASE_URL}/internal/vector-store/transcripts/sync", headers=HEADERS
    )
    response.raise_for_status()
    # the four keys come from TranscriptSyncResponse (schemas.py)
    stats = response.json()

    print("\nSync results:")
    print(f"  files_scanned  : {stats['files_scanned']}")      # .txt files found in data/processed
    print(f"  files_ingested : {stats['files_ingested']}")     # files that could be read and had text
    print(f"  chunks_added   : {stats['chunks_added']}")       # new or changed chunks that were embedded
    print(f"  skipped_files  : {stats['skipped_files']}")      # unreadable or empty files

    after_count = get_chunk_count()
    print(f"\nChunks in vector store after sync: {after_count}")
    print(f"Net new chunks added: {after_count - before_count}")


# runs only when you start this file directly, not when it is imported
if __name__ == "__main__":
    demo_transcript_sync()