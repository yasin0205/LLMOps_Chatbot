"""Build-time vector-store construction (run inside docker/Dockerfile.api).

Imports only app.vector_store + utils.transcript_utils, so it needs OPENAI_API_KEY
but deliberately never imports the RAG graph / Langfuse. Cleans data/raw -> data/processed
and embeds every chunk into saved-embeddings/ using the models in params.yaml.
"""

# =====================================================================
# WHAT THIS SCRIPT DOES
# It builds the knowledge base while the API Docker image is being built (the RUN step in Dockerfile.api). When the image is finished,
# the vectors are already inside it, made from the params.yaml of the same commit.
#
# FLOW
#
#   docker build  ->  RUN python docker/ingest_transcripts.py      (OPENAI_API_KEY is a build secret, only for this step)
#      |
#      v
#   imports:  app.clients      (reads params.yaml, gives REPO_ROOT = /app in the container)
#             app.vector_store (opens an empty Chroma store at /app/saved-embeddings, with the embedding settings from params.yaml)
#             utils.transcript_utils
#      |
#      v
#   load_and_clean_transcripts(/app/data/raw -> /app/data/processed)       removes timestamps and empty lines
#      |
#      v
#   upsert_documents(chunk_size, chunk_overlap)                            chunks every file and embeds every chunk (the store is empty)
#      |
#      v
#   print("ingest:", {...stats})        shows in the build log: files_scanned, files_ingested, chunks_added, skipped_files
#
# WHY IT IMPORTS ONLY THESE MODULES
#   It does not import the RAG graph. Importing the graph would load the system prompt from Langfuse (needs Langfuse keys) and open the guards.
#   The build has no Langfuse keys and does not need them. The only secret at build time is the OpenAI key, for the embeddings.
#
# THINGS TO KNOW
#   - If no transcript is found (data/raw is empty or was not copied in), the script still ends without an error, and the image ships with an EMPTY store.
#     To stop the build instead, keep the result and check it:
#         stats = upsert_documents(chunk_size, chunk_overlap)
#         print("ingest:", stats)
#         if stats["files_ingested"] == 0:
#             raise SystemExit("No transcripts were ingested: refusing to build an image with an empty vector store")
#   - It runs at the top level (no __main__ guard) on purpose: it is a build script, started only by the Dockerfile.
#   - It costs OpenAI embedding calls on every build where Docker cannot reuse the cached layer (see the notes in Dockerfile.api).
#   - It uses the same two functions as the admin sync endpoint and as ci_rebuild_vector_store.py, so all three build the store the same way.
# =====================================================================

# REPO_ROOT = the project root folder (/app inside the container)
from app.clients import REPO_ROOT
# from the vector store module: the processed folder, the chunking settings from params.yaml, and the ingestion function
from app.vector_store import (
    PROCESSED_TRANSCRIPTS_DIR,
    chunk_overlap,
    chunk_size,
    upsert_documents,
)
# the transcript cleaning function from the very first script of this project
from utils.transcript_utils import load_and_clean_transcripts

# step 1: raw -> cleaned files in data/processed (it returns nothing)
load_and_clean_transcripts(REPO_ROOT / "data" / "raw", PROCESSED_TRANSCRIPTS_DIR)
# step 2: cleaned files -> chunks -> embeddings -> Chroma. It returns a summary dict, which is printed into the build log.
print("ingest:", upsert_documents(chunk_size, chunk_overlap))