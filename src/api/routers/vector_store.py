# =====================================================================
# WHAT THIS FILE IS
# api/routers/vector_store.py: the admin endpoints for the knowledge base. Both need the header X-Admin-Key (see security.py).
#   GET  /internal/vector-store/chunks/count       how many chunks are stored
#   POST /internal/vector-store/transcripts/sync   clean the raw transcripts and load them into the store
#
# (This file is the router. The file app/vector_store.py, which holds the store and upsert_documents, is a different file.)
#
# FLOW OF POST /internal/vector-store/transcripts/sync
#
#   data/raw/*.txt                       the raw transcripts (with timestamp lines)
#      |  load_and_clean_transcripts(RAW_TRANSCRIPTS_DIR, PROCESSED_TRANSCRIPTS_DIR)
#      |      the first script of this project (utils/transcript_utils.py): removes timestamps and empty lines
#      v
#   data/processed/*.txt                 the cleaned transcripts
#      |  upsert_documents(chunk_size, chunk_overlap)       (app/vector_store.py)
#      |      splits into chunks, skips chunks that are already stored, embeds only the new or changed ones
#      v
#   Chroma collection in saved-embeddings
#      v
#   {"files_scanned": 14, "files_ingested": 14, "chunks_added": 120, "skipped_files": []}      (example values)
#
# This endpoint is the ONLY place where upsert_documents() is called. Importing the app never loads documents, so a fresh
# project has an EMPTY store until you call this endpoint once. Check it with GET .../chunks/count.
#
# HOW TO USE IT
#   put the raw .txt files in data/raw, then:
#       curl -X POST http://127.0.0.1:8000/internal/vector-store/transcripts/sync -H "X-Admin-Key: <your key>"
#       curl http://127.0.0.1:8000/internal/vector-store/chunks/count -H "X-Admin-Key: <your key>"
#   (or use the /docs page and fill the x-admin-key box)
#
# THINGS TO KNOW
#   - The request waits until everything is done. For a few files that is seconds; for many files, the embedding calls take longer and the
#     client may time out. For a big corpus, run the work in the background (FastAPI BackgroundTasks) and check the progress with /chunks/count.
#   - Running it again is safe and cheap: chunks that did not change are skipped (see app/vector_store.py).
#   - Old chunks are never deleted. If a file is removed from data/raw, or becomes shorter, its old chunks stay in the store.
#     (The clean-up idea is in app/vector_store.py.) Also, after you change the embedding model or its dimensions in params.yaml,
#     this endpoint will NOT re-embed unchanged text: delete saved-embeddings (or use a new collection_name) first.
#   - The cleaning step only writes files into data/processed. It does not remove files that are no longer in data/raw.
#   - If data/raw does not exist, the cleaning step finds no files and the sync simply reports 0 files, without an error.
# =====================================================================

# APIRouter = a group of endpoints; Depends = run a function before the endpoint;
# HTTPException = stops the request with an HTTP error; status = named HTTP status codes
from fastapi import APIRouter, Depends, HTTPException, status

# the shared logger and the project root folder
from app.clients import REPO_ROOT, logger
# from the vector store module: the processed folder, the settings, the ingestion function, and the store itself
from app.vector_store import (
    PROCESSED_TRANSCRIPTS_DIR,
    app_params,
    chunk_overlap,
    chunk_size,
    upsert_documents,
    vs,
)
# the transcript cleaning function from the very first script of this project
from utils.transcript_utils import load_and_clean_transcripts

# the response shapes
from api.schemas import ChunkCountResponse, TranscriptSyncResponse
# the admin key check
from api.security import require_admin_key

# APIRouter(prefix, tags, dependencies):
#   prefix       -> every endpoint starts with /internal/vector-store
#   tags         -> the group name on /docs
#   dependencies -> the checks that run before EVERY endpoint of this router: here the admin key
router = APIRouter(
    prefix="/internal/vector-store",
    tags=["vector-store-admin"],
    dependencies=[Depends(require_admin_key)],
)

# the folder with the raw transcripts (the input of the cleaning step)
RAW_TRANSCRIPTS_DIR = REPO_ROOT / "data" / "raw"


# GET /internal/vector-store/chunks/count. response_model -> the answer always looks like {"collection": "...", "count": 123}.
@router.get("/chunks/count", response_model=ChunkCountResponse)
def count_chunks() -> ChunkCountResponse:
    # langchain_chroma.Chroma exposes no public count() wrapper; the
    # underlying chromadb Collection does, so we reach past the wrapper.
    # NOTE: _collection starts with an underscore, which means "private". A future version of langchain_chroma may rename it.
    # A public alternative is  len(vs.get(include=[])["ids"]), which loads all the ids.
    try:
        count = vs._collection.count()
    except Exception as e:
        # any error becomes HTTP 500 with a short message; the details go to the log
        logger.error(f"[vector-store] failed to count chunks: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to count chunks in the vector store.",
        ) from e
    return ChunkCountResponse(collection=app_params.collection_name, count=count)


# POST /internal/vector-store/transcripts/sync. A POST, because it changes data.
@router.post("/transcripts/sync", response_model=TranscriptSyncResponse)
def sync_transcripts() -> TranscriptSyncResponse:
    # The only place upsert_documents() gets called -- this endpoint is
    # the sole entry point for data-mutating ingestion. src/app/vector_store.py
    # never calls it on import, and neither does the RAG graph.
    try:
        # step 1: raw -> cleaned files (does not return anything)
        load_and_clean_transcripts(RAW_TRANSCRIPTS_DIR, PROCESSED_TRANSCRIPTS_DIR)
        # step 2: cleaned files -> chunks -> embeddings -> Chroma. Returns the summary dict.
        stats = upsert_documents(chunk_size, chunk_overlap)
    except Exception as e:
        logger.error(f"[vector-store] failed to sync transcripts: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to sync transcripts into the vector store.",
        ) from e
    # the dict has exactly the four fields of TranscriptSyncResponse, so ** unpacks it into them
    return TranscriptSyncResponse(**stats)