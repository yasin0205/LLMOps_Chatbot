"""CI-only: rebuild the Chroma vector store from scratch against the current params.yaml.

Not wired into the local dev workflow -- the CI pipeline is the only caller:

    uv run python src/experiment/ci_rebuild_vector_store.py

The `saved-embeddings/` checked into git was embedded under a *previous*
configuration (embedding model / dimensions / chunk sizing). A CI run triggered
by a `params.yaml` change must re-embed the corpus before the experiment
pipeline runs, otherwise retrieval is scored against a stale collection.

This wipes `saved-embeddings/` and re-ingests `data/raw/` -> clean -> chunk ->
embed -> persist, reusing the same code path as the admin `/vector-store/sync`
endpoint (`load_and_clean_transcripts` + `upsert_documents`). The directory is
deleted *before* `app.vector_store` is imported, because that module opens the
Chroma connection at import time.
"""

# =====================================================================
# WHAT THIS SCRIPT DOES
# It gives the experiment a FRESH knowledge base. The CI workflow (ci.yaml) runs it as the step just before the experiment pipeline.
# This is the automatic version of a rule from the earlier files: "after you change the embedding model, the dimensions or the chunk size
# in params.yaml, delete saved-embeddings and ingest again". The skip check in upsert_documents only looks at the chunk TEXT, so without this
# wipe the experiment would score a store that was built with the OLD settings, while MLflow logs the NEW settings.
#
# FLOW
#
#   (CI) a change to params.yaml is pushed
#      |
#      v
#   main():
#      1. delete saved-embeddings/            (the old vectors)                       <- BEFORE the app code is imported, see below
#      2. import app.vector_store             (opens an empty Chroma store at import, with the settings from params.yaml)
#      3. load_and_clean_transcripts(data/raw -> data/processed)    removes timestamps and empty lines
#      4. upsert_documents(chunk_size, chunk_overlap)               chunks, embeds EVERYTHING (the store is empty), saves
#      5. log the stats: {"files_scanned", "files_ingested", "chunks_added", "skipped_files"}
#      v
#   the next CI step runs the experiment pipeline against this fresh store
#
# WHY THE IMPORTS ARE INSIDE main()
#   app/vector_store.py opens the Chroma store the moment it is imported. If it were imported at the top of this file, it would open the OLD
#   store first, and deleting the folder afterwards would pull the files out from under an open connection. So the folder is deleted first,
#   and only then are the app modules imported (a "lazy import", an import inside a function).
#
# THINGS TO KNOW
#   - It embeds the whole corpus on every run, so each CI run costs OpenAI embedding calls. That is the price of a trustworthy comparison.
#   - It uses data/raw (and data/processed). Both come from the git checkout in CI, so they must be committed. If data/raw is missing, the cleaning step
#     finds no files and data/processed (if it is committed) is used as it is.
#   - If NO transcript is found at all, the script still ends without an error, and the experiment would run against an EMPTY store.
#     A safety check you can add at the end of main():
#         if stats["files_ingested"] == 0:
#             raise SystemExit("No transcripts were ingested: refusing to continue with an empty vector store")
#   - The rebuilt store only exists inside the CI job. The workflow does not commit it back to git, so the saved-embeddings in the repository stays as it was.
#   - The workflow starts this file with "uv run src/experiment/ci_rebuild_vector_store.py", without the word "python" that the docstring shows.
#     A current uv handles both. An old uv answers "Failed to spawn ... program not found" (the error you saw at the start of this project).
#   - This logger has no propagate=False (the one in app/clients.py has). If a library installs a root handler, some lines can appear twice.
# =====================================================================

# logging pieces: used to print progress messages with the time
import logging
# shutil.rmtree deletes a folder with everything inside it
import shutil
# INFO = the message level used by the logger below
from logging import INFO
# Path gives a clean, cross-platform way to work with files and folders
from pathlib import Path

# load_dotenv reads the .env file. In CI there is no .env file (the keys come from the workflow's secrets), so this does nothing there.
# Locally it loads OPENAI_API_KEY from .env.
from dotenv import load_dotenv

# load the api keys (OPENAI_API_KEY -- needed to embed)
load_dotenv()

# __file__ = this file's path. .resolve() makes it absolute. .parent = go up one folder. Three .parent in a row means three folders up.
# With the file at <root>/src/experiment/ci_rebuild_vector_store.py, three parents up is the project root <root>.
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
# the folder to wipe. It must be the same folder that app/vector_store.py uses (REPO_ROOT / "saved-embeddings").
VECTOR_STORE_DIR = ROOT_DIR / "saved-embeddings"

# a logger for this script (see generate_eval_dataset.py for the details of getLogger, StreamHandler, Formatter and the levels)
logger = logging.getLogger(name="CI vector store builder")
handler = logging.StreamHandler()
logger.addHandler(handler)
logger.setLevel(INFO)
formatter = logging.Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(fmt=formatter)


def main() -> None:
    # wipe the stale collection BEFORE importing app.vector_store (that module
    # opens a persistent Chroma client against this path on import).
    # shutil.rmtree(path) deletes the folder and everything in it. There is no way back, so only run this where you mean it.
    # (On Windows, rmtree fails if another program still has a file in the folder open, for example a running API.)
    if VECTOR_STORE_DIR.exists():
        shutil.rmtree(VECTOR_STORE_DIR)
        logger.info(f"Removed stale vector store at {VECTOR_STORE_DIR}")
    else:
        logger.info("No existing vector store to remove")

    # Imports inside the function, on purpose (see the note at the top).
    # From app.vector_store: the processed folder, the chunking settings from params.yaml, and the ingestion function.
    from app.vector_store import (
        PROCESSED_TRANSCRIPTS_DIR,
        chunk_overlap,
        chunk_size,
        upsert_documents,
    )
    # the transcript cleaning function from the very first script of this project
    from utils.transcript_utils import load_and_clean_transcripts

    # the raw transcripts (the same folder the admin sync endpoint reads)
    RAW_TRANSCRIPTS_DIR = ROOT_DIR / "data" / "raw"

    # step 1: raw -> cleaned files in data/processed
    load_and_clean_transcripts(RAW_TRANSCRIPTS_DIR, PROCESSED_TRANSCRIPTS_DIR)
    logger.info("Transcripts cleaned")

    # step 2: cleaned files -> chunks -> embeddings -> Chroma. The store is empty, so every chunk is new and gets embedded.
    stats = upsert_documents(chunk_size, chunk_overlap)
    logger.info(f"Vector store rebuilt: {stats}")


# runs only when you start this file directly, not when it is imported
if __name__ == "__main__":
    main()