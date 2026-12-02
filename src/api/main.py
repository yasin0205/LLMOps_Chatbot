# =====================================================================
# WHAT THIS FILE IS
# api/main.py: the entry point of the web API. It creates the FastAPI app and plugs in the four routers.
# The API puts the RAG app on the network, so a front end (or curl) can ask questions, and so you can manage the knowledge base.
#
# THE FILES OF THE API (all under src/api/)
#   main.py                    (this file) creates `app` and includes the routers
#   schemas.py                 the shapes of the requests and responses (pydantic)
#   security.py                the admin key check
#   routers/chat.py            POST /chat and GET /chat/files
#   routers/health.py          GET /health and GET /health/dependencies
#   routers/vector_store.py    the knowledge base admin endpoints (admin key needed)
#   routers/debug.py           the debug endpoints that show the full state of the graph (admin key needed)
#
# THE ENDPOINTS
#   Method  Path                                    What it does                                              Admin key
#   POST    /chat                                   asks a question, returns the answer (streamed as text)    no
#   GET     /chat/files                             lists the transcript files that are in the store          no
#   GET     /health                                 says the app is up                                        no
#   GET     /health/dependencies                    really calls the LLM and the retriever                    no
#   GET     /internal/vector-store/chunks/count     counts the chunks in the store                            yes
#   POST    /internal/vector-store/transcripts/sync cleans the raw transcripts and ingests them               yes
#   POST    /internal/debug/rag                     runs the plain graph, returns its whole state             yes
#   POST    /internal/debug/rag_with_guardrails     runs the guarded graph, returns its whole state           yes
#
# FLOW OF THE WHOLE SYSTEM
#
#   A QUESTION (the normal path)
#     client  POST /chat {"query": "...", "session_id": "..."}
#        |
#        v
#     chat router: opens a Langfuse trace ("chat-response"), then calls the GUARDED graph
#        |    input guard -> retrieve -> retrieval guard -> augmentation -> generation -> output guard   (or a fallback message)
#        v
#     result["response"] is streamed back to the client word by word (as plain text)
#
#   KNOWLEDGE BASE ADMIN (needs the header X-Admin-Key)
#     POST /internal/vector-store/transcripts/sync
#        |  load_and_clean_transcripts(data/raw -> data/processed)    removes timestamps and empty lines
#        |  upsert_documents(chunk_size, chunk_overlap)              chunks, embeds only new/changed chunks, saves in Chroma
#        v
#     {"files_scanned", "files_ingested", "chunks_added", "skipped_files"}
#     GET /internal/vector-store/chunks/count  checks the result
#
#   DEBUGGING (needs the header X-Admin-Key)
#     POST /internal/debug/rag or /rag_with_guardrails -> the whole final state: retrieved chunks, context, prompt, response (and guard status)
#
#   MONITORING
#     GET /health (is the app up?)  and  GET /health/dependencies (do the LLM and the retriever work?)
#
# HOW TO RUN IT
#   From the src folder (so that "api" and "app" are importable):
#       uv run uvicorn api.main:app --reload --port 8000
#   --reload restarts on code changes (development only). For a server, drop --reload and add  --host 0.0.0.0.
#   Then open http://127.0.0.1:8000/docs : an automatic page where you can try every endpoint ("Try it out").
#   Needed in .env: OPENAI_API_KEY, the LANGFUSE_* keys, and ADMIN_API_KEY (the key for the /internal endpoints).
#   Start-up takes a moment: importing the routers also imports the RAG apps, which load the system prompt from Langfuse and open the store.
#
#   Example calls (curl):
#       curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{"query": "What is contextual recall?", "session_id": "demo-1"}'
#       curl -X POST http://127.0.0.1:8000/internal/vector-store/transcripts/sync -H "X-Admin-Key: <your key>"
#   (In PowerShell the quotes work differently; the /docs page is easier.)
#
# THINGS TO KNOW
#   - /chat and /health/dependencies have NO key. Every /chat call makes about 9 LLM calls, and every /health/dependencies call makes at least
#     one LLM call and one retrieval. Before the API is reachable by anyone else, add authentication and a rate limit.
#   - The title says "Internal API": it is meant for your own front end and tools. If a browser front end on another address calls it,
#     you also need CORS: app.add_middleware(CORSMiddleware, allow_origins=[...]).
#   - Each /chat request is independent. session_id only groups the traces in Langfuse; the graph has no chat memory.
# =====================================================================

# FastAPI = the web framework that turns Python functions into HTTP endpoints
from fastapi import FastAPI

# the four routers (each file in api/routers/ has a `router` object)
from api.routers import chat, debug, health, vector_store

# create the app
# FastAPI(...) arguments:
#   title="RAG App - Internal API" -> the name shown on the /docs page
# Extra arguments you can add:
#   description="...", version="1.0.0" -> shown on the /docs page
#   docs_url=None, redoc_url=None      -> switch the automatic pages off (for example in production)
#   dependencies=[Depends(...)]        -> a check that runs for EVERY endpoint
#   lifespan=...                       -> code that runs at start-up and shut-down (for example to open connections)
app = FastAPI(title="RAG App - Internal API")

# include_router(router) -> adds all the endpoints of a router to the app.
# Extra arguments: prefix="/v1" (put a path in front of all its endpoints), tags=[...] (a group name on /docs),
#                  dependencies=[...] (a check for all its endpoints).
# The order only matters if two routers use the same path.
app.include_router(chat.router)
app.include_router(health.router)
app.include_router(vector_store.router)
app.include_router(debug.router)