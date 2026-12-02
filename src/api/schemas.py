# =====================================================================
# WHAT THIS FILE IS
# api/schemas.py: the SHAPES of the data that goes in and out of the API, written as pydantic classes.
# FastAPI uses them in three ways:
#   - a request class (ChatRequest) checks the JSON the client sends. A wrong shape gets an automatic 422 error.
#   - a response class (everything else) is given to the router as response_model=..., so the answer always has this shape.
#   - the /docs page shows all of them, with their fields, so the API documents itself.
#
# WHO USES WHICH CLASS
#   ChatRequest                      chat.py (POST /chat), debug.py (both debug endpoints)
#   UploadedFilesResponse            chat.py (GET /chat/files)
#   AppHealthResponse                health.py (GET /health)
#   DependencyHealthResponse         health.py (GET /health/dependencies)
#   ChunkCountResponse               vector_store.py (GET .../chunks/count)
#   TranscriptSyncResponse           vector_store.py (POST .../transcripts/sync)
#   SerializedDocument               inside the two debug responses
#   DebugRAGStateResponse            debug.py (POST /internal/debug/rag)
#   DebugGuardrailedRAGStateResponse debug.py (POST /internal/debug/rag_with_guardrails)
#
# WAYS TO MAKE THE RULES STRONGER (examples, not used below)
#   from pydantic import Field
#   query: str = Field(min_length=1, max_length=2000)    # no empty questions and no huge ones (each question costs about 9 LLM calls)
#   session_id: str | None = Field(default=None, max_length=100)
#   model_config = {"extra": "forbid"}                    # reject JSON with fields the class does not know
#   model_config = {"json_schema_extra": {"examples": [{"query": "What is contextual recall?"}]}}   # an example shown on /docs
# =====================================================================

# Literal = a type hint meaning "exactly one of these values"
from typing import Literal

# BaseModel = the pydantic base class (a class that inherits from it checks its fields and types)
# computed_field = turns a property into a field that is added to the response JSON
from pydantic import BaseModel, computed_field


# the answer of GET /internal/vector-store/chunks/count
class ChunkCountResponse(BaseModel):
    collection: str    # the name of the Chroma collection
    count: int         # how many chunks are stored in it


# the answer of POST /internal/vector-store/transcripts/sync.
# The four fields are exactly the keys of the dict that upsert_documents() returns, so TranscriptSyncResponse(**stats) works.
class TranscriptSyncResponse(BaseModel):
    files_scanned: int         # .txt files found in data/processed
    files_ingested: int        # files that could be read and had text
    chunks_added: int          # new or changed chunks that were embedded
    skipped_files: list[str]   # names of unreadable or empty files


# the answer of GET /health
class AppHealthResponse(BaseModel):
    message: str


# the answer of GET /health/dependencies
class DependencyHealthResponse(BaseModel):
    llm_health: Literal["healthy", "unhealthy"]        # only these two words are allowed
    llm_error: str | None = None                       # the error text when the LLM check failed (a field with a default is optional)
    retriever_health: Literal["healthy", "unhealthy"]
    retriever_error: str | None = None

    # @computed_field @property -> overall_health is not stored. It is calculated from the two fields above
    # and is added to the JSON that goes out. It is "healthy" only when BOTH checks are healthy.
    @computed_field
    @property
    def overall_health(self) -> Literal["healthy", "unhealthy"]:
        if self.llm_health == "healthy" and self.retriever_health == "healthy":
            return "healthy"
        else:
            return "unhealthy"


# the body of POST /chat and of both debug endpoints
class ChatRequest(BaseModel):
    query: str                      # the user's question (required). It has no length limit here, see the ideas at the top.
    session_id: str | None = None   # optional. Only used by Langfuse to group the traces of one conversation.
                                    # It is NOT chat memory: every request is answered on its own.


# one retrieved chunk, in a form that can be sent as JSON
class SerializedDocument(BaseModel):
    page_content: str   # the chunk text
    metadata: dict      # for example {"source": "3.txt", "chunk_hash": "..."}


# the answer of POST /internal/debug/rag
class DebugRAGStateResponse(BaseModel):
    # Every field beyond `query` is optional: on guardrail fallback paths the
    # graph short-circuits and never populates some keys (e.g. an input-refrain
    # never runs retrieve/augmentation, so there are no docs/context/prompt).
    query: str
    retrieved_docs: list[SerializedDocument] = []   # a default of [] means "no chunks" (pydantic copies it for each response)
    context: str | None = None
    prompt: str | None = None  # str(ChatPromptTemplate) -- not JSON-native otherwise
    response: str | None = None


# the answer of POST /internal/debug/rag_with_guardrails: everything above, plus what the guards decided.
# (a class that inherits from another gets all its fields)
class DebugGuardrailedRAGStateResponse(DebugRAGStateResponse):
    guardrail_status: str | None = None    # "ok", "exception" or "refrain" (the last guard that ran)
    guardrail_stage: str | None = None     # "input", "retrieval" or "output"
    guardrail_message: str | None = None   # the reason, "" when ok


# the answer of GET /chat/files
class UploadedFilesResponse(BaseModel):
    collection: str
    unique_files: int
    filenames: list[str]