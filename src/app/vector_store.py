# =====================================================================
# WHAT THIS FILE IS
# app/vector_store.py: the knowledge base of the RAG app. It does two jobs:
#   1. RETRIEVAL   opens the saved Chroma store and builds the retriever (get_retriever)
#   2. INGESTION   puts the transcripts into the store, without redoing work that is already done (upsert_documents)
#
# FLOW OF THE WHOLE SYSTEM
#
#   At import time (nothing is embedded here):
#     params.yaml -> app_params (from clients.py)
#        |  embedder = OpenAIEmbeddings(model, dimensions)
#        |  vs = Chroma(collection_name, embedder, saved-embeddings folder)
#        |      opens the saved collection, or creates an EMPTY one if there is none
#        v
#     vs is ready (it may still be empty)
#
#   Ingestion, only when upsert_documents(chunk_size, chunk_overlap) is called (by the admin API, not by importing this file):
#     data/processed/*.txt
#        |  for each file:
#        |    1. read the text
#        |    2. split it into chunks of chunk_size tokens          (RecursiveCharacterTextSplitter)
#        |    3. give every chunk an id:  "<file name>::<chunk number>"
#        |    4. ask the store for the chunks that already have these ids, and compare each chunk_hash
#        |    5. keep only NEW or CHANGED chunks
#        v
#     vs.add_documents(new chunks, ids=...)   embeds only those chunks and stores them (same id = overwritten, not duplicated)
#        v
#     returns a summary: files scanned, files ingested, chunks added, skipped files
#
#   Retrieval, on every question (get_retriever()):
#     vs.as_retriever(search_type, k)                                -> the k most similar chunks
#       + (if rag_app.contextual_compression is true) ContextualCompressionRetriever with ParallelLLMChainExtractor
#         -> an LLM trims each chunk to the part that answers the question, all chunks at the same time
#
# WHY INGESTION IS SEPARATE FROM IMPORT
#   The earlier rag_workflow.py built the store when its folder was missing. This version never ingests at import. A fresh clone has an
#   EMPTY store, and retrieval then returns nothing (the retrieval guard answers with "No relevant documents were retrieved").
#   Run the ingestion once, for example from the project root in a Python session:
#       from app.vector_store import upsert_documents, chunk_size, chunk_overlap
#       upsert_documents(chunk_size, chunk_overlap)
#   The ingestion is safe to repeat: unchanged chunks are skipped, so only new or changed text costs embedding calls. A run that fails halfway
#   can simply be run again.
#
# THINGS TO KNOW BEFORE CHANGING SETTINGS (what the skip check does NOT notice)
#   - The skip check compares only the chunk TEXT (its hash). It does not know the embedding model or its dimensions.
#     If you change embedding_model or embedding_dimensions in params.yaml, chunks with the same text are skipped and keep their OLD vectors
#     (or the store raises a dimension-mismatch error). Delete the saved-embeddings folder, or use a new collection_name, and ingest again.
#   - Old chunks are never deleted. If a file now makes FEWER chunks than before (smaller file, bigger chunk_size), or a file is removed, the
#     leftover chunks stay in the store and can still be retrieved. A clean-up snippet is at the end of upsert_documents.
#   - After changing chunk_size or chunk_overlap, chunk texts change, so they are re-embedded, but the point above about leftovers applies.
#   - execute_experiment_pipeline.py logs the settings of the run. The logged settings are only true if the store was rebuilt for them.
# =====================================================================

# hashlib makes the fingerprint (hash) of a chunk's text
import hashlib
# Sequence = a type hint for "a list-like collection" (used in the extractor below)
from collections.abc import Sequence

# OpenAIEmbeddings = text to vectors; ChatOpenAI = the chat LLM wrapper
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
# Callbacks = the type of the callbacks argument (used for tracing)
from langchain_core.callbacks import Callbacks
# Document = LangChain's container: .page_content (the text) + .metadata (a dict)
from langchain_core.documents import Document
# Splits long text into smaller chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Chroma = the vector database that stores chunks and their embeddings
from langchain_chroma import Chroma
# the contextual compression pieces (they live in langchain_classic, the package for older LangChain features):
#   ContextualCompressionRetriever -> a retriever that cleans the results of another retriever
#   LLMChainExtractor              -> the cleaner: an LLM keeps only the parts of each chunk that answer the question
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor

# from clients.py: the rag_app settings, the shared logger, and the project root folder
from app.clients import app_params, logger, REPO_ROOT

# the folder with the cleaned transcripts (the input of the ingestion; the same folder generate_goldens.py reads)
PROCESSED_TRANSCRIPTS_DIR = REPO_ROOT / "data" / "processed"
# the folder where Chroma saves the vectors on disk
VECTOR_STORE_DIR = REPO_ROOT / "saved-embeddings"

# The model that turns text into vectors.
# model      -> from params.yaml (rag_app.embedding_model). Other choices: "text-embedding-3-small", "text-embedding-3-large"
# dimensions -> from params.yaml (rag_app.embedding_dimensions). text-embedding-3 models can be shortened; the full size is
#               1536 for 3-small and 3072 for 3-large. The comment "# 1536" is the old default size of 3-small.
# IMPORTANT: every vector in one collection must come from the same model AND the same dimensions.
# Extra arguments: chunk_size=1000 (texts per API request), show_progress_bar=True, max_retries, timeout.
embedder = OpenAIEmbeddings(model=app_params.embedding_model,
                            dimensions=app_params.embedding_dimensions) # 1536

# the chunking settings from params.yaml. upsert_documents receives them as arguments.
chunk_size = app_params.chunk_size
chunk_overlap = app_params.chunk_overlap

# print the three settings that decide how the store is built, every time this file is imported
logger.info(f"Chunk Size: {chunk_size}")
logger.info(f"Chunk Overlap: {chunk_overlap}")
logger.info(f"Embedding Dimensions: {app_params.embedding_dimensions}")

# Opens the existing persisted collection at VECTOR_STORE_DIR if one
# exists, or creates an empty one otherwise. This only opens a connection
# -- no documents are read or embedded here. Ingestion only happens when
# upsert_documents() below is explicitly called, which is wired up to run
# only from the admin API (src/api/routers/vector_store.py), never as a
# side effect of importing this module or the RAG graph that depends on it.
# Chroma arguments:
#   collection_name    -> from params.yaml (rag_app.collection_name). A new name = a fresh empty collection.
#   embedding_function -> the embedder above. It also embeds the question at search time, so it must match the stored vectors.
#   persist_directory  -> the folder on disk. Without it, the data lives only in memory.
# Extra arguments: collection_metadata={"hnsw:space": "cosine"} to choose the distance measure ("l2" is the default),
#                  client / client_settings to connect to a Chroma server instead of a local folder.
vs = Chroma(collection_name=app_params.collection_name,
        embedding_function=embedder,
        persist_directory=VECTOR_STORE_DIR.as_posix())


# =====================================================================
# RETRIEVAL
# =====================================================================

# The stock LLMChainExtractor.compress_documents() calls the compression LLM
# once per retrieved chunk, one after another. batch() fans the same calls out
# across a thread pool (context and callbacks propagate), so retrieval waits
# for the slowest chunk instead of the sum of all of them.
# This class inherits everything from LLMChainExtractor and only replaces compress_documents.
# The cost is the same (one LLM call per chunk). Only the waiting time changes.
class ParallelLLMChainExtractor(LLMChainExtractor):

    # documents -> the chunks the base retriever found
    # query     -> the user's question
    # callbacks -> tracing hooks (Langfuse and others), passed on to every call
    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        # one LLM input (question + chunk) per chunk
        inputs = [self.get_input(query, doc) for doc in documents]
        # batch(inputs) -> runs all the calls at the same time in a thread pool and returns the outputs in the same order.
        # Extra settings you can put in config: "max_concurrency": 5 (limit the parallel calls if you hit rate limits).
        # Extra argument: return_exceptions=True (one failing call then does not stop the others; the failure comes back as an item).
        outputs = self.llm_chain.batch(inputs, config={"callbacks": callbacks})
        # keep each chunk's metadata, and drop the chunks where the LLM found nothing useful (an empty output).
        # So you can get fewer than k chunks, or none.
        return [
            Document(page_content=output, metadata=doc.metadata)
            for doc, output in zip(documents, outputs)
            if output
        ]


# Builds the retriever from the settings in params.yaml. It is called on every question, so the compressor is rebuilt each time.
def get_retriever():
    # create the retriever
    # search_type -> from params.yaml (rag_app.search_type): "similarity", "mmr" or "similarity_score_threshold"
    # search_kwargs={"k": ...} -> how many chunks to return (rag_app.k)
    # Extra search_kwargs: {"filter": {"source": "3.txt"}} (only search one file), {"score_threshold": 0.5} (with similarity_score_threshold),
    #                      {"fetch_k": 20, "lambda_mult": 0.5} (with mmr)
    retriever = vs.as_retriever(search_type=app_params.search_type,
                                search_kwargs={"k":app_params.k})

    # rag_app.contextual_compression in params.yaml switches the compression on or off
    if app_params.contextual_compression:
        # compressor
        # the LLM that trims the chunks (rag_app.compression_llm)
        compression_llm = ChatOpenAI(model=app_params.compression_llm)
        # from_llm(llm) -> builds the extractor. Extra arguments: prompt=... (your own instruction), get_input=... (how to build the LLM input).
        compressor = ParallelLLMChainExtractor.from_llm(compression_llm)

        # compression retriever
        # base_retriever  -> the normal retriever that finds the chunks
        # base_compressor -> the cleaner that trims them
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=retriever
        )
        return compression_retriever

    return retriever


# =====================================================================
# INGESTION
# =====================================================================

# A short fingerprint of a chunk's text: the first 16 characters of its SHA-256 hash.
# The same text always gives the same fingerprint, and a changed text gives a different one.
# It is saved in each chunk's metadata, and used to skip chunks that are already stored.
def chunk_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


# load and update knowledge base
# Reads every .txt file in PROCESSED_TRANSCRIPTS_DIR, and embeds only the chunks that are new or changed.
# chunk_size    -> maximum tokens per chunk. Smaller = more precise matches, less context per chunk.
# chunk_overlap -> tokens repeated between neighbouring chunks (0 = none)
# returns       -> a dict: {"files_scanned", "files_ingested", "chunks_added", "skipped_files"}
def upsert_documents(chunk_size: int, chunk_overlap: int) -> dict:
    
    # chunk the text, sized in tokens (o200k_base matches the gpt-5 model family)
    # to mirror DeepEval's ContextConstructionConfig chunk sizing
    # from_tiktoken_encoder -> measures chunk size in TOKENS (what the model counts), not characters.
    # encoding_name -> from params.yaml (rag_app.tokenizer_encoding): "o200k_base" (gpt-4o / gpt-5 family) or "cl100k_base" (older models)
    # NOTE: rag_app.chunk_size is 270 and the golden contexts use 300 (context_chunk_size). The comment above says "mirror", but the numbers differ.
    # Extra arguments: separators=[...], keep_separator=True, add_start_index=True, strip_whitespace=True.
    chunker = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=app_params.tokenizer_encoding,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap)

    # sorted(...) -> the files in a fixed order, so repeated runs behave the same
    files = sorted(PROCESSED_TRANSCRIPTS_DIR.glob("*.txt"))
    # the names of files that could not be used (unreadable or empty)
    skipped_files: list[str] = []
    # the chunks to embed, and their ids (same length, same order)
    to_embed_chunks: list[Document] = []
    to_embed_ids: list[str] = []

    for file_path in files:
        try:
            text = file_path.read_text(encoding="utf-8")
        except OSError as e:
            # a file that cannot be read is skipped, not fatal
            logger.warning(f"Could not read {file_path.name}: {e}")
            skipped_files.append(file_path.name)
            continue

        # one Document per file; the metadata "source" is the file name
        doc = Document(page_content=text, metadata={"source": file_path.name})
        # cut the file into chunks. Each chunk keeps the metadata of its file.
        file_chunks = chunker.split_documents([doc])

        # an empty file gives no chunks
        if not file_chunks:
            skipped_files.append(file_path.name)
            continue

        # Stable ids: "<file name>::<chunk number>", for example "3.txt::0", "3.txt::1".
        # The same chunk position always gets the same id, which is what makes the upsert possible.
        candidate_ids = [f"{file_path.name}::{i}" for i in range(len(file_chunks))]
        # vs.get(ids=..., include=[...]) -> reads what is already stored for these ids. Only ids that exist come back.
        # include choices: "metadatas", "documents", "embeddings" (the ids are always returned).
        existing = vs.get(ids=candidate_ids, include=["metadatas"])
        # {id: the chunk_hash that is stored with it}
        existing_hash_by_id = {
            id_: (meta or {}).get("chunk_hash")
            for id_, meta in zip(existing["ids"], existing["metadatas"])
        }

        for chunk_id, chunk in zip(candidate_ids, file_chunks):
            new_hash = chunk_hash(chunk.page_content)
            # same id AND same text fingerprint -> already stored, nothing to do
            if existing_hash_by_id.get(chunk_id) == new_hash:
                continue
            # new or changed chunk: save its fingerprint in the metadata and queue it for embedding
            chunk.metadata["chunk_hash"] = new_hash
            to_embed_chunks.append(chunk)
            to_embed_ids.append(chunk_id)

    # Embed and store the queued chunks in one call (this is the only step that costs embedding calls).
    # ids=... -> with the same id, the old chunk is OVERWRITTEN, so running this again does not create duplicates.
    if to_embed_chunks:
        vs.add_documents(to_embed_chunks, ids=to_embed_ids)

    # Optional clean-up of leftovers (not part of the code above). After processing a file, remove stored chunks of that
    # file whose id is no longer in candidate_ids:
    #     stored = vs.get(where={"source": file_path.name})["ids"]
    #     stale = [id_ for id_ in stored if id_ not in candidate_ids]
    #     if stale:
    #         vs.delete(ids=stale)
    # (and, for files that were deleted from the folder, delete the ids whose "source" is no longer in the folder.)

    logger.info(
        f"Transcript upsert: scanned {len(files)} files, "
        f"embedded {len(to_embed_chunks)} new/changed chunks, "
        f"{len(skipped_files)} files unreadable/empty"
    )

    return {
        "files_scanned": len(files),
        "files_ingested": len(files) - len(skipped_files),
        "chunks_added": len(to_embed_chunks),
        "skipped_files": skipped_files,
    }