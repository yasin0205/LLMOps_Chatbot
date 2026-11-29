# =====================================================================
# WHAT THIS FILE IS
# app/clients.py: the small shared base of the app package. Every other app file imports from it.
# It creates four things once, at import time:
#   app_params  -> the rag_app settings from params.yaml
#   REPO_ROOT   -> the project root folder
#   logger      -> one logger with a time-stamped format
#   llm         -> the chat model that writes the answers
#
# HOW THE APP PACKAGE FITS TOGETHER
#
#   params.yaml -> config/parameter_config.py (params_config)
#        |
#        v
#   app/clients.py (THIS FILE)        app_params, REPO_ROOT, logger, llm
#        |
#        v
#   app/vector_store.py               embedder, the Chroma store `vs`, get_retriever(), upsert_documents()
#        |
#        v
#   app/guardrails.py                 the three guards (input, retrieval, output)
#        |
#        v
#   app/rag_workflow_with_guardrails.py    the LangGraph app `graph` (imports llm, app_params, get_retriever, the guards)
#        |
#        v
#   generate_eval_dataset.py / execute_experiment_pipeline.py / the API
#
#   Who uses llm: the generation step of the graph and, as the original comment says, the /health check of the API.
#   (The contextual-compression retriever does NOT use this llm any more: vector_store.py creates its own model from
#    rag_app.compression_llm. So that part of the original comment is out of date.)
#
# THINGS TO KNOW
#   - Because everything here runs at import, importing this file loads .env, reads params.yaml (and checks it), and creates the llm object.
#     No network call is made until the llm is used.
#   - The same logger is imported by vector_store.py. rag_workflow_with_guardrails.py creates its own logger with its own name.
# =====================================================================

# Path gives a clean, cross-platform way to work with files and folders
from pathlib import Path
# logging pieces: getLogger makes a named logger, StreamHandler prints messages to the screen,
# Formatter controls how each message looks, INFO is the message level used below
from logging import getLogger, StreamHandler, Formatter, INFO

# load_dotenv reads the .env file (where OPENAI_API_KEY lives)
from dotenv import load_dotenv
# ChatOpenAI = the chat LLM wrapper
from langchain_openai import ChatOpenAI

# your own config object, built from params.yaml and checked by config_types.py
from config.parameter_config import params_config

# load the api keys
# Reads the .env file and puts each KEY=value line into the environment variables.
# ChatOpenAI then finds OPENAI_API_KEY automatically.
# (arguments: dotenv_path=".env" to point to a file, override=True to replace existing variables, verbose=True to warn when no .env is found)
load_dotenv()

# load the application parameters
# the rag_app section of params.yaml: llm, embedding model, chunking, retriever and prompt settings.
# Other files read them like this:  app_params.k, app_params.chunk_size, ...
app_params = params_config.rag_app

# __file__ = this file's path. .resolve() makes it absolute. .parent = go up one folder.
# Three .parent in a row means three folders up.
# With the file at <root>/src/app/clients.py, three parents up is the project root <root>.
# If you move the file to a different depth, REPO_ROOT points to the wrong place.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# create the logger
# getLogger(name) -> a logger with this name. The same name always returns the SAME logger object.
logger = getLogger(name="Rag App")
# A handler decides WHERE messages go. StreamHandler() prints to the screen (stderr by default).
# Other choices: StreamHandler(sys.stdout) for stdout, FileHandler("app.log") to write to a file.
handler = StreamHandler()
logger.addHandler(handler)
# setLevel -> the lowest level that is shown: DEBUG < INFO < WARNING < ERROR < CRITICAL
logger.setLevel(INFO)
# don't hand records to the root logger too -- some deps (presidio) call
# logging.basicConfig(), which attaches a root handler, so without this every
# line is emitted twice: once by our handler, once by root's.
logger.propagate = False
# fmt placeholders: %(asctime)s time, %(name)s logger name, %(levelname)s level, %(message)s the text.
# Extra argument: datefmt="%H:%M:%S" for a shorter time.
formatter = Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(fmt=formatter)

# shared llm client -- used by the RAG graph's generation step, the vector
# store's contextual-compression retriever, and the /health dependency check
# (see the note at the top: the compression retriever now has its own model)
# model       -> from params.yaml (rag_app.llm), for example "gpt-5-mini"
# temperature -> 0 asks for the most repeatable answers.
#                NOTE: gpt-5 models accept only their default temperature. Depending on your langchain-openai version, the
#                value is either rejected by the API (an "unsupported value: temperature" error) or ignored. If it is ignored,
#                the answers are NOT fully repeatable, which is part of the noise your noise thresholds measure.
#                If you see the error, remove temperature=0 (or use a non-reasoning model such as gpt-4.1-mini, where it works).
# Extra arguments you can add:
#   max_retries=2          -> how many times a failed API call is retried (useful for a server)
#   timeout=60             -> seconds to wait before giving up, so one slow call cannot block a request for long
#   reasoning_effort="low" -> for reasoning models: "minimal" | "low" | "medium" | "high" (less effort = faster and cheaper)
#   api_key="...", base_url="..." -> pass the key directly, or use another OpenAI-compatible server
llm = ChatOpenAI(model=app_params.llm, temperature=0)