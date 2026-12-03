# =====================================================================
# WHAT THIS FILE IS
# frontend/app.py: the chat page of your app, built with Streamlit. It is what the student sees in the browser:
#   - a title and three health dots at the top (LLM, retriever, overall)
#   - a sidebar with "+ New Chat", the list of chat sessions, and the list of indexed documents
#   - the chat itself: the old messages, and a box to ask a new question
# It does NOT contain the RAG app. It sends each question to the backend API (api_client.py -> POST /chat) and shows the answer as it streams in.
#
# HOW STREAMLIT WORKS (important for reading this file)
#   Streamlit runs this WHOLE FILE, from the top to the bottom, again every time the user does something (clicks a button, sends a message).
#   So normal variables are reset on every run. Values that must survive are kept in st.session_state, a dict that lives as long as the
#   browser tab. That is why the file starts with a "Bootstrap" block that only fills st.session_state when a key is missing.
#   st.rerun() = "run the file again right now", used after something changed that the page must show (a new chat, a new name).
#
# FLOW OF THE WHOLE SYSTEM
#
#   browser  <->  app.py (Streamlit)  ->  api_client.py  ->  the API (POST /chat)  ->  guarded RAG graph  ->  answer streamed back
#
#   Every run of the file:
#     1. page settings, the rename LLM, the session file path
#     2. Bootstrap: load sessions.json into st.session_state (first run only), pick the active session
#     3. Top bar: title + health buttons (they call GET /health/dependencies when clicked)
#     4. Sidebar: new chat button, session buttons, indexed documents (GET /chat/files)
#     5. Draw the saved messages of the active session
#     6. Chat input: if the user sent a question ->
#           show and save the question
#           stream_chat(prompt, session_id) -> the answer appears word by word (st.write_stream)
#           save the answer to the session
#           first message of a session? -> ask a small LLM for a 3-5 word title, then st.rerun() to show it in the sidebar
#
# WHERE THE DATA LIVES
#   st.session_state.sessions_meta  {session id: {id, name, created_at, is_named, messages}}   (the saved sessions)
#   st.session_state.chats          {session id: [messages]}   (the messages shown on the page)
#   st.session_state.active_session_id   the session that is open
#   st.session_state.health         the last health check result
#   sessions.json                   the file where all sessions are saved (frontend only, never sent to the backend)
#   A message is {"role": "user" or "assistant", "content": "text"}.
#
# HOW TO RUN IT
#   1. start the backend API (see main.py)
#   2. start the page, with src as the import root so that "from frontend.api_client import ..." works:
#          cd src
#          streamlit run frontend/app.py
#      If you get "No module named frontend", put src on the Python path first:
#          PowerShell:   $env:PYTHONPATH="."; streamlit run frontend/app.py
#          Mac/Linux:    PYTHONPATH=. streamlit run frontend/app.py
#   3. open the address Streamlit prints (usually http://localhost:8501)
#   Needed in .env: OPENAI_API_KEY (the front end calls OpenAI itself to name the sessions). Optional: API_BASE_URL, SESSIONS_FILE_PATH.
#
# THINGS TO KNOW
#   1. The chat history is for DISPLAY only. The backend gets one question at a time and has no memory, so follow-up questions such as
#      "and what about the second one?" will not work. Only session_id is sent, and the backend uses it to group traces in Langfuse.
#   2. All sessions are stored in ONE file, sessions.json, and every visitor of this Streamlit server loads that same file. So everyone sees
#      everyone's chats. That is fine for one person on your own computer, but not for a shared deployment (it would need a login and
#      one file or database row per user). Keep sessions.json out of git.
#   3. A failed request is saved in the chat history too (the "Could not reach the backend: ..." message becomes an assistant message and is saved).
#   4. If the title generation fails, the session is still marked as named, and keeps the name "New Session" for good (see rename_session).
#   5. list_uploaded_files() is called on EVERY run of the file (every click and every message), which is a request to the backend each time.
#   6. Both "Check LLM" and "Check Retriever" run the same check (one call to /health/dependencies) and update both dots.
# =====================================================================

# json reads and writes sessions.json; os reads environment variables; uuid makes unique ids; datetime makes the timestamps; Path handles file paths
import json
import os
import uuid
from datetime import datetime
from pathlib import Path

# requests = the library that sends HTTP requests (here only used for its error type)
import requests
# streamlit = the library that builds the web page. It is always imported as st.
import streamlit as st
# load_dotenv reads the .env file (where OPENAI_API_KEY lives)
from dotenv import load_dotenv
# ChatOpenAI = the chat LLM wrapper (used for the session names)
from langchain_openai import ChatOpenAI

# the three calls to the backend (see api_client.py)
from frontend.api_client import check_dependency_health, list_uploaded_files, stream_chat

# Reads the .env file and puts each KEY=value line into the environment variables.
# (arguments: dotenv_path=".env", override=True, verbose=True)
load_dotenv()

# st.set_page_config(...) -> the page settings. It must be the FIRST Streamlit command of the file.
#   page_title -> the text on the browser tab
#   page_icon  -> the icon on the browser tab (an emoji works)
#   layout     -> "centered" (a narrow column, the default) or "wide" (uses the whole width)
# Extra arguments: initial_sidebar_state="expanded" | "collapsed", menu_items={...}
st.set_page_config(
    page_title="CampusX Doubt Solver",
    page_icon="🎓",
    layout="wide",
)

# Where the sessions are saved. The path is RELATIVE ("sessions.json"), so it is created in the folder you start Streamlit from.
# To choose another place, set the environment variable SESSIONS_FILE_PATH.
SESSIONS_FILE = Path(os.getenv("SESSIONS_FILE_PATH", "sessions.json"))
# The small LLM that writes the session titles. "gpt-5.4-nano" is a very cheap model, which is right for a simple job like this.
# temperature=0 -> asks for the most repeatable output. (With some models and library versions it is rejected or ignored; remove it if you get an error.)
# NOTE: this line runs on every Streamlit run, so a new ChatOpenAI object is made each time. It is cheap (no network call), but you can
# create it once by wrapping it in a function with @st.cache_resource.
_rename_llm = ChatOpenAI(model="gpt-5.4-nano", temperature=0)


# ── Session persistence (frontend-only, never sent to the backend) ─────────────

# Reads sessions.json and returns it as a dict. A missing or damaged file gives an empty dict, so the app starts fresh.
def load_sessions() -> dict:
    try:
        return json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


# Writes ALL sessions to sessions.json (the whole file is rewritten each time; with two browser tabs, the last write wins).
# indent=2 -> a readable layout. Extra argument: ensure_ascii=False writes non-English letters as they are instead of \uXXXX codes.
def save_sessions(sessions_meta: dict) -> None:
    SESSIONS_FILE.write_text(json.dumps(sessions_meta, indent=2), encoding="utf-8")


# Copies the messages of one session into the saved data and writes the file.
def persist_chat(session_id: str) -> None:
    st.session_state.sessions_meta[session_id]["messages"] = st.session_state.chats[session_id]
    save_sessions(st.session_state.sessions_meta)


# Asks the small LLM for a 3-5 word title for a session, based on the first question.
# first_message[:500] -> only the first 500 characters are sent (a long first message does not cost much).
# Any error (no network, rate limit, bad key) returns "New Session" instead of stopping the app.
def generate_session_name(first_message: str) -> str:
    try:
        # .invoke([...]) -> a list of messages. Each one is a dict with a role ("system" = the rules, "user" = the question) and the text.
        response = _rename_llm.invoke(
            [
                {
                    "role": "system",
                    "content": (
                        "Generate a concise 3-5 word title for a chat session "
                        "based on the user's first question. Return only the "
                        "title, no punctuation at the end, no quotes."
                    ),
                },
                {"role": "user", "content": first_message[:500]},
            ]
        )
        # .content is the reply text
        return response.content.strip()
    except Exception:
        return "New Session"


# Gives a session its title, but only once.
def rename_session(session_id: str, first_message: str) -> None:
    # if the session already has a title, do nothing
    if st.session_state.sessions_meta.get(session_id, {}).get("is_named"):
        return
    name = generate_session_name(first_message)
    st.session_state.sessions_meta[session_id]["name"] = name
    # NOTE: is_named is set to True even when generate_session_name failed and returned "New Session". The title is then never tried again.
    # To retry later, set is_named only when name != "New Session".
    st.session_state.sessions_meta[session_id]["is_named"] = True
    save_sessions(st.session_state.sessions_meta)


# Makes a new, empty session, saves it, and returns its id.
def create_session() -> str:
    # uuid4 = a random unique id
    sid = str(uuid.uuid4())
    st.session_state.sessions_meta[sid] = {
        "id": sid,
        "name": "New Session",
        # an ISO text like "2026-12-02T10:30:00", which sorts correctly as text
        "created_at": datetime.now().isoformat(),
        "is_named": False,
        "messages": [],
    }
    save_sessions(st.session_state.sessions_meta)
    st.session_state.chats[sid] = []
    return sid


# ── Bootstrap ────────────────────────────────────────────────────────────────
# Each block only runs when the key is missing from st.session_state, so it runs once per browser tab, not on every rerun.

# the saved sessions, read from the file
if "sessions_meta" not in st.session_state:
    st.session_state.sessions_meta = load_sessions()
# the messages of each session, in the form the page uses: {session id: [messages]}
if "chats" not in st.session_state:
    st.session_state.chats = {
        sid: meta.get("messages", [])
        for sid, meta in st.session_state.sessions_meta.items()
    }
# the health check result. None means "not checked yet" (the grey dot).
if "health" not in st.session_state:
    st.session_state.health = {
        "llm_health": None,
        "llm_error": None,
        "retriever_health": None,
        "retriever_error": None,
        "overall_health": None,
    }
# the open session: the newest saved one, or a brand new one if there is none
if "active_session_id" not in st.session_state:
    if st.session_state.sessions_meta:
        # max(..., key=...) -> the session with the latest created_at
        latest = max(
            st.session_state.sessions_meta.values(), key=lambda s: s["created_at"]
        )
        st.session_state.active_session_id = latest["id"]
        st.session_state.chats.setdefault(latest["id"], [])
    else:
        st.session_state.active_session_id = create_session()

# the open session, used in the rest of the file. setdefault(key, []) -> make an empty message list if there is none.
active_sid = st.session_state.active_session_id
st.session_state.chats.setdefault(active_sid, [])


# ── Top bar: title + health signals ─────────────────────────────────────────────

# the dot for a status: green = healthy, red = unhealthy, white = not checked yet
def render_dot(status: str | None) -> str:
    if status == "healthy":
        return "🟢"
    if status == "unhealthy":
        return "🔴"
    return "⚪"


# Calls the backend health check and stores the result.
# If the backend cannot be reached at all, everything is shown as unhealthy, with the error text.
def run_health_check() -> None:
    try:
        # st.spinner("...") -> shows a small "working" message while the block runs
        with st.spinner("Checking backend health…"):
            data = check_dependency_health()
        st.session_state.health.update(data)
    except requests.exceptions.RequestException as e:
        st.session_state.health.update(
            {
                "llm_health": "unhealthy",
                "llm_error": str(e),
                "retriever_health": "unhealthy",
                "retriever_error": str(e),
                "overall_health": "unhealthy",
            }
        )


# st.columns([6, 2, 2, 1]) -> four columns in a row, with widths in the ratio 6 : 2 : 2 : 1
title_col, llm_col, retriever_col, overall_col = st.columns([6, 2, 2, 1])

with title_col:
    st.title("🎓 CampusX Doubt Solver for Insider's Program")

with llm_col:
    # st.button(label, use_container_width=True) -> returns True on the run right after it was clicked.
    # use_container_width=True -> the button fills its column. (Newer Streamlit versions show a warning and prefer width="stretch".)
    # The health is only checked when you click. Both buttons run the SAME check and update both dots.
    if st.button(f"{render_dot(st.session_state.health['llm_health'])} Check LLM", use_container_width=True):
        run_health_check()
        # st.rerun() -> run the file again at once, so the dots show the new result
        st.rerun()
    # the first 80 characters of the error text, if there is one
    if st.session_state.health["llm_error"]:
        st.caption(st.session_state.health["llm_error"][:80])

with retriever_col:
    if st.button(
        f"{render_dot(st.session_state.health['retriever_health'])} Check Retriever",
        use_container_width=True,
    ):
        run_health_check()
        st.rerun()
    if st.session_state.health["retriever_error"]:
        st.caption(st.session_state.health["retriever_error"][:80])

with overall_col:
    # st.container(border=True) -> a box with a border
    with st.container(border=True):
        # unsafe_allow_html=True lets the text contain HTML. It is safe here because the HTML is fixed text plus one emoji,
        # no user input.
        st.markdown(
            f"<div style='text-align:center; line-height:1.6;'>"
            f"{render_dot(st.session_state.health['overall_health'])}"
            f"<div style='font-size:0.75rem; color:var(--text-color-light,#808495);'>Overall</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

st.markdown(
    "🔍 **Ask a doubt** and get an instant answer from the CampusX knowledge base."
)
st.divider()


# ── Sidebar ──────────────────────────────────────────────────────────────────
# `with st.sidebar:` -> everything inside is drawn in the left sidebar.
with st.sidebar:
    # a new empty session, made the open one
    if st.button("+ New Chat", use_container_width=True):
        st.session_state.active_session_id = create_session()
        st.rerun()
    st.divider()
    st.markdown("## 💬 Sessions")

    # the newest session first (the ISO date text sorts correctly)
    sorted_sessions = sorted(
        st.session_state.sessions_meta.values(),
        key=lambda s: s["created_at"],
        reverse=True,
    )
    for session in sorted_sessions:
        sid = session["id"]
        is_active = sid == active_sid
        # One button per session. Every Streamlit button needs a unique key (here "sess_<id>").
        # type="primary" colours the open session; "secondary" is the normal look.
        if st.button(
            session["name"],
            key=f"sess_{sid}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            if not is_active:
                st.session_state.active_session_id = sid
                st.session_state.chats.setdefault(sid, [])
                st.rerun()
        # NOTE: there is no way to delete a session, so sessions.json only grows.

    st.divider()
    st.markdown("## 📄 Loaded Documents")
    # Asks the backend which files are indexed. This runs on every rerun. To ask only once a minute, wrap list_uploaded_files in a
    # function decorated with @st.cache_data(ttl=60).
    try:
        files_data = list_uploaded_files()
        # st.expander(label, expanded=False) -> a section that opens and closes
        with st.expander(f"{files_data['unique_files']} file(s) indexed", expanded=False):
            for filename in files_data["filenames"]:
                st.markdown(f"- {filename}")
    except requests.exceptions.RequestException:
        st.caption("Document list not available — is the backend running?")


# ── Chat display ─────────────────────────────────────────────────────────────
# Draws every saved message of the open session. st.chat_message(role) draws the bubble with the right icon ("user" or "assistant").
for msg in st.session_state.chats[active_sid]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Chat input ───────────────────────────────────────────────────────────────
# st.chat_input("...") -> the text box at the bottom. It returns the text on the run right after the user sends it, and None otherwise.
# `if prompt := ...` assigns it to prompt and tests it in one line (the := is called the walrus operator).
if prompt := st.chat_input("Ask your doubt…"):
    # a session with no messages yet: this question is the first one, and will give the session its title
    is_first_message = len(st.session_state.chats[active_sid]) == 0

    # show the question at once, and save it
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.chats[active_sid].append({"role": "user", "content": prompt})
    persist_chat(active_sid)

    with st.chat_message("assistant"):
        # st.status(label, expanded=False) -> a small box that shows progress. update(label, state) changes its text and its icon.
        # state: "running" | "complete" | "error"
        status = st.status("Generating response…", expanded=False)
        try:
            # st.write_stream(generator) -> draws the pieces as they arrive, and returns the complete text at the end.
            # stream_chat sends the question to the backend (POST /chat).
            # Before the first word appears there is a pause: the backend checks the answer with its guards first.
            response_text = st.write_stream(stream_chat(prompt, active_sid))
            status.update(label="Response generated", state="complete")
        except requests.exceptions.RequestException as e:
            # the backend could not be reached, or it answered with an error (for example HTTP 500)
            response_text = f"Could not reach the backend: {e}"
            st.error(response_text)
            status.update(label="Failed to generate response", state="error")

    # save the answer. NOTE: when the request failed, the error text is saved as an assistant message too.
    st.session_state.chats[active_sid].append(
        {"role": "assistant", "content": response_text}
    )
    persist_chat(active_sid)

    # first question of the session: give the session a title (one small LLM call), then run the file again so the sidebar shows it
    if is_first_message:
        rename_session(active_sid, prompt)
        st.rerun()