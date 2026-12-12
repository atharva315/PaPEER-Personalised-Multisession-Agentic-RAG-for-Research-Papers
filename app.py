import json
import logging
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.config import (
    GOOGLE_API_KEY,
    GEMINI_CHAT_MODEL,
    GEMINI_MAX_RETRIES,
    GEMINI_TIMEOUT,
)

from backend.llm_utils import content_to_text, user_facing_error

from backend.btw_handler import handle_btw
from backend.paper_loader import build_asset_dir, load_arxiv, load_document, load_webpage
from backend.rag_graph import build_graph
from backend.vector_store import add_paper, list_papers

st.set_page_config(page_title="Papeer", page_icon="📚", layout="centered")

logger = logging.getLogger(__name__)


@st.cache_resource
def get_graph():
    return build_graph()


SESSIONS_FILE = Path("sessions.json")
_rename_llm = ChatGoogleGenerativeAI(
    model=GEMINI_CHAT_MODEL,
    api_key=GOOGLE_API_KEY,
    max_retries=GEMINI_MAX_RETRIES,
    timeout=GEMINI_TIMEOUT,
    thinking_level="minimal",
)


def load_sessions() -> dict:
    try:
        return json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_sessions(sessions_meta: dict) -> None:
    SESSIONS_FILE.write_text(json.dumps(sessions_meta, indent=2), encoding="utf-8")


def _serialize_state(values: dict) -> dict:
    out = {}
    for k, v in values.items():
        if k == "messages":
            serialized_messages = []
            for message in (v or []):
                item = {
                    "type": type(message).__name__,
                    "content": content_to_text(message.content)[:300],
                }

                message_name = getattr(message, "name", None)
                if message_name:
                    item["name"] = message_name

                tool_calls = getattr(message, "tool_calls", None) or []
                if tool_calls:
                    item["tool_calls"] = [
                        {
                            "name": call.get("name"),
                            "args": call.get("args", {}),
                        }
                        for call in tool_calls
                    ]

                tool_call_id = getattr(message, "tool_call_id", None)
                if tool_call_id:
                    item["tool_call_id"] = tool_call_id

                serialized_messages.append(item)

            out[k] = serialized_messages
        elif k == "retrieved_docs":
            out[k] = [
                {"content": d.page_content[:300], "metadata": d.metadata}
                for d in (v or [])
            ]
        else:
            out[k] = v
    return out


def generate_session_name(first_message: str) -> str:
    try:
        response = _rename_llm.invoke(
            [
                {
                    "role": "system",
                    "content": (
                        "Generate a concise 3-5 word title for a research chat session "
                        "based on the user's first message. Return only the title, "
                        "no punctuation at the end, no quotes."
                    ),
                },
                {"role": "user", "content": first_message[:500]},
            ]
        )
        return content_to_text(response.content).strip()
    except Exception:
        return "New Session"


def maybe_rename_session(session_id: str, first_message: str) -> None:
    if st.session_state.sessions_meta.get(session_id, {}).get("is_named"):
        return
    name = generate_session_name(first_message)
    st.session_state.sessions_meta[session_id]["name"] = name
    st.session_state.sessions_meta[session_id]["is_named"] = True
    save_sessions(st.session_state.sessions_meta)


def create_session() -> str:
    sid = str(uuid.uuid4())
    st.session_state.sessions_meta[sid] = {
        "id": sid,
        "name": "New Session",
        "created_at": datetime.now().isoformat(),
        "is_named": False,
    }
    save_sessions(st.session_state.sessions_meta)
    st.session_state.chats[sid] = []
    return sid


def load_session_chats(session_id: str) -> list[dict]:
    """Restore user-facing turns, collapsing legacy duplicate agent answers."""
    config = {"configurable": {"thread_id": session_id}}
    try:
        state = graph.get_state(config)
        if not state or not state.values:
            return []

        chats = []
        pending_user = None
        pending_assistant = None

        def flush_pending_turn() -> None:
            nonlocal pending_user, pending_assistant
            if pending_user is not None:
                chats.append({"role": "user", "content": pending_user})
                if pending_assistant:
                    chats.append({"role": "assistant", "content": pending_assistant})
            pending_user = None
            pending_assistant = None

        for msg in state.values.get("messages", []):
            type_name = type(msg).__name__
            content = content_to_text(msg.content).strip()
            message_name = getattr(msg, "name", None)

            if type_name == "HumanMessage":
                if not content or message_name == "internal_retrieval_query":
                    continue

                if pending_user is None:
                    pending_user = content
                elif pending_assistant:
                    # A new real user turn starts after the previous answer.
                    flush_pending_turn()
                    pending_user = content
                # Otherwise this is a legacy, unmarked retrieval rewrite.

            elif type_name in ("AIMessage", "AIMessageChunk"):
                if (
                    not content
                    or getattr(msg, "tool_calls", None)
                    or message_name == "internal_retrieval_agent"
                ):
                    continue

                if pending_user is not None and message_name in (None, "assistant_final"):
                    # Keep only the latest contentful assistant message in this turn.
                    # This collapses the legacy agent-answer + final-answer pair.
                    pending_assistant = content

        flush_pending_turn()
        return chats
    except Exception:
        logger.exception("Could not restore chat history for session %s", session_id)
        return []


def switch_session(session_id: str) -> None:
    st.session_state.active_session_id = session_id
    if session_id not in st.session_state.chats:
        st.session_state.chats[session_id] = load_session_chats(session_id)
graph = get_graph()

# ── Bootstrap ──────────────────────────────────────────────────────────────────
if "sessions_meta" not in st.session_state:
    st.session_state.sessions_meta = load_sessions()
if "chats" not in st.session_state:
    st.session_state.chats = {}
if "active_session_id" not in st.session_state:
    if st.session_state.sessions_meta:
        latest = max(
            st.session_state.sessions_meta.values(),
            key=lambda s: s["created_at"],
        )
        switch_session(latest["id"])
    else:
        sid = create_session()
        st.session_state.active_session_id = sid

active_sid = st.session_state.active_session_id

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    if st.button("+ New Chat", use_container_width=True):
        new_sid = create_session()
        st.session_state.active_session_id = new_sid
        active_sid = new_sid
        st.rerun()
    st.divider()
    st.markdown("## 💬 Sessions")

    sorted_sessions = sorted(
        st.session_state.sessions_meta.values(),
        key=lambda s: s["created_at"],
        reverse=True,
    )
    for session in sorted_sessions:
        sid = session["id"]
        is_active = sid == st.session_state.active_session_id
        btn_type = "primary" if is_active else "secondary"
        if st.button(
            session["name"],
            key=f"sess_{sid}",
            use_container_width=True,
            type=btn_type,
        ):
            if not is_active:
                switch_session(sid)
                st.rerun()

    st.divider()
    st.markdown("## 📄 Documents")

    # ── Section 1: File upload ─────────────────────────────────────────────────
    st.markdown("**Upload Files**")
    uploaded_files = st.file_uploader(
        "PDF, TXT, or Markdown",
        type=["pdf", "txt", "md", "markdown"],
        accept_multiple_files=True,
        key=f"uploader_{active_sid}",
        label_visibility="collapsed",
    )
    if st.button("Add Files", use_container_width=True, key="btn_add_files"):
        if uploaded_files:
            processed_key = f"processed_files_{active_sid}"
            if processed_key not in st.session_state:
                st.session_state[processed_key] = set()
            with st.spinner("Processing files…"):
                for f in uploaded_files:
                    if f.name in st.session_state[processed_key]:
                        st.info(f"Already loaded: {f.name}")
                        continue
                    suffix = Path(f.name).suffix
                    tmp_path = None
                    try:
                        file_started = time.perf_counter()
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                            tmp.write(f.getvalue())
                            tmp_path = tmp.name

                        parse_started = time.perf_counter()
                        docs = load_document(
                            tmp_path,
                            title=Path(f.name).stem,
                            source_name=f.name,
                            asset_dir=build_asset_dir(active_sid, f.name),
                        )
                        parse_seconds = time.perf_counter() - parse_started

                        index_started = time.perf_counter()
                        add_paper(docs, active_sid)
                        index_seconds = time.perf_counter() - index_started

                        st.session_state[processed_key].add(f.name)
                        total_seconds = time.perf_counter() - file_started
                        st.success(
                            f"Added: {f.name} ({len(docs)} chunks) — "
                            f"parse {parse_seconds:.1f}s · embeddings + Qdrant {index_seconds:.1f}s "
                            f"· total {total_seconds:.1f}s"
                        )
                    except Exception as e:
                        st.error(f"Failed: {f.name} — {e}")
                    finally:
                        if tmp_path:
                            Path(tmp_path).unlink(missing_ok=True)
            st.rerun()
        else:
            st.warning("No files selected.")

    # ── Section 2: Web URL loader ──────────────────────────────────────────────
    st.markdown("**Web Pages**")
    url_input = st.text_area(
        "URLs (one per line)",
        key=f"url_area_{active_sid}",
        height=80,
        label_visibility="collapsed",
        placeholder="https://example.com/paper",
    )
    if st.button("Load URLs", use_container_width=True, key="btn_load_urls"):
        urls = [u.strip() for u in url_input.splitlines() if u.strip()]
        if urls:
            with st.spinner("Loading web pages…"):
                for url in urls:
                    try:
                        started = time.perf_counter()
                        docs = load_webpage(
                            url,
                            asset_dir=build_asset_dir(active_sid, url),
                        )
                        parse_seconds = time.perf_counter() - started
                        index_started = time.perf_counter()
                        add_paper(docs, active_sid)
                        index_seconds = time.perf_counter() - index_started
                        st.success(
                            f"Loaded: {url[:60]} ({len(docs)} chunks) — "
                            f"parse {parse_seconds:.1f}s · embeddings + Qdrant {index_seconds:.1f}s"
                        )
                    except Exception as e:
                        st.error(f"Failed: {url[:60]} — {e}")
            st.rerun()
        else:
            st.warning("Enter at least one URL.")

    # ── Section 3: ArXiv loader ────────────────────────────────────────────────
    st.markdown("**ArXiv Papers**")
    arxiv_title = st.text_input(
        "Paper title or ArXiv ID",
        key=f"arxiv_input_{active_sid}",
        label_visibility="collapsed",
        placeholder="1706.03762  or  Attention Is All You Need",
    )
    if st.button("Load ArXiv Paper", use_container_width=True, key="btn_load_arxiv"):
        if arxiv_title.strip():
            with st.spinner("Loading from ArXiv…"):
                try:
                    started = time.perf_counter()
                    docs = load_arxiv(
                        arxiv_title.strip(),
                        asset_dir=build_asset_dir(active_sid, f"arxiv-{arxiv_title.strip()}"),
                    )
                    parse_seconds = time.perf_counter() - started
                    index_started = time.perf_counter()
                    add_paper(docs, active_sid)
                    index_seconds = time.perf_counter() - index_started
                    loaded_title = docs[0].metadata.get("title") if docs else arxiv_title.strip()
                    st.success(
                        f"Loaded: {loaded_title} ({len(docs)} chunks) — "
                        f"parse {parse_seconds:.1f}s · embeddings + Qdrant {index_seconds:.1f}s"
                    )
                except Exception as e:
                    st.error(f"Failed: {e}")
            st.rerun()
        else:
            st.warning("Enter a paper title or ArXiv ID.")

    # ── Loaded Documents list ──────────────────────────────────────────────────
    st.divider()
    st.markdown("### Loaded Documents")
    try:
        doc_titles = list_papers(active_sid)
    except Exception:
        doc_titles = None
    if doc_titles is None:
        st.caption("Could not load document list — try refreshing.")
    elif doc_titles:
        for title in doc_titles:
            st.markdown(f"- {title}")
    else:
        st.caption("No documents loaded yet.")

# ── Page header ────────────────────────────────────────────────────────────────
st.title("📚 Papeer — Research Paper Assistant")
st.markdown(
    "🔍 **Ask questions** from your uploaded papers &nbsp;·&nbsp; "
    "✅ **Verify claims** against recent literature &nbsp;·&nbsp; "
    "🌐 **Search the web** for the latest findings\n\n"
    "> Upload documents in the sidebar and start chatting below."
)
st.divider()

# ── Chat display ───────────────────────────────────────────────────────────────
for msg in st.session_state.chats.get(active_sid, []):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Chat input ─────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask about your papers, verify a claim, or search the web…"):
    is_btw = prompt.strip().lower().startswith("/btw")

    if is_btw:
        query = prompt.strip()[4:].strip()

        with st.chat_message("user"):
            st.markdown(prompt)
            st.caption("Side channel — not saved to session history.")

        with st.chat_message("assistant"):
            if not query:
                st.markdown("Please add a question after `/btw`, e.g. `/btw What is attention?`")
            else:
                placeholder = st.empty()
                response_text = ""
                try:
                    for chunk in handle_btw(query):
                        response_text += chunk
                        placeholder.markdown(response_text + "▌")
                    placeholder.markdown(response_text)
                except Exception as exc:
                    logger.exception("PaPEER /btw request failed")
                    st.error(user_facing_error(exc))
            st.caption("Side channel — not saved to session history.")

    else:
        if active_sid not in st.session_state.chats:
            st.session_state.chats[active_sid] = []
        is_first_message = len(st.session_state.chats[active_sid]) == 0

        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.chats[active_sid].append({"role": "user", "content": prompt})
        if is_first_message:
            maybe_rename_session(active_sid, prompt)

        input_state = {
            "messages": [HumanMessage(content=prompt)],
            "session_id": active_sid,
            "query": prompt,
            "route": None,
            "retrieved_docs": [],
            "retrieval_attempts": 0,
            "claim_verdict": None,
            "claim_source": None,
            "superseding_papers": [],
            "answer": None,
            "is_relevant": None,
            "rewrite_count": 0,
        }
        config = {"configurable": {"thread_id": active_sid}}

        with st.chat_message("assistant"):
            try:
                # generate_answer_node currently uses model.invoke(), not a
                # token-streaming API. Read the completed graph result once
                # instead of concatenating messages-mode callback events.
                with st.spinner("Researching and generating your answer..."):
                    graph_result = graph.invoke(input_state, config)

                response_text = (
                    content_to_text(graph_result.get("answer"))
                    or "No response generated."
                )
                st.markdown(response_text)

            except Exception as exc:
                logger.exception("PaPEER LangGraph execution failed")
                response_text = user_facing_error(exc)
                st.error(response_text)

        st.session_state.chats[active_sid].append(
            {"role": "assistant", "content": response_text}
        )

        if is_first_message:
            st.rerun()

# ── Latest graph state for the active chat ─────────────────────────────────────
try:
    latest_snapshot = graph.get_state(
        {"configurable": {"thread_id": active_sid}}
    )
    if latest_snapshot and latest_snapshot.values:
        with st.expander("📊 Latest Graph State", expanded=False):
            st.json(_serialize_state(latest_snapshot.values))
except Exception:
    logger.exception(
        "Could not load the latest graph state for session %s", active_sid
    )
