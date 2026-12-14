"""DocMind AI: dark dashboard for private, offline document questions.

Run with:  streamlit run app.py
"""
import html
from dataclasses import asdict
from pathlib import Path

import streamlit as st

from config import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    MAX_UPLOAD_MB,
    MAX_DISTANCE,
    NOT_FOUND_MESSAGE,
    OLLAMA_HOST,
    SUPPORTED_EXTENSIONS,
    TOP_K,
    UPLOAD_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)
from src.document_loader import (
    DocumentError,
    check_upload,
    file_type_label,
    load_document_chunks,
    pdf_page_count,
    read_pages,
    sha256_bytes,
)
from src.ollama_client import OllamaClient, OllamaError
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStore, VectorStoreError
from utils.citations import citation_label, make_snippet
from utils.quiz_generator import QuizError

NAV_ITEMS = ["Dashboard", "My documents", "Compare", "Quiz", "Settings"]

st.set_page_config(page_title="DocMind AI", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
.stApp { background: #0b1220; color: #e2e8f0; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #0e1729; border-right: 1px solid #1e2a44; }
[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
h1, h2, h3, h4 { color: #f1f5f9 !important; }
.dm-brand { font-size: 1.35rem; font-weight: 700; color: #f8fafc; letter-spacing: .2px; }
.dm-brand span { color: #38bdf8; }
.dm-sub { font-size: .78rem; color: #7c8aa5; }
.dm-topbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; flex-wrap: wrap; gap: 8px; }
.dm-page-title { font-size: 1.3rem; font-weight: 600; color: #f1f5f9; }
.dm-chips { display: flex; gap: 8px; flex-wrap: wrap; }
.dm-chip { font-size: .75rem; padding: 4px 10px; border-radius: 999px; border: 1px solid #1e2b47; background: #111c31; color: #cbd5e1; }
.dm-ok { color: #4ade80; border-color: #166534; background: #0f2a1d; }
.dm-warn { color: #fbbf24; border-color: #854d0e; background: #2a1f0b; }
.dm-bad { color: #f87171; border-color: #7f1d1d; background: #2a1212; }
.dm-card { background: #111c31; border: 1px solid #1e2b47; border-radius: 14px; padding: 16px 18px; margin-bottom: 14px; }
.dm-card-title { font-size: 1rem; font-weight: 600; color: #f1f5f9; }
.dm-muted { font-size: .8rem; color: #7c8aa5; }
.dm-stat-label { color: #7c8aa5; font-size: .75rem; }
.dm-stat-value { color: #f1f5f9; font-size: 1rem; font-weight: 600; margin-top: 2px; }
.dm-stat-ok { color: #4ade80; }
.dm-viewer { background: #f8fafc; color: #0f172a; border-radius: 10px; padding: 18px 20px; max-height: 420px; overflow-y: auto;
  white-space: pre-wrap; font-family: Consolas, 'Courier New', monospace; font-size: .85rem; line-height: 1.5; }
.dm-user { background: #1c2b4a; border: 1px solid #2b4170; border-radius: 14px; padding: 10px 14px; margin: 8px 0 8px auto;
  max-width: 92%; color: #e2e8f0; white-space: pre-wrap; }
.dm-ai-label { font-size: .75rem; color: #7c8aa5; margin-top: 10px; }
.dm-ai { background: #0f1a2e; border: 1px solid #1e2b47; border-radius: 14px; padding: 12px 14px; color: #e2e8f0;
  white-space: pre-wrap; line-height: 1.55; }
.dm-cite { display: inline-block; background: #0c2a3a; color: #67e8f9; border: 1px solid #155e75; border-radius: 999px;
  padding: 2px 10px; font-size: .75rem; margin: 6px 4px 0 0; }
.stButton > button { border-radius: 10px; }
div[data-testid="stForm"] { border: 1px solid #1e2b47; border-radius: 14px; background: #0f1a2e; }
</style>
"""


def esc(value) -> str:
    return html.escape(str(value))


# ---------- Cached services ----------

@st.cache_resource(show_spinner="Loading the local embedding model...")
def get_store() -> VectorStore:
    return VectorStore()


@st.cache_data(ttl=15, show_spinner=False)
def get_ollama_status():
    return OllamaClient().status()


@st.cache_data(show_spinner=False)
def get_pages(path_str: str, modified: float):
    return read_pages(Path(path_str))


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "compare_result" not in st.session_state:
        st.session_state.compare_result = None
    if "quiz" not in st.session_state:
        st.session_state.quiz = None
    if "quiz_gen" not in st.session_state:
        st.session_state.quiz_gen = 0
    if "quiz_score" not in st.session_state:
        st.session_state.quiz_score = None
    if "page_index" not in st.session_state:
        st.session_state.page_index = 0
    if "viewer_doc" not in st.session_state:
        st.session_state.viewer_doc = None
    if "index_results" not in st.session_state:
        st.session_state.index_results = []


# ---------- Layout pieces ----------

def render_topbar(status, doc_count: int) -> None:
    if not status.running:
        ollama_chip = '<span class="dm-chip dm-bad">Ollama: offline</span>'
    elif not status.model_ready:
        ollama_chip = '<span class="dm-chip dm-warn">Model missing</span>'
    else:
        ollama_chip = '<span class="dm-chip dm-ok">Model ready</span>'

    st.markdown(
        f"""
        <div class="dm-topbar">
          <div class="dm-page-title">DocMind AI</div>
          <div class="dm-chips">
            {ollama_chip}
            <span class="dm-chip">LLM: {esc(LLM_MODEL)}</span>
            <span class="dm-chip">Embeddings: {esc(EMBEDDING_MODEL)}</span>
            <span class="dm-chip">Documents: {doc_count}</span>
            <span class="dm-chip dm-ok">100% local</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(status) -> str:
    with st.sidebar:
        st.markdown('<div class="dm-brand">DocMind <span>AI</span></div>', unsafe_allow_html=True)
        st.markdown('<div class="dm-sub">Private offline knowledge assistant</div>', unsafe_allow_html=True)
        st.write("")
        page = st.radio("Navigate", NAV_ITEMS, key="nav", label_visibility="collapsed")
        st.divider()

        if status.running and status.model_ready:
            st.success("Local model ready")
        elif status.running:
            st.warning("Model not downloaded")
        else:
            st.error("Ollama is offline")
        st.caption(status.message)
        if st.button("Refresh status", use_container_width=True):
            get_ollama_status.clear()
            st.rerun()
        st.caption("No API keys. Your documents never leave this computer.")
    return page


def render_dashboard(store, docs, rag) -> None:
    if not docs:
        st.info("No documents yet. Open **My documents** in the sidebar to upload your first file.")
        return

    names = [d.name for d in docs]
    left, right = st.columns([1.9, 1.0], gap="large")

    with left:
        selected = st.selectbox("Document", names, key="dash_doc")
        doc = next(d for d in docs if d.name == selected)
        render_viewer(doc)

    with right:
        render_chat(names, rag)


def render_viewer(doc) -> None:
    path = UPLOAD_DIR / doc.name
    if not path.exists():
        st.warning("The original file is missing from data/uploads. Upload it again to preview it.")
        return

    try:
        pages = get_pages(str(path), path.stat().st_mtime)
    except DocumentError as exc:
        st.error(str(exc))
        return

    is_pdf = pages[0].kind == "pdf"
    total = len(pages)
    if st.session_state.viewer_doc != doc.name:
        st.session_state.viewer_doc = doc.name
        st.session_state.page_index = 0
    index = min(st.session_state.page_index, total - 1)

    position = f"Page {index + 1} of {total}" if is_pdf else "Full text"
    st.markdown(f'<div class="dm-card-title">{esc(doc.name)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="dm-muted">{esc(position)} · {esc(file_type_label(doc.name))}</div>', unsafe_allow_html=True)
    if is_pdf and total > 1:
        prev_col, _, next_col = st.columns([1, 3, 1])
        if prev_col.button("Previous page", disabled=index == 0, use_container_width=True):
            st.session_state.page_index = index - 1
            st.rerun()
        if next_col.button("Next page", disabled=index >= total - 1, use_container_width=True):
            st.session_state.page_index = index + 1
            st.rerun()

    body = pages[index].text.strip() or "(This page has no selectable text.)"
    st.markdown(f'<div class="dm-viewer">{esc(body)}</div>', unsafe_allow_html=True)

    size_kb = path.stat().st_size / 1024
    size_text = f"{size_kb / 1024:.1f} MB" if size_kb >= 1024 else f"{size_kb:.0f} KB"
    pages_text = str(pdf_page_count(path) or "-") if is_pdf else "-"
    processed = f"{index + 1} / {total}" if is_pdf else "1 / 1"

    stats = st.columns(4)
    cards = [
        ("Size", size_text),
        ("Type", file_type_label(doc.name)),
        ("Pages", pages_text),
        ("Status", "Indexed"),
    ]
    for col, (label, value) in zip(stats, cards):
        col.markdown(
            f'<div class="dm-stat-label">{label}</div>'
            f'<div class="dm-stat-value {"dm-stat-ok" if label == "Status" else ""}">{esc(value)}</div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown('<div class="dm-card-title">Processing</div>', unsafe_allow_html=True)
    proc = st.columns(4)
    proc_cards = [
        ("Chunks indexed", str(doc.chunks)),
        ("Pages processed", processed),
        ("Vector status", "Complete"),
        ("Chunk size", f"{CHUNK_SIZE} chars, {CHUNK_OVERLAP} overlap"),
    ]
    for col, (label, value) in zip(proc, proc_cards):
        col.markdown(
            f'<div class="dm-stat-label">{label}</div><div class="dm-stat-value">{esc(value)}</div>',
            unsafe_allow_html=True,
        )


def render_chat(names: list[str], rag) -> None:
    head_left, head_right = st.columns([3, 1])
    head_left.markdown('<div class="dm-card-title">Document Intelligence</div>', unsafe_allow_html=True)
    if head_right.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    scope = st.selectbox("Search in", ["All documents"] + names, key="chat_scope")
    history = st.container(height=430)

    with st.form("ask_form", clear_on_submit=True):
        question = st.text_area(
            "Question",
            placeholder="Ask about your documents, code or notes...",
            height=90,
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Send", type="primary", use_container_width=True)

    if submitted:
        handle_question(question, None if scope == "All documents" else scope, rag)

    with history:
        render_messages()


def handle_question(raw_question: str, source, rag) -> None:
    try:
        question = RAGPipeline.validate_question(raw_question)
    except ValueError as exc:
        st.session_state.messages.append({"role": "error", "text": str(exc)})
        return

    st.session_state.messages.append({"role": "user", "text": question})

    if rag is None:
        st.session_state.messages.append({"role": "error", "text": "The vector database is not available. Check the error above."})
        return
    status = get_ollama_status()
    if not (status.running and status.model_ready):
        st.session_state.messages.append({"role": "error", "text": f"The local model is not ready. {status.message}"})
        return

    try:
        with st.spinner("Searching your documents and asking the local model..."):
            result = rag.answer(question, source)
    except (OllamaError, ValueError) as exc:
        st.session_state.messages.append({"role": "error", "text": str(exc)})
        return

    st.session_state.messages.append({
        "role": "assistant",
        "text": result.text,
        "found": result.found,
        "citations": [asdict(hit) for hit in result.citations],
    })


def render_messages() -> None:
    if not st.session_state.messages:
        st.caption("Ask a question to start. Answers always cite the passages they come from.")
        return
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f'<div class="dm-user">{esc(message["text"])}</div>', unsafe_allow_html=True)
        elif message["role"] == "error":
            st.error(message["text"])
        else:
            st.markdown(
                f'<div class="dm-ai-label">DocMind Assistant</div>'
                f'<div class="dm-ai">{esc(message["text"])}</div>',
                unsafe_allow_html=True,
            )
            if message["found"] and message["citations"]:
                chips = "".join(
                    f'<span class="dm-cite">{esc(citation_label(c["source"], c["location"]))}</span>'
                    for c in message["citations"]
                )
                st.markdown(chips, unsafe_allow_html=True)
                with st.expander(f"Source passages ({len(message['citations'])})"):
                    for c in message["citations"]:
                        st.markdown(f"**{esc(c['source'])}**, {esc(c['location'])}")
                        st.caption(make_snippet(c["text"]))
            elif not message["found"]:
                st.caption(f"No supported answer was found. {NOT_FOUND_MESSAGE}")


def index_uploads(files, store: VectorStore) -> list[tuple[str, str]]:
    progress = st.progress(0.0, text="Starting...")
    results: list[tuple[str, str]] = []
    for position, uploaded in enumerate(files, start=1):
        name = uploaded.name.replace("\\", "/").split("/")[-1]
        progress.progress((position - 1) / len(files), text=f"Indexing {name}...")
        data = uploaded.getvalue()
        try:
            check_upload(name, len(data))
            digest = sha256_bytes(data)
            existing = store.find_document(name)
            if existing and existing.file_hash == digest:
                results.append(("info", f"{name} is already indexed with the same content. Skipped."))
                continue

            # Index from a temporary copy first; the real file is replaced only on success
            temp_path = UPLOAD_DIR / f".incoming-{digest[:16]}{Path(name).suffix.lower()}"
            temp_path.write_bytes(data)
            try:
                chunks = load_document_chunks(temp_path, source=name)
                count = store.index_document(name, digest, chunks)
            finally:
                temp_path.unlink(missing_ok=True)

            (UPLOAD_DIR / name).write_bytes(data)
            results.append(("success", f"{name}: {count} chunks indexed."))
        except (DocumentError, VectorStoreError, ValueError) as exc:
            results.append(("error", f"{name}: {exc}"))
    progress.progress(1.0, text="Finished")
    get_pages.clear()
    return results


def render_documents(store, docs) -> None:
    st.subheader("Upload documents")
    st.caption(
        f"Supported: PDF, DOCX, TXT, MD and code files. Maximum {MAX_UPLOAD_MB} MB per file. "
        "Files are processed and stored on this computer only."
    )
    files = st.file_uploader(
        "Choose files",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
        key="uploader",
    )
    if st.button("Index selected files", type="primary", disabled=not files or store is None):
        with st.spinner("Reading, chunking and embedding files..."):
            st.session_state.index_results = index_uploads(files, store)
        st.rerun()

    # Results survive the rerun below, so the user can read what happened
    for kind, message in st.session_state.pop("index_results", []) or []:
        getattr(st, kind)(message)

    st.divider()
    st.subheader(f"Indexed documents ({len(docs)})")
    if not docs:
        st.info("Nothing is indexed yet.")
        return

    header = st.columns([4, 2, 2, 1])
    header[0].markdown("**File**")
    header[1].markdown("**Type**")
    header[2].markdown("**Chunks**")
    for doc in docs:
        cols = st.columns([4, 2, 2, 1])
        cols[0].write(doc.name)
        cols[1].write(file_type_label(doc.name))
        cols[2].write(str(doc.chunks))
        if cols[3].button("Delete", key=f"delete_{doc.name}"):
            store.delete_document(doc.name)
            (UPLOAD_DIR / doc.name).unlink(missing_ok=True)
            get_pages.clear()
            st.rerun()


def render_compare(docs, rag) -> None:
    st.subheader("Compare two documents")
    if len(docs) < 2:
        st.info("Upload at least two documents to compare them.")
        return
    if rag is None:
        st.error("The vector database is not available.")
        return

    names = [d.name for d in docs]
    left, right = st.columns(2)
    doc_a = left.selectbox("Document A", names, index=0, key="cmp_a")
    doc_b = right.selectbox("Document B", names, index=1, key="cmp_b")
    focus = st.text_input("Focus (optional)", placeholder="e.g. pricing, specifications, deadlines", key="cmp_focus")

    if st.button("Compare documents", type="primary"):
        if doc_a == doc_b:
            st.warning("Choose two different documents.")
        else:
            try:
                with st.spinner("Comparing passages with the local model..."):
                    st.session_state.compare_result = rag.compare(doc_a, doc_b, focus)
            except (OllamaError, ValueError) as exc:
                st.error(str(exc))

    result = st.session_state.compare_result
    if result is None:
        return
    st.markdown(f'<div class="dm-card"><div class="dm-ai">{esc(result.text)}</div></div>', unsafe_allow_html=True)
    with st.expander(f"Passages used from {doc_a}"):
        for hit in result.hits_a:
            st.markdown(f"**{esc(hit.location)}**")
            st.caption(make_snippet(hit.text))
    with st.expander(f"Passages used from {doc_b}"):
        for hit in result.hits_b:
            st.markdown(f"**{esc(hit.location)}**")
            st.caption(make_snippet(hit.text))


def render_quiz(docs, rag) -> None:
    st.subheader("Quiz generator")
    if not docs:
        st.info("Upload study material first.")
        return
    if rag is None:
        st.error("The vector database is not available.")
        return

    names = [d.name for d in docs]
    left, right = st.columns([2, 1])
    material = left.selectbox("Study material", names, key="quiz_doc")
    count = right.slider("Number of questions", 3, 10, 5, key="quiz_count")

    if st.button("Generate quiz", type="primary"):
        try:
            with st.spinner("Writing questions from your material..."):
                questions = rag.generate_quiz(material, count)
            st.session_state.quiz = {"source": material, "questions": questions}
            st.session_state.quiz_gen += 1
            st.session_state.quiz_score = None
        except (OllamaError, QuizError, ValueError) as exc:
            st.error(str(exc))

    quiz = st.session_state.quiz
    if not quiz:
        return

    gen = st.session_state.quiz_gen
    st.caption(f"Questions from: {quiz['source']}")
    with st.form(f"quiz_form_{gen}"):
        for index, item in enumerate(quiz["questions"], start=1):
            st.markdown(f"**{index}. {esc(item.question)}**", unsafe_allow_html=True)
            st.radio(
                f"Answer {index}",
                item.options,
                index=None,
                key=f"quiz_{gen}_{index}",
                label_visibility="collapsed",
            )
        checked = st.form_submit_button("Check answers", type="primary")

    if checked:
        score = 0
        for index, item in enumerate(quiz["questions"], start=1):
            chosen = st.session_state.get(f"quiz_{gen}_{index}")
            if chosen and chosen[:1] == item.answer:
                score += 1
        st.session_state.quiz_score = (score, len(quiz["questions"]))

    if st.session_state.quiz_score:
        score, total = st.session_state.quiz_score
        st.success(f"Score: {score} / {total}")
        for index, item in enumerate(quiz["questions"], start=1):
            chosen = st.session_state.get(f"quiz_{gen}_{index}")
            if chosen and chosen[:1] != item.answer:
                st.write(f"Question {index}: the correct answer is {item.answer}.")


def render_settings(store, status) -> None:
    st.subheader("Settings and status")
    st.markdown(
        f"""
        <div class="dm-card">
          <div class="dm-card-title">Current configuration</div>
          <div class="dm-muted">Change these with environment variables. See the README.</div>
          <br>
          Ollama address: <code>{esc(OLLAMA_HOST)}</code><br>
          Language model: <code>{esc(LLM_MODEL)}</code><br>
          Embedding model: <code>{esc(EMBEDDING_MODEL)}</code><br>
          Chunk size and overlap: {CHUNK_SIZE} and {CHUNK_OVERLAP} characters<br>
          Passages per question: {TOP_K}<br>
          Maximum match distance: {MAX_DISTANCE} (lower is stricter)
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f"**Ollama:** {esc(status.message)}", unsafe_allow_html=True)
    if status.models:
        st.markdown("**Installed models:** " + ", ".join(esc(m) for m in status.models), unsafe_allow_html=True)
    if store is not None:
        st.markdown(f"**Chunks stored:** {store.count()}")
    st.caption("Model setup: install Ollama, then run `ollama pull qwen2.5:3b`.")


# ---------- Main ----------

init_state()
st.markdown(CSS, unsafe_allow_html=True)

store = None
store_error = None
try:
    store = get_store()
except VectorStoreError as exc:
    store_error = str(exc)

ollama_status = get_ollama_status()
page = render_sidebar(ollama_status)

docs = store.list_documents() if store is not None else []
rag = RAGPipeline(store, OllamaClient()) if store is not None else None

render_topbar(ollama_status, len(docs))
if store_error:
    st.error(store_error)

if page == "Dashboard":
    render_dashboard(store, docs, rag)
elif page == "My documents":
    render_documents(store, docs)
elif page == "Compare":
    render_compare(docs, rag)
elif page == "Quiz":
    render_quiz(docs, rag)
else:
    render_settings(store, ollama_status)
