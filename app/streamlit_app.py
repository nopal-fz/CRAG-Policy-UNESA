import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import streamlit as st

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

import importlib.util
from html import escape as html_escape
from pathlib import Path

from src.indexing.index_qdrant import index_chunks
from src.llm import default_model, get_chat_model, llm_provider
from src.retrieval.hybrid_retriever import build_bm25
from src.retrieval.reranker import Reranker
from src.retrieval.query_transform import QueryTransformer
from src.retrieval.crag import crag_retrieve
from src.generation.ollama_generate import OllamaAnswerer
from langsmith import Client as LangSmithClient, traceable
from langsmith.run_helpers import get_current_run_tree, tracing_context


st.set_page_config(page_title="Tanya Pedoman Akademik UNESA", layout="wide")

CSS = """
<style>
.block-container {max-width: 1120px; padding-top: 3.6rem; padding-bottom: 3rem;}
h1, h2, h3 {letter-spacing: -0.015em;}
.hero-eyebrow {font-size: 0.78rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: #1D4ED8; margin-bottom: 0.35rem;}
.hero-title {font-size: 2.15rem; font-weight: 700; line-height: 1.15; margin: 0 0 0.5rem 0; color: #0F172A;}
.hero-sub {font-size: 1.02rem; color: #475569; max-width: 680px; margin: 0 0 1.6rem 0; line-height: 1.6;}
.section-label {font-size: 0.8rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #64748B; margin: 0.4rem 0 0.6rem 0;}
.cite {display: inline-block; margin-top: 0.4rem; padding: 0.35rem 0.75rem; border-radius: 8px; background: #EEF2FF; color: #1E3A8A; font-size: 0.85rem; font-weight: 500;}
.app-footer {margin: 3rem 0 0.9rem 0; border-top: 1px solid #E2E6EE;}
.foot-text {color: #64748B; font-size: 0.85rem;}
.foot-text a {color: #1D4ED8; text-decoration: none;}
div[data-testid="stExpander"] pre, div[data-testid="stText"] {font-size: 0.86rem; line-height: 1.55; color: #334155;}
div[data-testid="stForm"] {background: #FFFFFF; border: 1px solid #E2E6EE; border-radius: 14px; padding: 1rem 1.1rem 0.6rem 1.1rem;}
div[data-testid="stVerticalBlockBorderWrapper"] {background: #FFFFFF;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"
PDF_PATH = ROOT / "data" / "pedoman-akademik-unesa-2024.pdf"
PROVIDER = llm_provider()
# 0 = unlimited; hosted demos set this to protect the shared API quota
MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS_PER_SESSION", "0"))
# CRAG gate thresholds. 0 lets the answer prompt decide when to abstain: on the golden set
# this answered 86% of answerable questions correctly vs 69% with 0.10/0.05, while
# abstaining on 13/15 unanswerable ones (14/15 with the gate). See README > Evaluation.
MIN_RERANK = float(os.getenv("GATE_MIN_RERANK", "0"))
MIN_COV = float(os.getenv("GATE_MIN_COV", "0"))
# Off by default: with the gate at 0 the first attempt (the original question) always
# passes, so the extra variants were never used and only cost 3 LLM calls.
USE_QUERY_TRANSFORM = os.getenv("QUERY_TRANSFORM", "0").strip().lower() in {"1", "true", "yes"}


def _secrets_to_env(keys) -> None:
    """Copy Streamlit secrets into os.environ when missing.

    Streamlit Community Cloud exports root-level secrets as env vars only when the app
    process starts, so secrets added or edited while it runs are visible in st.secrets
    but not to os.getenv or the LangSmith client until a reboot.
    """
    try:
        secrets = dict(st.secrets)
    except Exception:  # no secrets file (local runs)
        return
    for key in keys:
        if key in secrets:
            # secrets win: env vars may hold a value from before the secret was edited
            os.environ[key] = str(secrets[key]).strip()


_secrets_to_env(["LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT", "LANGSMITH_WORKSPACE_ID"])
# LangSmith: traces are sent only when both are set; the thumbs feedback widget follows
TRACING_ON = os.getenv("LANGSMITH_TRACING", "").strip().lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_chunks():
    """Use data/chunks.jsonl when present, otherwise parse and chunk the PDF in-process."""
    if CHUNKS_PATH.exists():
        return [json.loads(l) for l in open(CHUNKS_PATH, "r", encoding="utf-8")]
    pages = _load_script("ingest_pdf").extract_pages(str(PDF_PATH))
    return _load_script("chunk").chunk_pages(pages)


@st.cache_resource
def load_retrieval():
    embedder = SentenceTransformer("intfloat/multilingual-e5-small")
    reranker = Reranker("BAAI/bge-reranker-base", device=None)
    chunks = load_chunks()

    qdrant_url = os.getenv("QDRANT_URL")
    if qdrant_url:
        client = QdrantClient(url=qdrant_url)  # expects an index built by src/indexing/index_qdrant.py
    else:
        client = QdrantClient(location=":memory:")  # the corpus is small enough to index at startup
        index_chunks(client, embedder, chunks)

    chunks_payload = [{
        "chunk_id": c["chunk_id"],
        "text": c["text"],
        "bab": c.get("bab",""),
        "section": c.get("section",""),
        "subsection": c.get("subsection",""),
        "page_start": c.get("page_start"),
        "page_end": c.get("page_end"),
    } for c in chunks]

    bm25 = build_bm25(chunks_payload)
    return client, embedder, reranker, chunks_payload, bm25


@st.cache_resource
def warm_state():
    """Shared across sessions: whether the models have been loaded on this server."""
    return {"ready": False}


@st.cache_resource
def load_llm(model: str):
    qt = QueryTransformer(llm=get_chat_model(model, temperature=0.0))
    answerer = OllamaAnswerer(llm=get_chat_model(model, temperature=0.1))
    return qt, answerer


def rujukan_str(p):
    start, end = p.get("page_start"), p.get("page_end")
    pages = f"hlm {start}" if start == end else f"hlm {start}-{end}"
    sec = (p.get("section", "") or "").strip()
    bab = (p.get("bab", "") or "").strip()
    if bab and sec:
        return f"{bab} – {sec} ({pages})"
    return f"{bab or 'Pendahuluan'} ({pages})"


@traceable(
    name="crag_question",
    process_inputs=lambda d: {"question": d["question"], "model": d["model"]},
    process_outputs=lambda o: {
        "answer": o["answer"],
        "used_chunk": o["top"][0]["payload"].get("text", "") if o["top"] else "",
        "sources": [rujukan_str(h["payload"]) for h in o["top"]],
    },
)
def run_question(question: str, model: str, components, qt, answerer):
    """One user question = one LangSmith trace: retrieval steps and the LLM call nest under it."""
    client, embedder, reranker, chunks_payload, bm25 = components
    top, debug = crag_retrieve(
        question=question,
        client=client,
        embedder=embedder,
        chunks_payload=chunks_payload,
        bm25=bm25,
        reranker=reranker,
        qt=qt if USE_QUERY_TRANSFORM else None,
        min_rerank=MIN_RERANK,
        min_cov=MIN_COV,
    )
    answer = answerer.answer(question, top)
    run = get_current_run_tree()
    return {"answer": answer, "top": top, "debug": debug, "run_id": str(run.id) if run else None}


@st.cache_resource
def _langsmith_client(api_key: str, api_url: str, workspace_id: str = ""):
    return LangSmithClient(api_key=api_key, api_url=api_url or None, workspace_id=workspace_id or None)


def langsmith_client():
    """Explicit client from secrets/env, cached per key so an edited key takes effect at once."""
    return _langsmith_client(os.getenv("LANGSMITH_API_KEY", ""), os.getenv("LANGSMITH_ENDPOINT", ""),
                             os.getenv("LANGSMITH_WORKSPACE_ID", ""))


@st.cache_data(ttl=300, show_spinner=False)
def langsmith_status(api_key: str, api_url: str, workspace_id: str = "") -> str:
    """Cheap authenticated call so the settings panel can say whether the key is accepted."""
    try:
        next(iter(_langsmith_client(api_key, api_url, workspace_id).list_projects(limit=1)), None)
        return "key diterima"
    except Exception as e:
        return f"key ditolak atau tidak bisa terhubung ({type(e).__name__})"


def send_feedback(run_id: str, score: int) -> None:
    try:
        langsmith_client().create_feedback(run_id, key="user_thumbs", score=score)
    except Exception as e:  # feedback must never break the app
        st.toast(f"Feedback tidak terkirim: {e}")


EXAMPLES = [
    "Berapa lama maksimal cuti akademik?",
    "Berapa IPK minimal untuk dinyatakan lulus?",
    "Berapa skor TOEFL minimal untuk yudisium?",
    "Apa sanksi menyontek atau plagiasi?",
    "Berapa nominal UKT prodi Sains Data?",
]
REPO_URL = "https://github.com/nopal-fz/CRAG-Policy-UNESA"


def split_reference(answer: str):
    """Separate the trailing 'Rujukan: ...' line so it can be shown as a citation chip."""
    lines = answer.rstrip().splitlines()
    if lines and lines[-1].strip().startswith("Rujukan:"):
        return "\n".join(lines[:-1]).strip(), lines[-1].strip().removeprefix("Rujukan:").strip().rstrip(".")
    return answer.strip(), ""


# Header
st.markdown(
    """
    <div class="hero-eyebrow">Pedoman Akademik UNESA 2024</div>
    <h1 class="hero-title">Tanya pedoman akademik</h1>
    <p class="hero-sub">Jawaban diambil langsung dari pedoman lengkap dengan section dan halamannya.
    Kalau pedoman tidak membahasnya, sistem menjawab "Tidak ditemukan".</p>
    """,
    unsafe_allow_html=True,
)

# Input
with st.form("ask", clear_on_submit=False, border=False):
    c_in, c_btn = st.columns([5, 1], vertical_alignment="bottom")
    with c_in:
        typed = st.text_input(
            "Pertanyaan",
            key="question",
            placeholder="Contoh: Bagaimana prosedur cuti akademik?",
            label_visibility="collapsed",
        )
    with c_btn:
        submitted = st.form_submit_button("Tanya", type="primary", use_container_width=True)

picked = st.pills("Coba contoh:", EXAMPLES, selection_mode="single", key="example")

if not warm_state()["ready"]:
    st.caption("Pertanyaan pertama setelah app lama tidak dibuka butuh 1 sampai 2 menit untuk menyiapkan model. Setelah itu jawaban keluar dalam beberapa detik.")

# Settings widgets live in the footer; read their last values here so models load first
llm_model = st.session_state.get("llm_model") or default_model()
show_debug = st.session_state.get("show_debug", False)


question = None
if submitted and typed.strip():
    question = typed.strip()
elif submitted:
    st.warning("Tulis pertanyaannya dulu.")
elif picked and picked != st.session_state.get("last_example"):
    question = picked
st.session_state["last_example"] = picked

if question:
    asked = st.session_state.get("asked", 0)
    if MAX_QUESTIONS and asked >= MAX_QUESTIONS:
        st.warning(f"Batas demo {MAX_QUESTIONS} pertanyaan per sesi tercapai. Muat ulang halaman untuk sesi baru.")
    else:
        st.session_state["asked"] = asked + 1
        # Models load on the first question, so the page itself shows up immediately
        warm = warm_state()
        if not warm["ready"]:
            with st.spinner("Menyiapkan model dan indeks. Ini cuma terjadi sekali, sekitar 1 sampai 2 menit..."):
                load_retrieval()
            warm["ready"] = True
        components = load_retrieval()
        qt, answerer = load_llm(llm_model)
        with st.spinner("Mencari di pedoman dan menyusun jawaban..."):
            if TRACING_ON:
                with tracing_context(enabled=True, client=langsmith_client(),
                                     project_name=os.getenv("LANGSMITH_PROJECT") or "crag-unesa-demo"):
                    out = run_question(question, llm_model, components, qt, answerer)
            else:
                out = run_question(question, llm_model, components, qt, answerer)
        st.session_state["result"] = {"question": question, **out}

result = st.session_state.get("result")
if result:
    body, ref = split_reference(result["answer"])
    not_found = body.lower().startswith("tidak ditemukan")

    col_ans, col_src = st.columns([3, 2], gap="large")

    with col_ans:
        st.markdown('<div class="section-label">Jawaban</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(f"**{result['question']}**")
            if not_found:
                st.info(body)
            else:
                st.markdown(body)  # st.markdown escapes HTML, so model output is safe to render
                if ref:
                    st.markdown(f'<span class="cite">Rujukan: {html_escape(ref)}</span>', unsafe_allow_html=True)
        if TRACING_ON and result.get("run_id"):
            rid = result["run_id"]
            c_q, c_fb = st.columns([3, 1], vertical_alignment="center")
            c_q.caption("Jawabannya membantu?")
            with c_fb:
                vote = st.feedback("thumbs", key=f"fb-{rid}")
            if vote is not None and st.session_state.get("fb_sent") != rid:
                send_feedback(rid, int(vote))  # st.feedback thumbs: 1 = up, 0 = down
                st.session_state["fb_sent"] = rid
                st.toast("Terima kasih, feedback tercatat.")

    with col_src:
        st.markdown('<div class="section-label">Sumber dari pedoman</div>', unsafe_allow_html=True)
        top = result["top"]
        if not top:
            st.caption("Tidak ada bagian pedoman yang lolos gate.")
        for i, item in enumerate(top[:4], start=1):
            p = item["payload"]
            label = f"{'Dipakai untuk jawaban · ' if i == 1 else ''}{rujukan_str(p)}"
            with st.expander(label, expanded=(i == 1 and not not_found)):
                st.caption(f"Skor hybrid {item.get('score_hybrid', 0):.3f} · rerank {item.get('score_rerank', 0):.3f}")
                with st.container(height=260, border=False):
                    st.text(p.get("text", ""))

    if show_debug:
        with st.expander("Detail retrieval (JSON)"):
            st.json(result["debug"])

st.markdown('<div class="app-footer"></div>', unsafe_allow_html=True)
c_foot, c_set = st.columns([5, 1], vertical_alignment="center")
with c_foot:
    st.markdown(
        f"""<span class="foot-text">Dibuat oleh Naufal Faiz Nugraha · <a href="{REPO_URL}">Kode, evaluasi, dan cara kerja</a>
        · Jawaban bisa salah, cek kembali ke pedoman resmi.</span>""",
        unsafe_allow_html=True,
    )
with c_set:
    with st.popover("Pengaturan", use_container_width=True):
        st.text_input(f"Model ({PROVIDER})", value=default_model(), key="llm_model")
        st.toggle("Tampilkan detail retrieval", key="show_debug")
        if TRACING_ON:
            key = os.getenv("LANGSMITH_API_KEY", "")
            st.caption(
                f"LangSmith tracing: aktif · key {key[:8]}… ({len(key)} karakter) · "
                f"{langsmith_status(key, os.getenv('LANGSMITH_ENDPOINT', ''), os.getenv('LANGSMITH_WORKSPACE_ID', ''))}"
            )
        else:
            st.caption("LangSmith tracing: nonaktif")
