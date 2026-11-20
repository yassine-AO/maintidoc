"""Step 4: MaintiDoc Phase 1 Streamlit Application."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from maintidoc.agent import run_agent_query
from maintidoc.config import REPO_ROOT, get_settings
from maintidoc.embeddings import FixtureEmbeddingClient, LocalEmbeddingClient, get_embedding_client
from maintidoc.pipeline import index_pdf
from maintidoc.vector_store import InMemoryVectorStore, PgVectorStore

st.set_page_config(page_title="MaintiDoc — Phase 1", page_icon="📄", layout="wide")
st.title("📄 MaintiDoc — Assistant Documentaire Multimodal (Phase 1)")
st.caption("Indexation PDF (texte, tableaux, figures) · BGE-M3 + OpenCLIP · Qwen sur Groq")

settings = get_settings()

# Sidebar: environment & backend status
with st.sidebar:
    st.header("Configuration")
    st.write(f"**Modèle Groq :** `{settings.groq_model}`")
    st.write(f"**Clé Groq :** {'✅ Configurée' if settings.has_groq else '❌ Manquante'}")
    if settings.has_embedding_service:
        st.write(f"**Service Embeddings :** ✅ {settings.embedding_service_url}")
    else:
        st.write("**Embeddings :** ✅ BAAI/bge-m3 + OpenCLIP (Python local)")

    use_fixture_embedder = st.checkbox(
        "Mode test hors-ligne (embeddings fixture)",
        value=False,
        help="Utilise des embeddings déterministes factices uniquement pour les tests sans modèles.",
    )
    use_in_memory_db = st.checkbox(
        "Stockage en mémoire (sans PostgreSQL)",
        value=False,
        help="Utile si Docker/pgvector n'est pas démarré.",
    )

if "memory_store" not in st.session_state:
    st.session_state.memory_store = InMemoryVectorStore()
if "last_ingestion" not in st.session_state:
    st.session_state.last_ingestion = None
if "last_response" not in st.session_state:
    st.session_state.last_response = None


def _get_store():
    if use_in_memory_db:
        return st.session_state.memory_store, "InMemoryVectorStore (test)"
    try:
        store = PgVectorStore(settings.database_url)
        store.init_schema()
        return store, "PostgreSQL + pgvector"
    except Exception as exc:
        st.warning(f"PostgreSQL/pgvector indisponible ({exc}). Bascule en mémoire pour cette session.")
        return st.session_state.memory_store, "InMemoryVectorStore (fallback)"


@st.cache_resource
def _get_local_embedder() -> LocalEmbeddingClient:
    return LocalEmbeddingClient()


def _get_embedder():
    if use_fixture_embedder:
        return FixtureEmbeddingClient(), "FixtureEmbeddingClient (test)"
    if settings.has_embedding_service:
        return get_embedding_client(settings), "RemoteEmbeddingClient"
    return _get_local_embedder(), "LocalEmbeddingClient (BAAI/bge-m3 + OpenCLIP)"


# 1. PDF Upload & Indexing
st.subheader("1. Chargement et indexation du PDF")
col_up, col_demo = st.columns([2, 1])

with col_up:
    uploaded = st.file_uploader("Téléverser un document PDF", type=["pdf"])
with col_demo:
    st.write("Document de référence :")
    index_default_btn = st.button("Indexer `attention is all you need.pdf`", use_container_width=True)

target_pdf: Path | None = None
if uploaded is not None:
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    target_pdf = settings.uploads_dir / uploaded.name
    target_pdf.write_bytes(uploaded.getbuffer())
    if st.button(f"Indexer « {uploaded.name} »", type="primary"):
        with st.spinner("Extraction LlamaIndex/PyMuPDF et indexation vectorielle..."):
            store, store_label = _get_store()
            embedder, emb_label = _get_embedder()
            res = index_pdf(target_pdf, settings, embedder, store)
            st.session_state.last_ingestion = (res, store_label, emb_label)
elif index_default_btn:
    default_pdf = REPO_ROOT / "attention is all you need.pdf"
    if not default_pdf.exists():
        st.error(f"Fichier introuvable : {default_pdf}")
    else:
        with st.spinner("Extraction LlamaIndex/PyMuPDF et indexation vectorielle..."):
            store, store_label = _get_store()
            embedder, emb_label = _get_embedder()
            res = index_pdf(default_pdf, settings, embedder, store)
            st.session_state.last_ingestion = (res, store_label, emb_label)

if st.session_state.last_ingestion is not None:
    res, store_label, emb_label = st.session_state.last_ingestion
    st.success(
        f"**{res.filename}** indexé ({res.total_extracted} éléments : "
        f"{res.counts_by_type.get('text', 0)} textes, "
        f"{res.counts_by_type.get('table', 0)} tableaux, "
        f"{res.counts_by_type.get('figure', 0)} figures) — "
        f"Base : {store_label} | Embeddings : {emb_label}"
    )
    st.caption(
        f"Hash SHA-256 : `{res.doc_hash[:16]}...` · "
        f"Totaux en base pour ce document : BGE-M3 = {res.store_stats['bge_m3_total']}, "
        f"CLIP figures = {res.store_stats['clip_figures_total']}"
    )

st.divider()

# 2. Question & Answer
st.subheader("2. Poser une question (en français)")
question = st.text_input(
    "Question",
    placeholder="Ex. : Quel est le score BLEU EN-DE du modèle Transformer (big) dans la Table 2 ?",
)

if st.button("Rechercher et répondre", type="primary", disabled=not question.strip()):
    if not settings.has_groq:
        st.error("GROQ_API_KEY manquante dans `.env`.")
    else:
        with st.spinner("Interrogation de l'agent LangChain + Qwen sur Groq..."):
            store, _ = _get_store()
            embedder, _ = _get_embedder()
            resp = run_agent_query(question.strip(), settings, embedder, store)
            st.session_state.last_response = resp

if st.session_state.last_response is not None:
    resp = st.session_state.last_response
    st.markdown("### Réponse")
    st.markdown(resp.answer)

    st.markdown("### Sources citées / récupérées")
    if not resp.retrieved_hits:
        st.info("Aucune source récupérée.")
    else:
        for hit in resp.retrieved_hits:
            title = f"[{hit.item_id}] {hit.filename} — Page {hit.page_number}"
            if hit.label:
                title += f" — {hit.label}"
            title += f" ({hit.content_type}, score={hit.score:.3f}, espace={hit.space})"
            with st.expander(title, expanded=(hit.content_type in ("figure", "table"))):
                if hit.image_path and Path(hit.image_path).exists():
                    st.image(hit.image_path, caption=hit.caption or hit.label, use_container_width=False, width=520)
                st.markdown(hit.content)

    with st.expander("🔍 Debug — Outils LangChain et résultats bruts", expanded=False):
        if not resp.tool_traces:
            st.write("Aucun outil appelé.")
        for idx, trace in enumerate(resp.tool_traces, 1):
            st.markdown(f"**Appel #{idx} : `{trace.tool_name}`** — arguments : `{trace.args}`")
            for h in trace.hits:
                st.write(
                    f"- `{h.item_id}` | p.{h.page_number} | type={h.content_type} | "
                    f"label={h.label} | space={h.space} | score={h.score:.4f}"
                )
