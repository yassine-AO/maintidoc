"""Tests for Step 3 & 4: LangChain tools + Qwen on Groq (fixture + live Groq when key present)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from maintidoc.agent import run_agent_query
from maintidoc.config import Settings, get_settings
from maintidoc.embeddings import FixtureEmbeddingClient
from maintidoc.pipeline import index_pdf
from maintidoc.vector_store import InMemoryVectorStore

PDF_PATH = REPO_ROOT / "attention is all you need.pdf"


@pytest.mark.skipif(
    not get_settings().has_groq or os.getenv("RUN_LIVE_GROQ_TESTS") != "1",
    reason="Set RUN_LIVE_GROQ_TESTS=1 with a valid GROQ_API_KEY to run live Groq tests.",
)
def test_live_groq_four_questions(tmp_path: Path) -> None:
    settings = get_settings()
    settings = Settings(
        groq_api_key=settings.groq_api_key,
        groq_model=settings.groq_model,
        extracted_dir=tmp_path / "extracted",
    )
    embedder = FixtureEmbeddingClient()
    store = InMemoryVectorStore()
    index_pdf(PDF_PATH, settings, embedder, store)

    # 1. Prose question
    r_prose = run_agent_query(
        "Quels sont les avantages des modèles Transformer par rapport aux modèles récurrents selon l'article ?",
        settings,
        embedder,
        store,
    )
    assert r_prose.tool_traces
    assert r_prose.answer

    # 2. Table question
    r_table = run_agent_query(
        "Quel est le score BLEU EN-DE du modèle Transformer (big) dans la Table 2 ?",
        settings,
        embedder,
        store,
    )
    assert "28.4" in r_table.answer
    assert any(h.label == "Table 2" for h in r_table.retrieved_hits)

    # 3. Figure question
    r_fig = run_agent_query(
        "Que représente la Figure 1 dans le document ?",
        settings,
        embedder,
        store,
    )
    assert any(t.tool_name == "figure_search" for t in r_fig.tool_traces)
    assert any(h.label == "Figure 1" for h in r_fig.retrieved_hits)

    # 4. Unsupported question
    r_unsup = run_agent_query(
        "Quelle est la pression hydraulique recommandée pour la pompe P-402 ?",
        settings,
        embedder,
        store,
    )
    assert r_unsup.answer
