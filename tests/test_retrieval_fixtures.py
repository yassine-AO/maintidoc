"""Tests for Step 2: Dual-space indexing, duplicate idempotency, and retrieval."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from maintidoc.config import Settings
from maintidoc.embeddings import FixtureEmbeddingClient
from maintidoc.pipeline import index_pdf, retrieve_bge, retrieve_figures_clip
from maintidoc.vector_store import InMemoryVectorStore

PDF_PATH = REPO_ROOT / "attention is all you need.pdf"


def test_duplicate_upload_produces_no_duplicates(tmp_path: Path) -> None:
    settings = Settings(extracted_dir=tmp_path / "extracted")
    embedder = FixtureEmbeddingClient()
    store = InMemoryVectorStore()

    res1 = index_pdf(PDF_PATH, settings, embedder, store)
    res2 = index_pdf(PDF_PATH, settings, embedder, store)

    assert res1.store_stats == res2.store_stats
    assert res1.store_stats["bge_m3_total"] == res1.total_extracted
    assert res1.store_stats["clip_figures_total"] == res1.counts_by_type["figure"]


def test_three_retrieval_queries_fixture(tmp_path: Path) -> None:
    settings = Settings(extracted_dir=tmp_path / "extracted")
    embedder = FixtureEmbeddingClient()
    store = InMemoryVectorStore()
    index_pdf(PDF_PATH, settings, embedder, store)

    # 1. Prose query (expected: page 1 or 2/3 mentioning Transformer / sequence transduction / Adam)
    prose_hits = retrieve_bge(
        "dominant sequence transduction models encoder decoder",
        embedder,
        store,
        top_k=3,
        content_types=["text"],
    )
    assert prose_hits
    assert prose_hits[0].page_number == 1

    # 2. Table query (expected: Table 2 on page 8 or Table 1 on page 6)
    table_hits = retrieve_bge(
        "Table 2 BLEU EN-DE EN-FR Transformer big",
        embedder,
        store,
        top_k=3,
        content_types=["table"],
    )
    assert table_hits
    assert table_hits[0].label == "Table 2"
    assert table_hits[0].page_number == 8

    # 3. Figure query via CLIP + BGE-M3
    clip_hits = retrieve_figures_clip("figure 1 model architecture", embedder, store, top_k=2)
    bge_fig_hits = retrieve_bge(
        "Figure 1 The Transformer model architecture",
        embedder,
        store,
        top_k=2,
        content_types=["figure"],
    )
    assert clip_hits and bge_fig_hits
    assert bge_fig_hits[0].label == "Figure 1"
    assert bge_fig_hits[0].page_number == 3
