"""End-to-end PDF ingestion and dual-space retrieval pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from maintidoc.config import Settings
from maintidoc.embeddings import EmbeddingClient, describe_figure
from maintidoc.extraction import ExtractedItem, extract_pdf
from maintidoc.vector_store import SearchHit, VectorStore


@dataclass
class IngestionResult:
    """Summary of a PDF ingestion run."""

    filename: str
    doc_hash: str
    total_extracted: int
    counts_by_type: dict[str, int]
    bge_upserted: int
    clip_upserted: int
    store_stats: dict[str, Any]


def index_pdf(
    pdf_path: str | Path,
    settings: Settings,
    embedder: EmbeddingClient,
    store: VectorStore,
) -> IngestionResult:
    """
    Extract a PDF, compute BGE-M3 and CLIP embeddings, and upsert into the vector store.
    Idempotent: indexing the same PDF twice produces zero duplicate records.
    """
    store.init_schema()
    items = extract_pdf(pdf_path, output_dir=settings.extracted_dir)
    if not items:
        raise ValueError(f"No content extracted from {pdf_path}")

    doc_hash = items[0].doc_hash
    filename = items[0].filename

    figure_items = [i for i in items if i.content_type == "figure"]
    figure_descriptions: dict[str, str] = {}
    for fig in figure_items:
        desc = describe_figure(fig.image_path, fig.caption, settings, item_id=fig.item_id)
        figure_descriptions[fig.item_id] = desc
        fig.content = desc

    # Space 1: BGE-M3 dense embeddings for all items (text, tables, figure descriptions)
    bge_texts = [item.content for item in items]
    bge_vectors = embedder.embed_bge_m3(bge_texts)
    bge_upserted = store.upsert_bge_items(items, bge_vectors)

    # Space 2: OpenCLIP embeddings for actual figure images
    clip_upserted = 0
    valid_figs = [f for f in figure_items if f.image_path and Path(f.image_path).exists()]
    if valid_figs:
        clip_vectors = embedder.embed_clip_images([f.image_path for f in valid_figs])
        clip_descs = [figure_descriptions[f.item_id] for f in valid_figs]
        clip_upserted = store.upsert_clip_figures(valid_figs, clip_descs, clip_vectors)

    counts: dict[str, int] = {}
    for item in items:
        counts[item.content_type] = counts.get(item.content_type, 0) + 1

    return IngestionResult(
        filename=filename,
        doc_hash=doc_hash,
        total_extracted=len(items),
        counts_by_type=counts,
        bge_upserted=bge_upserted,
        clip_upserted=clip_upserted,
        store_stats=store.get_stats(doc_hash=doc_hash),
    )


def retrieve_bge(
    query: str,
    embedder: EmbeddingClient,
    store: VectorStore,
    top_k: int = 5,
    content_types: list[str] | None = None,
) -> list[SearchHit]:
    """Query BGE-M3 dense vector space."""
    q_vec = embedder.embed_bge_m3([query])[0]
    return store.search_bge_m3(q_vec, top_k=top_k, content_types=content_types)


def retrieve_figures_clip(
    query: str,
    embedder: EmbeddingClient,
    store: VectorStore,
    top_k: int = 3,
) -> list[SearchHit]:
    """Query OpenCLIP text-to-image vector space."""
    q_vec = embedder.embed_clip_text([query])[0]
    return store.search_clip(q_vec, top_k=top_k)
