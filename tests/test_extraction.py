"""Tests for Step 1: LlamaIndex + PyMuPDF PDF extraction."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from maintidoc.extraction import extract_pdf

PDF_PATH = REPO_ROOT / "attention is all you need.pdf"


def test_extract_pdf_types_and_metadata(tmp_path: Path) -> None:
    assert PDF_PATH.exists(), f"Missing root PDF: {PDF_PATH}"
    items = extract_pdf(PDF_PATH, output_dir=tmp_path)

    texts = [i for i in items if i.content_type == "text"]
    tables = [i for i in items if i.content_type == "table"]
    figures = [i for i in items if i.content_type == "figure"]

    assert len(texts) >= 10
    assert len(tables) >= 3
    assert len(figures) >= 2

    # Verify 1-based page numbers and filename
    for item in items:
        assert item.filename == "attention is all you need.pdf"
        assert 1 <= item.page_number <= 11
        assert item.item_id

    # Verify figures were saved as PNGs
    for fig in figures:
        assert fig.image_path is not None
        assert Path(fig.image_path).exists()
        assert fig.label is not None and fig.label.startswith("Figure")

    # Verify Table 1 has clean Markdown rows
    table1 = next(t for t in tables if t.label == "Table 1")
    assert table1.page_number == 6
    assert "Self-Attention" in table1.content
    assert "O(n2" in table1.content or "O(n" in table1.content


def test_stable_ids_across_runs(tmp_path: Path) -> None:
    items_1 = extract_pdf(PDF_PATH, output_dir=tmp_path / "run1")
    items_2 = extract_pdf(PDF_PATH, output_dir=tmp_path / "run2")
    assert [i.item_id for i in items_1] == [i.item_id for i in items_2]
