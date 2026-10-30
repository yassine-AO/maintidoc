"""Step 1: LlamaIndex + PyMuPDF PDF extraction for text passages, tables, and figures."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pymupdf
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document, TextNode

FIGURE_CAPTION_RE = re.compile(r"^(Figure\s+\d+)\s*[:.]\s*(.+)", re.IGNORECASE)
TABLE_CAPTION_RE = re.compile(r"^(Table\s+\d+)\s*[:.]\s*(.+)", re.IGNORECASE)


@dataclass
class ExtractedItem:
    """A single extracted unit (text passage, table, or figure) with stable metadata."""

    item_id: str
    doc_hash: str
    filename: str
    page_number: int  # 1-based
    content_type: str  # "text" | "table" | "figure"
    content: str
    label: str | None = None
    caption: str | None = None
    image_path: str | None = None

    def to_metadata(self) -> dict[str, Any]:
        return asdict(self)


def compute_file_hash(pdf_path: Path) -> str:
    """Compute a stable SHA-256 hex digest for a PDF file."""
    hasher = hashlib.sha256()
    with pdf_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def make_stable_id(
    doc_hash: str,
    page_number: int,
    content_type: str,
    index: int,
    label: str | None = None,
) -> str:
    """Generate a deterministic item ID that is identical across re-indexing runs."""
    raw = f"{doc_hash[:12]}:{page_number}:{content_type}:{label or ''}:{index}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    prefix = {"text": "txt", "table": "tbl", "figure": "fig"}.get(content_type, "itm")
    return f"{prefix}_{doc_hash[:8]}_p{page_number}_{digest}"


def _rect_overlaps(a: pymupdf.Rect, b: pymupdf.Rect, margin: float = 2.0) -> bool:
    expanded = pymupdf.Rect(b.x0 - margin, b.y0 - margin, b.x1 + margin, b.y1 + margin)
    return a.intersects(expanded)


def _extract_captions(page: pymupdf.Page) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract Figure and Table captions with their bounding boxes from a page."""
    figure_captions: list[dict[str, Any]] = []
    table_captions: list[dict[str, Any]] = []
    blocks = page.get_text("blocks")
    for block in blocks:
        if block[6] != 0:  # text blocks only
            continue
        x0, y0, x1, y1, raw_text, *_ = block
        clean = " ".join(line.strip() for line in raw_text.splitlines() if line.strip())
        if not clean:
            continue
        fig_m = FIGURE_CAPTION_RE.match(clean)
        if fig_m:
            figure_captions.append(
                {
                    "label": fig_m.group(1).strip(),
                    "caption": clean,
                    "rect": pymupdf.Rect(x0, y0, x1, y1),
                }
            )
            continue
        tbl_m = TABLE_CAPTION_RE.match(clean)
        if tbl_m:
            table_captions.append(
                {
                    "label": tbl_m.group(1).strip(),
                    "caption": clean,
                    "rect": pymupdf.Rect(x0, y0, x1, y1),
                }
            )
    return figure_captions, table_captions


def _format_table_markdown(rows: list[list[str | None]], label: str | None, caption: str | None) -> str:
    """Format extracted table rows into clean, readable Markdown text."""
    expanded_rows: list[list[str]] = []
    for row in rows:
        split_cells = [[line.strip() for line in (cell or "").splitlines() if line.strip()] for cell in row]
        line_counts = {len(c) for c in split_cells if c}
        # When PyMuPDF groups borderless rows into one cell with matching line counts, split them.
        if len(line_counts) == 1 and next(iter(line_counts)) > 1:
            n_sub = next(iter(line_counts))
            for sub_idx in range(n_sub):
                expanded_rows.append(
                    [c[sub_idx] if len(c) == n_sub else " ".join(c) for c in split_cells]
                )
        else:
            cleaned_cells = [" ".join((cell or "").split()) for cell in row]
            if any(cleaned_cells):
                expanded_rows.append(cleaned_cells)

    if not expanded_rows:
        return ""

    num_cols = max(len(r) for r in expanded_rows)
    padded = [r + [""] * (num_cols - len(r)) for r in expanded_rows]

    header = padded[0]
    lines = []
    if label or caption:
        lines.append(caption or label or "")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * num_cols) + " |")
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines).strip()


def _extract_tables_from_page(
    page: pymupdf.Page,
    page_number: int,
    doc_hash: str,
    filename: str,
    table_captions: list[dict[str, Any]],
) -> tuple[list[ExtractedItem], list[pymupdf.Rect]]:
    """Extract tables with headers and rows from a PDF page."""
    items: list[ExtractedItem] = []
    table_rects: list[pymupdf.Rect] = []
    found = page.find_tables()

    for idx, table in enumerate(found.tables):
        rect = pymupdf.Rect(table.bbox)
        rows = table.extract()
        if not rows or len(rows) < 2:
            continue

        # Match nearest table caption on the page
        matched_label = None
        matched_caption = None
        if table_captions:
            best = min(
                table_captions,
                key=lambda c: min(
                    abs(c["rect"].y1 - rect.y0),
                    abs(rect.y1 - c["rect"].y0),
                ),
            )
            matched_label = best["label"]
            matched_caption = best["caption"]

        formatted = _format_table_markdown(rows, matched_label, matched_caption)
        if not formatted:
            continue

        table_rects.append(rect)
        items.append(
            ExtractedItem(
                item_id=make_stable_id(doc_hash, page_number, "table", idx, matched_label),
                doc_hash=doc_hash,
                filename=filename,
                page_number=page_number,
                content_type="table",
                content=formatted,
                label=matched_label or f"Table p.{page_number}.{idx + 1}",
                caption=matched_caption,
            )
        )
    return items, table_rects


def _find_figure_crop_rect(
    page: pymupdf.Page,
    caption_rect: pymupdf.Rect,
    previous_caption_y1: float,
) -> pymupdf.Rect:
    """Determine the crop bounding box for a figure (handles both raster images and vector diagrams)."""
    page_rect = page.rect
    # Search above the caption, bounded by previous caption or top margin
    top_limit = max(page_rect.y0 + 20, previous_caption_y1 + 5)
    bottom_limit = caption_rect.y0 - 2

    candidate_rects: list[pymupdf.Rect] = []

    for img_info in page.get_image_info(xrefs=True):
        r = pymupdf.Rect(img_info["bbox"])
        if r.y1 <= caption_rect.y1 + 10 and r.y0 >= top_limit - 10 and r.width > 10 and r.height > 10:
            candidate_rects.append(r)

    for drawing in page.get_drawings():
        r = pymupdf.Rect(drawing["rect"])
        if r.y1 <= caption_rect.y0 + 5 and r.y0 >= top_limit - 10 and (r.width > 5 or r.height > 5):
            candidate_rects.append(r)

    # Also include short text labels inside the diagram (between top_limit and caption_rect.y0)
    if candidate_rects:
        union = pymupdf.Rect(candidate_rects[0])
        for r in candidate_rects[1:]:
            union.include_rect(r)
        # Expand slightly to include axis/node labels and diagram titles near the vector shapes
        union.x0 = max(page_rect.x0 + 20, union.x0 - 45)
        union.y0 = max(top_limit, union.y0 - 35)
        union.x1 = min(page_rect.x1 - 20, union.x1 + 45)
        union.y1 = min(caption_rect.y0 - 2, max(union.y1 + 10, bottom_limit))
        if union.height >= 40 and union.width >= 40:
            return union

    # Fallback: crop the region directly above the caption
    fallback_top = max(top_limit, caption_rect.y0 - 260)
    return pymupdf.Rect(
        page_rect.x0 + 36,
        fallback_top,
        page_rect.x1 - 36,
        caption_rect.y1 + 4,
    )


def _extract_figures_from_page(
    page: pymupdf.Page,
    page_number: int,
    doc_hash: str,
    filename: str,
    figure_captions: list[dict[str, Any]],
    figures_dir: Path,
) -> list[ExtractedItem]:
    """Extract figures by rendering and cropping the PDF page (captures vector diagrams cleanly)."""
    items: list[ExtractedItem] = []
    figures_dir.mkdir(parents=True, exist_ok=True)

    if figure_captions:
        sorted_caps = sorted(figure_captions, key=lambda c: c["rect"].y0)
        prev_y1 = page.rect.y0 + 20
        for idx, cap in enumerate(sorted_caps):
            crop_rect = _find_figure_crop_rect(page, cap["rect"], prev_y1)
            prev_y1 = cap["rect"].y1

            pix = page.get_pixmap(clip=crop_rect, dpi=200)
            safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", cap["label"]).lower()
            out_path = figures_dir / f"p{page_number}_{safe_label}_{idx}.png"
            pix.save(str(out_path))

            items.append(
                ExtractedItem(
                    item_id=make_stable_id(doc_hash, page_number, "figure", idx, cap["label"]),
                    doc_hash=doc_hash,
                    filename=filename,
                    page_number=page_number,
                    content_type="figure",
                    content=cap["caption"],
                    label=cap["label"],
                    caption=cap["caption"],
                    image_path=str(out_path),
                )
            )
        return items

    # Fallback for pages with embedded images but no "Figure N:" caption
    for idx, img_info in enumerate(page.get_image_info(xrefs=True)):
        rect = pymupdf.Rect(img_info["bbox"])
        if rect.width < 50 or rect.height < 50:
            continue
        pix = page.get_pixmap(clip=rect, dpi=200)
        out_path = figures_dir / f"p{page_number}_img_{idx}.png"
        pix.save(str(out_path))
        label = f"Figure p.{page_number}.{idx + 1}"
        items.append(
            ExtractedItem(
                item_id=make_stable_id(doc_hash, page_number, "figure", idx, label),
                doc_hash=doc_hash,
                filename=filename,
                page_number=page_number,
                content_type="figure",
                content=f"Embedded figure on page {page_number} of {filename}",
                label=label,
                caption=None,
                image_path=str(out_path),
            )
        )
    return items


def _extract_prose_documents(
    page: pymupdf.Page,
    page_number: int,
    filename: str,
    doc_hash: str,
    table_rects: list[pymupdf.Rect],
) -> Document | None:
    """Extract prose text blocks outside table bounding boxes as a LlamaIndex Document."""
    blocks = page.get_text("blocks")
    prose_parts: list[str] = []
    for block in blocks:
        if block[6] != 0:
            continue
        x0, y0, x1, y1, raw_text, *_ = block
        rect = pymupdf.Rect(x0, y0, x1, y1)
        if any(_rect_overlaps(rect, tr) for tr in table_rects):
            continue
        text = " ".join(line.strip() for line in raw_text.splitlines() if line.strip())
        if len(text) < 20:
            continue
        prose_parts.append(text)

    if not prose_parts:
        return None

    return Document(
        text="\n\n".join(prose_parts),
        metadata={
            "doc_hash": doc_hash,
            "filename": filename,
            "page_number": page_number,
            "content_type": "text",
        },
    )


def extract_pdf(
    pdf_path: str | Path,
    output_dir: str | Path | None = None,
    chunk_size: int = 450,
    chunk_overlap: int = 60,
) -> list[ExtractedItem]:
    """
    Extract text passages, tables, and figures from a PDF using LlamaIndex + PyMuPDF.

    Returns a list of ExtractedItem objects with stable IDs and 1-based page numbers.
    """
    path = Path(pdf_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    doc_hash = compute_file_hash(path)
    filename = path.name
    base_out = Path(output_dir) if output_dir else path.parent / "data" / "extracted"
    figures_dir = base_out / doc_hash[:12] / "figures"

    items: list[ExtractedItem] = []
    prose_docs: list[Document] = []

    with pymupdf.open(str(path)) as pdf:
        for page_idx, page in enumerate(pdf):
            page_number = page_idx + 1  # 1-based
            fig_captions, tbl_captions = _extract_captions(page)

            table_items, table_rects = _extract_tables_from_page(
                page, page_number, doc_hash, filename, tbl_captions
            )
            items.extend(table_items)

            figure_items = _extract_figures_from_page(
                page, page_number, doc_hash, filename, fig_captions, figures_dir
            )
            items.extend(figure_items)

            prose_doc = _extract_prose_documents(
                page, page_number, filename, doc_hash, table_rects
            )
            if prose_doc is not None:
                prose_docs.append(prose_doc)

    # Use LlamaIndex IngestionPipeline + SentenceSplitter for prose chunking
    if prose_docs:
        pipeline = IngestionPipeline(
            transformations=[
                SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            ]
        )
        nodes = pipeline.run(documents=prose_docs)
        page_counters: dict[int, int] = {}
        for node in nodes:
            if not isinstance(node, TextNode):
                continue
            page_num = int(node.metadata["page_number"])
            idx = page_counters.get(page_num, 0)
            page_counters[page_num] = idx + 1
            text = node.get_content().strip()
            if not text:
                continue
            items.append(
                ExtractedItem(
                    item_id=make_stable_id(doc_hash, page_num, "text", idx),
                    doc_hash=doc_hash,
                    filename=filename,
                    page_number=page_num,
                    content_type="text",
                    content=text,
                )
            )

    return items
