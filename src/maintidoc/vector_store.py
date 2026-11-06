"""Step 2b: Dual-space pgvector storage (BGE-M3 1024-d + OpenCLIP 512-d) with idempotent upsert."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import psycopg
from pgvector.psycopg import register_vector

from maintidoc.extraction import ExtractedItem


@dataclass
class SearchHit:
    """A single retrieved evidence item from BGE-M3 or CLIP vector search."""

    item_id: str
    filename: str
    page_number: int
    content_type: str
    label: str | None
    caption: str | None
    image_path: str | None
    content: str
    score: float
    space: str  # "bge_m3" | "clip"


class VectorStore(Protocol):
    """Protocol for dual-space vector storage."""

    def init_schema(self) -> None: ...

    def upsert_bge_items(self, items: list[ExtractedItem], embeddings: list[list[float]]) -> int: ...

    def upsert_clip_figures(
        self,
        items: list[ExtractedItem],
        descriptions: list[str],
        embeddings: list[list[float]],
    ) -> int: ...

    def search_bge_m3(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        content_types: list[str] | None = None,
    ) -> list[SearchHit]: ...

    def search_clip(self, query_embedding: list[float], top_k: int = 5) -> list[SearchHit]: ...

    def get_stats(self, doc_hash: str | None = None) -> dict[str, Any]: ...


class PgVectorStore:
    """PostgreSQL + pgvector store with separate BGE-M3 and CLIP spaces."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self.database_url)
        register_vector(conn)
        return conn

    def init_schema(self) -> None:
        with psycopg.connect(self.database_url) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bge_m3_items (
                    item_id TEXT PRIMARY KEY,
                    doc_hash TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    content_type TEXT NOT NULL CHECK (content_type IN ('text', 'table', 'figure')),
                    label TEXT,
                    caption TEXT,
                    image_path TEXT,
                    content TEXT NOT NULL,
                    embedding vector(1024) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_bge_m3_doc_hash ON bge_m3_items (doc_hash);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_bge_m3_content_type ON bge_m3_items (content_type);")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_bge_m3_embedding_cosine "
                "ON bge_m3_items USING hnsw (embedding vector_cosine_ops);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS clip_figures (
                    item_id TEXT PRIMARY KEY,
                    doc_hash TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    label TEXT,
                    caption TEXT,
                    image_path TEXT NOT NULL,
                    description TEXT NOT NULL,
                    embedding vector(512) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_clip_doc_hash ON clip_figures (doc_hash);")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_clip_embedding_cosine "
                "ON clip_figures USING hnsw (embedding vector_cosine_ops);"
            )
            conn.commit()

    def upsert_bge_items(self, items: list[ExtractedItem], embeddings: list[list[float]]) -> int:
        if len(items) != len(embeddings):
            raise ValueError("Items and embeddings length mismatch.")
        if not items:
            return 0
        sql = """
            INSERT INTO bge_m3_items (
                item_id, doc_hash, filename, page_number, content_type,
                label, caption, image_path, content, embedding
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (item_id) DO UPDATE SET
                doc_hash = EXCLUDED.doc_hash,
                filename = EXCLUDED.filename,
                page_number = EXCLUDED.page_number,
                content_type = EXCLUDED.content_type,
                label = EXCLUDED.label,
                caption = EXCLUDED.caption,
                image_path = EXCLUDED.image_path,
                content = EXCLUDED.content,
                embedding = EXCLUDED.embedding;
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                for item, emb in zip(items, embeddings):
                    cur.execute(
                        sql,
                        (
                            item.item_id,
                            item.doc_hash,
                            item.filename,
                            item.page_number,
                            item.content_type,
                            item.label,
                            item.caption,
                            item.image_path,
                            item.content,
                            emb,
                        ),
                    )
            conn.commit()
        return len(items)

    def upsert_clip_figures(
        self,
        items: list[ExtractedItem],
        descriptions: list[str],
        embeddings: list[list[float]],
    ) -> int:
        if not (len(items) == len(descriptions) == len(embeddings)):
            raise ValueError("Figure items, descriptions, and embeddings length mismatch.")
        if not items:
            return 0
        sql = """
            INSERT INTO clip_figures (
                item_id, doc_hash, filename, page_number, label,
                caption, image_path, description, embedding
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (item_id) DO UPDATE SET
                doc_hash = EXCLUDED.doc_hash,
                filename = EXCLUDED.filename,
                page_number = EXCLUDED.page_number,
                label = EXCLUDED.label,
                caption = EXCLUDED.caption,
                image_path = EXCLUDED.image_path,
                description = EXCLUDED.description,
                embedding = EXCLUDED.embedding;
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                for item, desc, emb in zip(items, descriptions, embeddings):
                    cur.execute(
                        sql,
                        (
                            item.item_id,
                            item.doc_hash,
                            item.filename,
                            item.page_number,
                            item.label,
                            item.caption,
                            item.image_path or "",
                            desc,
                            emb,
                        ),
                    )
            conn.commit()
        return len(items)

    def search_bge_m3(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        content_types: list[str] | None = None,
    ) -> list[SearchHit]:
        where_clause = ""
        params: list[Any] = [query_embedding]
        if content_types:
            where_clause = "WHERE content_type = ANY(%s)"
            params.append(content_types)
        params.extend([query_embedding, top_k])

        sql = f"""
            SELECT item_id, filename, page_number, content_type, label, caption,
                   image_path, content, 1 - (embedding <=> %s::vector) AS score
            FROM bge_m3_items
            {where_clause}
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            SearchHit(
                item_id=r[0],
                filename=r[1],
                page_number=r[2],
                content_type=r[3],
                label=r[4],
                caption=r[5],
                image_path=r[6],
                content=r[7],
                score=float(r[8]),
                space="bge_m3",
            )
            for r in rows
        ]

    def search_clip(self, query_embedding: list[float], top_k: int = 5) -> list[SearchHit]:
        sql = """
            SELECT item_id, filename, page_number, label, caption,
                   image_path, description, 1 - (embedding <=> %s::vector) AS score
            FROM clip_figures
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """
        with self._connect() as conn:
            rows = conn.execute(sql, (query_embedding, query_embedding, top_k)).fetchall()
        return [
            SearchHit(
                item_id=r[0],
                filename=r[1],
                page_number=r[2],
                content_type="figure",
                label=r[3],
                caption=r[4],
                image_path=r[5],
                content=r[6],
                score=float(r[7]),
                space="clip",
            )
            for r in rows
        ]

    def get_stats(self, doc_hash: str | None = None) -> dict[str, Any]:
        with self._connect() as conn:
            if doc_hash:
                bge_rows = conn.execute(
                    "SELECT content_type, COUNT(*) FROM bge_m3_items WHERE doc_hash = %s GROUP BY content_type;",
                    (doc_hash,),
                ).fetchall()
                clip_count = conn.execute(
                    "SELECT COUNT(*) FROM clip_figures WHERE doc_hash = %s;", (doc_hash,)
                ).fetchone()[0]
            else:
                bge_rows = conn.execute(
                    "SELECT content_type, COUNT(*) FROM bge_m3_items GROUP BY content_type;"
                ).fetchall()
                clip_count = conn.execute("SELECT COUNT(*) FROM clip_figures;").fetchone()[0]

        by_type = {r[0]: int(r[1]) for r in bge_rows}
        return {
            "bge_m3_total": sum(by_type.values()),
            "bge_m3_by_type": by_type,
            "clip_figures_total": int(clip_count),
        }


class InMemoryVectorStore:
    """In-memory dual-space vector store with identical semantics for fixture tests."""

    def __init__(self) -> None:
        self.bge_items: dict[str, tuple[ExtractedItem, list[float]]] = {}
        self.clip_items: dict[str, tuple[ExtractedItem, str, list[float]]] = {}

    def init_schema(self) -> None:
        return None

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(y * y for y in b)) or 1.0
        return dot / (na * nb)

    def upsert_bge_items(self, items: list[ExtractedItem], embeddings: list[list[float]]) -> int:
        for item, emb in zip(items, embeddings):
            self.bge_items[item.item_id] = (item, emb)
        return len(items)

    def upsert_clip_figures(
        self,
        items: list[ExtractedItem],
        descriptions: list[str],
        embeddings: list[list[float]],
    ) -> int:
        for item, desc, emb in zip(items, descriptions, embeddings):
            self.clip_items[item.item_id] = (item, desc, emb)
        return len(items)

    def search_bge_m3(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        content_types: list[str] | None = None,
    ) -> list[SearchHit]:
        scored: list[SearchHit] = []
        for item, emb in self.bge_items.values():
            if content_types and item.content_type not in content_types:
                continue
            scored.append(
                SearchHit(
                    item_id=item.item_id,
                    filename=item.filename,
                    page_number=item.page_number,
                    content_type=item.content_type,
                    label=item.label,
                    caption=item.caption,
                    image_path=item.image_path,
                    content=item.content,
                    score=self._cosine(query_embedding, emb),
                    space="bge_m3",
                )
            )
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    def search_clip(self, query_embedding: list[float], top_k: int = 5) -> list[SearchHit]:
        scored: list[SearchHit] = []
        for item, desc, emb in self.clip_items.values():
            scored.append(
                SearchHit(
                    item_id=item.item_id,
                    filename=item.filename,
                    page_number=item.page_number,
                    content_type="figure",
                    label=item.label,
                    caption=item.caption,
                    image_path=item.image_path,
                    content=desc,
                    score=self._cosine(query_embedding, emb),
                    space="clip",
                )
            )
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    def get_stats(self, doc_hash: str | None = None) -> dict[str, Any]:
        by_type: dict[str, int] = {}
        for item, _ in self.bge_items.values():
            if doc_hash and item.doc_hash != doc_hash:
                continue
            by_type[item.content_type] = by_type.get(item.content_type, 0) + 1
        clip_total = sum(
            1 for item, _, _ in self.clip_items.values() if not doc_hash or item.doc_hash == doc_hash
        )
        return {
            "bge_m3_total": sum(by_type.values()),
            "bge_m3_by_type": by_type,
            "clip_figures_total": clip_total,
        }
