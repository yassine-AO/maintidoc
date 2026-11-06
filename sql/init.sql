CREATE EXTENSION IF NOT EXISTS vector;

-- Space 1: BGE-M3 dense embeddings (1024 dimensions) for text passages, tables, and figure descriptions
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

CREATE INDEX IF NOT EXISTS idx_bge_m3_doc_hash ON bge_m3_items (doc_hash);
CREATE INDEX IF NOT EXISTS idx_bge_m3_content_type ON bge_m3_items (content_type);
CREATE INDEX IF NOT EXISTS idx_bge_m3_embedding_cosine
    ON bge_m3_items USING hnsw (embedding vector_cosine_ops);

-- Space 2: OpenCLIP embeddings (512 dimensions) for actual figure images & text-to-image search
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

CREATE INDEX IF NOT EXISTS idx_clip_doc_hash ON clip_figures (doc_hash);
CREATE INDEX IF NOT EXISTS idx_clip_embedding_cosine
    ON clip_figures USING hnsw (embedding vector_cosine_ops);
