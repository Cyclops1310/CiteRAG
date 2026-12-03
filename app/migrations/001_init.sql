CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    doc_id       TEXT PRIMARY KEY,           -- stable slug from the file name
    title        TEXT NOT NULL,
    source_path  TEXT NOT NULL,
    sha256       TEXT NOT NULL,              -- re-ingest skips unchanged files
    num_pages    INT  NOT NULL,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
    id           BIGSERIAL PRIMARY KEY,
    doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    doc_title    TEXT NOT NULL,
    page         INT  NOT NULL,              -- 1-based PDF page
    chunk_index  INT  NOT NULL,              -- 0-based, unique within a document
    text         TEXT NOT NULL,
    embedding    vector(384) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    UNIQUE (doc_id, chunk_index)
);

-- Approximate nearest neighbour on cosine distance (<=>)
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
-- Full-text search
CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv);

CREATE TABLE semantic_cache (
    id           BIGSERIAL PRIMARY KEY,
    question     TEXT NOT NULL,
    embedding    vector(384) NOT NULL,
    answer       TEXT NOT NULL,
    sources      JSONB NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at   TIMESTAMPTZ NOT NULL
);
CREATE INDEX semantic_cache_embedding_hnsw ON semantic_cache USING hnsw (embedding vector_cosine_ops);
CREATE INDEX semantic_cache_expires ON semantic_cache (expires_at);

-- One row per answered request. No user identifiers, by design.
CREATE TABLE request_log (
    id                BIGSERIAL PRIMARY KEY,
    ts                TIMESTAMPTZ NOT NULL DEFAULT now(),
    question          TEXT NOT NULL,
    cache             TEXT NOT NULL,          -- exact | semantic | miss
    outcome           TEXT NOT NULL,          -- answered | idk | error
    latency_ms        INT  NOT NULL,
    prompt_tokens     INT  NOT NULL DEFAULT 0,
    completion_tokens INT  NOT NULL DEFAULT 0,
    cost_usd          DOUBLE PRECISION NOT NULL DEFAULT 0
);
CREATE INDEX request_log_ts ON request_log (ts);
