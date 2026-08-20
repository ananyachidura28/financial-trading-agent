-- ====================================================================
-- Supabase PostgreSQL + pgvector Schema for Financial Document RAG
-- ====================================================================

-- 1. Enable pgvector extension for vector storage and similarity search
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Create document_chunks table to store document text and embeddings
CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGINT PRIMARY KEY GENERATED ALWAYS AS IDENTITY,
    document_id TEXT NOT NULL,
    content TEXT NOT NULL,
    company TEXT,
    document_type TEXT,
    source TEXT,
    page_number INTEGER,
    metadata JSONB DEFAULT '{}'::jsonb,
    embedding VECTOR(768), -- 768 dimensions tailored for Google Gemini embeddings
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 3. Create HNSW Index for fast cosine vector similarity search
CREATE INDEX IF NOT EXISTS document_chunks_embedding_hnsw_idx 
ON document_chunks 
USING hnsw (embedding vector_cosine_ops);

-- 4. Create GIN Index for fast PostgreSQL Full-Text Keyword Search (FTS)
CREATE INDEX IF NOT EXISTS document_chunks_fts_idx 
ON document_chunks 
USING gin (to_tsvector('english', content));

-- 5. Disable Row Level Security (RLS) on document_chunks to allow public API inserts
ALTER TABLE document_chunks DISABLE ROW LEVEL SECURITY;

-- 6. Create Vector Similarity Search RPC Function
CREATE OR REPLACE FUNCTION match_document_chunks (
  query_embedding VECTOR(768),
  match_threshold FLOAT DEFAULT 0.0,
  match_count INT DEFAULT 5,
  filter_company TEXT DEFAULT NULL,
  filter_document_type TEXT DEFAULT NULL
)
RETURNS TABLE (
  id BIGINT,
  document_id TEXT,
  content TEXT,
  company TEXT,
  document_type TEXT,
  source TEXT,
  page_number INT,
  metadata JSONB,
  similarity FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
  RETURN QUERY
  SELECT
    dc.id,
    dc.document_id,
    dc.content,
    dc.company,
    dc.document_type,
    dc.source,
    dc.page_number,
    dc.metadata,
    1 - (dc.embedding <=> query_embedding) AS similarity
  FROM document_chunks dc
  WHERE 1 - (dc.embedding <=> query_embedding) >= match_threshold
    AND (filter_company IS NULL OR dc.company = filter_company)
    AND (filter_document_type IS NULL OR dc.document_type = filter_document_type)
  ORDER BY dc.embedding <=> query_embedding
  LIMIT match_count;
END;
$$;

-- 7. Create Full-Text Keyword Search RPC Function
CREATE OR REPLACE FUNCTION match_document_chunks_keywords (
  query_text TEXT,
  match_count INT DEFAULT 5,
  filter_company TEXT DEFAULT NULL,
  filter_document_type TEXT DEFAULT NULL
)
RETURNS TABLE (
  id BIGINT,
  document_id TEXT,
  content TEXT,
  company TEXT,
  document_type TEXT,
  source TEXT,
  page_number INT,
  metadata JSONB,
  similarity FLOAT
)
LANGUAGE plpgsql
AS $$
DECLARE
  formatted_query tsquery;
BEGIN
  -- Convert input text query to websearch tsquery
  formatted_query := websearch_to_tsquery('english', query_text);

  RETURN QUERY
  SELECT
    dc.id,
    dc.document_id,
    dc.content,
    dc.company,
    dc.document_type,
    dc.source,
    dc.page_number,
    dc.metadata,
    LEAST(GREATEST(ROUND(ts_rank_cd(to_tsvector('english', dc.content), formatted_query)::numeric, 4), 0.01), 1.0)::float AS similarity
  FROM document_chunks dc
  WHERE to_tsvector('english', dc.content) @@ formatted_query
    AND (filter_company IS NULL OR dc.company = filter_company)
    AND (filter_document_type IS NULL OR dc.document_type = filter_document_type)
  ORDER BY similarity DESC, dc.id ASC
  LIMIT match_count;
END;
$$;
