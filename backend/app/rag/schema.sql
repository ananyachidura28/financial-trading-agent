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

-- 4. Disable Row Level Security (RLS) on document_chunks to allow public API inserts
ALTER TABLE document_chunks DISABLE ROW LEVEL SECURITY;

-- 5. Create RPC similarity search function called by the application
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
