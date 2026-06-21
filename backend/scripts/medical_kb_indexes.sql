-- Medical knowledge RAG indexes.
-- Run this against the PostgreSQL database pointed to by MEDICAL_KB_PG_URL.

CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE INDEX IF NOT EXISTS idx_medical_kb_text_search
ON medical_knowledge_chunks
USING GIN (
    to_tsvector(
        'simple',
        coalesce(title, '') || ' ' || coalesce(embedding_text, '') || ' ' || coalesce(rag_text, '')
    )
);

CREATE INDEX IF NOT EXISTS idx_medical_kb_title_trgm
ON medical_knowledge_chunks
USING GIN (title gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_medical_kb_embedding_text_trgm
ON medical_knowledge_chunks
USING GIN (embedding_text gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_medical_kb_source_group
ON medical_knowledge_chunks (source, disease_group);
