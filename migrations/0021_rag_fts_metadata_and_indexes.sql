-- ARCH: ARCHITECTURE.md §3.1, §3.2 — Upgrade FTS5 virtual table with section_title & filename metadata and add RAG lifecycle/chunk indexes.
-- Rollback / Risk notes:
--   Rollback:
--     DROP TRIGGER IF EXISTS trg_rag_chunks_fts_ai;
--     DROP TRIGGER IF EXISTS trg_rag_chunks_fts_ad;
--     DROP TRIGGER IF EXISTS trg_rag_chunks_fts_au;
--     DROP TABLE IF EXISTS rag_chunks_fts;
--     DROP INDEX IF EXISTS idx_rag_documents_supersedes;
--     DROP INDEX IF EXISTS idx_rag_chunks_doc_chunk_idx;
--     -- Then recreate migration 0014 schema & triggers (chunk_id, document_id, content) if rolling back.
--   Risk:
--     Rebuilding rag_chunks_fts re-indexes existing rag_chunks rows in SQLite; triggers lock writes
--     briefly during migration execution. Additive indexes use IF NOT EXISTS and do not rewrite base tables.

CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc_chunk_idx
    ON rag_chunks (document_id, chunk_index);

CREATE INDEX IF NOT EXISTS idx_rag_documents_supersedes
    ON rag_documents (tenant_id, user_id, supersedes_document_id)
    WHERE supersedes_document_id IS NOT NULL;

DROP TRIGGER IF EXISTS trg_rag_chunks_fts_ai;
DROP TRIGGER IF EXISTS trg_rag_chunks_fts_ad;
DROP TRIGGER IF EXISTS trg_rag_chunks_fts_au;
DROP TABLE IF EXISTS rag_chunks_fts;

CREATE VIRTUAL TABLE rag_chunks_fts USING fts5(
    chunk_id UNINDEXED,
    document_id UNINDEXED,
    content,
    section_title,
    filename,
    tokenize = 'porter unicode61'
);

INSERT INTO rag_chunks_fts(chunk_id, document_id, content, section_title, filename)
SELECT
    c.id,
    c.document_id,
    c.content,
    COALESCE(json_extract(c.metadata, '$.section_title'), ''),
    COALESCE(d.filename, '')
FROM rag_chunks c
JOIN rag_documents d ON c.document_id = d.id;

CREATE TRIGGER IF NOT EXISTS trg_rag_chunks_fts_ai AFTER INSERT ON rag_chunks
BEGIN
    INSERT INTO rag_chunks_fts(chunk_id, document_id, content, section_title, filename)
    VALUES (
        new.id,
        new.document_id,
        new.content,
        COALESCE(json_extract(new.metadata, '$.section_title'), ''),
        COALESCE((SELECT d.filename FROM rag_documents d WHERE d.id = new.document_id), '')
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_rag_chunks_fts_ad AFTER DELETE ON rag_chunks
BEGIN
    DELETE FROM rag_chunks_fts WHERE chunk_id = old.id;
END;

CREATE TRIGGER IF NOT EXISTS trg_rag_chunks_fts_au AFTER UPDATE OF content, metadata ON rag_chunks
BEGIN
    DELETE FROM rag_chunks_fts WHERE chunk_id = old.id;
    INSERT INTO rag_chunks_fts(chunk_id, document_id, content, section_title, filename)
    VALUES (
        new.id,
        new.document_id,
        new.content,
        COALESCE(json_extract(new.metadata, '$.section_title'), ''),
        COALESCE((SELECT d.filename FROM rag_documents d WHERE d.id = new.document_id), '')
    );
END;
