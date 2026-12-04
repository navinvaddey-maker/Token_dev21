-- ARCH: ARCHITECTURE.md §3.1, §3.2 — Add tenant-scoped RAG collections and bitemporal document metadata.
-- Rollback / Risk notes:
--   Rollback (destructive to collection/temporal metadata):
--     DROP INDEX IF EXISTS idx_rag_collections_tenant_user;
--     DROP INDEX IF EXISTS idx_rag_documents_tenant_user_collection;
--     ALTER TABLE rag_documents DROP COLUMN supersedes_document_id;
--     ALTER TABLE rag_documents DROP COLUMN version_label;
--     ALTER TABLE rag_documents DROP COLUMN effective_date;
--     ALTER TABLE rag_documents DROP COLUMN collection_id;
--     DROP TABLE IF EXISTS rag_collections;
--   Risk: Forward-safe table creation and nullable column additions on rag_documents;
--     zero table rewrite or long-lived locks in SQLite.

CREATE TABLE IF NOT EXISTS rag_collections (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    name TEXT NOT NULL,
    default_domain TEXT,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(tenant_id, user_id, name)
);

ALTER TABLE rag_documents ADD COLUMN collection_id TEXT;
ALTER TABLE rag_documents ADD COLUMN effective_date TEXT;
ALTER TABLE rag_documents ADD COLUMN version_label TEXT;
ALTER TABLE rag_documents ADD COLUMN supersedes_document_id TEXT;

CREATE INDEX IF NOT EXISTS idx_rag_documents_tenant_user_collection ON rag_documents (tenant_id, user_id, collection_id);
CREATE INDEX IF NOT EXISTS idx_rag_collections_tenant_user ON rag_collections (tenant_id, user_id);
