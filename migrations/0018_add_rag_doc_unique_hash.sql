-- Migration 0018: Enforce unique active document content_hash per (tenant_id, user_id)
-- ARCH: §7 sqlx Rules, §9 RAG Rules — Eliminates concurrent upload deduplication races.
-- Forward-safe note: Deduplicates any pre-existing non-failed duplicate rows (preserving 'ready'
-- over 'processing' and newest created_at) before creating the partial unique index, so existing
-- databases upgrade cleanly without failing on historical race duplicates.
-- Rollback note / risk: Roll back via `DROP INDEX IF EXISTS idx_rag_documents_tenant_user_hash;`.
-- Partial index creation briefly locks writes on `rag_documents` in SQLite; negligible for typical corpora.

DELETE FROM rag_documents
WHERE status != 'failed'
  AND EXISTS (
      SELECT 1
      FROM rag_documents AS winner
      WHERE winner.tenant_id = rag_documents.tenant_id
        AND winner.user_id = rag_documents.user_id
        AND winner.content_hash = rag_documents.content_hash
        AND winner.status != 'failed'
        AND (
            (CASE winner.status WHEN 'ready' THEN 0 ELSE 1 END)
                < (CASE rag_documents.status WHEN 'ready' THEN 0 ELSE 1 END)
            OR (
                (CASE winner.status WHEN 'ready' THEN 0 ELSE 1 END)
                    = (CASE rag_documents.status WHEN 'ready' THEN 0 ELSE 1 END)
                AND (
                    winner.created_at > rag_documents.created_at
                    OR (winner.created_at = rag_documents.created_at AND winner.id < rag_documents.id)
                )
            )
        )
  );

CREATE UNIQUE INDEX IF NOT EXISTS idx_rag_documents_tenant_user_hash
    ON rag_documents (tenant_id, user_id, content_hash)
    WHERE status != 'failed';
