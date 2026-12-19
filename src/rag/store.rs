//! SQLite-backed vector and FTS5 hybrid store for RAG documents, collections, and chunks.
//!
//! // ARCH: ARCHITECTURE.md §3.1, §3.2, §7 — Tenant- and user-scoped chunk persistence,
//! // lifecycle filtering, `spawn_blocking` cosine scoring, FTS5 BM25 search, and RRF fusion.

use once_cell::sync::Lazy;
use regex::Regex;
use sqlx::SqlitePool;
use uuid::Uuid;

use super::embeddings::cosine_similarity;
use super::fts_query::FtsQueryBuilder;
use super::fusion::HybridRankFuser;
use super::lifecycle::DocumentLifecycleFilter;
use super::types::*;

/// Ready chunk candidate returned by [`RagStore::fetch_stale_model_chunks_scoped`] for re-embedding.
#[derive(Debug, Clone)]
pub struct StaleChunkRecord {
    /// Chunk primary key (`rag_chunks.id`).
    pub chunk_id: String,
    /// Owning document filename (`rag_documents.filename`).
    pub filename: String,
    /// Optional document effective date (`rag_documents.effective_date`).
    pub effective_date: Option<String>,
    /// Raw chunk text content (`rag_chunks.content`).
    pub content: String,
    /// Parsed chunk provenance metadata (`section_title`, `page_number`).
    pub metadata: Option<ChunkMetadata>,
}

/// Re-computed vector payload applied atomically by [`RagStore::update_chunk_embeddings_batch`].
#[derive(Debug, Clone)]
pub struct ChunkEmbeddingUpdate {
    /// Chunk primary key (`rag_chunks.id`).
    pub chunk_id: String,
    /// L2-normalized embedding vector (`EMBEDDING_DIM` elements).
    pub embedding: Vec<f32>,
    /// Active embedding model identifier stamped on the chunk.
    pub embedding_model: String,
    /// Active embedding model version stamped on the chunk.
    pub model_version: String,
}

/// SQLite-backed vector store for RAG document chunks.
///
/// Stores embeddings as BLOBs and performs cosine similarity search in Rust
/// (not SQL) for correctness and flexibility. At <10K chunks this is fast enough
/// (sub-100ms). For larger corpora, swap in a dedicated vector index (e.g., usearch).
#[derive(Clone)]
pub struct RagStore {
    pool: SqlitePool,
}

impl RagStore {
    pub fn new(pool: SqlitePool) -> Self {
        Self { pool }
    }

    pub fn pool(&self) -> SqlitePool {
        self.pool.clone()
    }

    // ── Document CRUD ──────────────────────────────────────────────────────

    /// Insert a new document record (status = "processing") using the default tenant.
    pub async fn insert_document(&self, doc: &RagDocument) -> Result<(), sqlx::Error> {
        self.insert_document_with_tenant(doc, "default").await
    }

    /// Insert a new document record with an explicit tenant scope.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on insert failure.
    pub async fn insert_document_with_tenant(
        &self,
        doc: &RagDocument,
        tenant_id: &str,
    ) -> Result<(), sqlx::Error> {
        if tenant_id == "default" {
            sqlx::query(
                r#"INSERT INTO rag_documents (id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at, collection_id, effective_date, version_label, supersedes_document_id)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)"#,
            )
            .bind(&doc.id)
            .bind(&doc.user_id)
            .bind(&doc.filename)
            .bind(&doc.domain)
            .bind(&doc.content_hash)
            .bind(doc.page_count)
            .bind(doc.chunk_count)
            .bind(doc.status.as_str())
            .bind(doc.created_at)
            .bind(doc.updated_at)
            .bind(&doc.collection_id)
            .bind(&doc.effective_date)
            .bind(&doc.version_label)
            .bind(&doc.supersedes_document_id)
            .execute(&self.pool)
            .await?;
        } else {
            sqlx::query(
                r#"INSERT INTO rag_documents (id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at, tenant_id, collection_id, effective_date, version_label, supersedes_document_id)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)"#,
            )
            .bind(&doc.id)
            .bind(&doc.user_id)
            .bind(&doc.filename)
            .bind(&doc.domain)
            .bind(&doc.content_hash)
            .bind(doc.page_count)
            .bind(doc.chunk_count)
            .bind(doc.status.as_str())
            .bind(doc.created_at)
            .bind(doc.updated_at)
            .bind(tenant_id)
            .bind(&doc.collection_id)
            .bind(&doc.effective_date)
            .bind(&doc.version_label)
            .bind(&doc.supersedes_document_id)
            .execute(&self.pool)
            .await?;
        }
        Ok(())
    }

    /// Update document status and chunk_count after ingestion completes.
    pub async fn update_document_status(
        &self,
        doc_id: &str,
        status: DocumentStatus,
        chunk_count: i64,
        page_count: i64,
        domain: Option<&str>,
    ) -> Result<(), sqlx::Error> {
        sqlx::query(
            r#"UPDATE rag_documents
               SET status = $1, chunk_count = $2, page_count = $3, domain = $4, updated_at = $5
               WHERE id = $6"#,
        )
        .bind(status.as_str())
        .bind(chunk_count)
        .bind(page_count)
        .bind(domain)
        .bind(chrono::Utc::now())
        .bind(doc_id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Get a single document by ID, scoped to user.
    pub async fn get_document(
        &self,
        user_id: &str,
        doc_id: &str,
    ) -> Result<Option<RagDocument>, sqlx::Error> {
        self.get_document_scoped("default", user_id, doc_id).await
    }

    /// Get a single document by ID, scoped to tenant and user.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on query failure.
    pub async fn get_document_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        doc_id: &str,
    ) -> Result<Option<RagDocument>, sqlx::Error> {
        let row = sqlx::query_as::<_, RagDocumentRow>(
            "SELECT id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at,
                    collection_id, effective_date, version_label, supersedes_document_id
             FROM rag_documents WHERE id = $1 AND user_id = $2 AND tenant_id = $3",
        )
        .bind(doc_id)
        .bind(user_id)
        .bind(tenant_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|r| r.into()))
    }

    /// List all documents for a user under default tenant.
    pub async fn list_documents(
        &self,
        user_id: &str,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<RagDocument>, sqlx::Error> {
        self.list_documents_scoped("default", user_id, limit, offset)
            .await
    }

    /// List all documents for a user scoped to a specific tenant.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on query failure.
    pub async fn list_documents_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<RagDocument>, sqlx::Error> {
        let rows = sqlx::query_as::<_, RagDocumentRow>(
            "SELECT id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at,
                    collection_id, effective_date, version_label, supersedes_document_id
             FROM rag_documents WHERE user_id = $1 AND tenant_id = $4 ORDER BY created_at DESC LIMIT $2 OFFSET $3",
        )
        .bind(user_id)
        .bind(limit)
        .bind(offset)
        .bind(tenant_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.into()).collect())
    }

    /// Delete a document and all its chunks (CASCADE in schema).
    pub async fn delete_document(&self, user_id: &str, doc_id: &str) -> Result<bool, sqlx::Error> {
        self.delete_document_scoped("default", user_id, doc_id)
            .await
    }

    /// Delete a document scoped to tenant and user.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database execution failure.
    pub async fn delete_document_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        doc_id: &str,
    ) -> Result<bool, sqlx::Error> {
        let result = sqlx::query(
            "DELETE FROM rag_documents WHERE id = $1 AND user_id = $2 AND tenant_id = $3",
        )
        .bind(doc_id)
        .bind(user_id)
        .bind(tenant_id)
        .execute(&self.pool)
        .await?;
        Ok(result.rows_affected() > 0)
    }

    /// Admin: delete any document regardless of owning user.
    pub async fn admin_delete_document(&self, doc_id: &str) -> Result<bool, sqlx::Error> {
        let result = sqlx::query("DELETE FROM rag_documents WHERE id = $1")
            .bind(doc_id)
            .execute(&self.pool)
            .await?;
        Ok(result.rows_affected() > 0)
    }

    /// Admin: delete a document scoped to tenant regardless of owning user.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database execution failure.
    ///
    /// # Panics
    /// Never.
    pub async fn admin_delete_document_scoped(
        &self,
        tenant_id: &str,
        doc_id: &str,
    ) -> Result<bool, sqlx::Error> {
        // ARCH: §3.2 — tenant-scoped document deletion
        let result = sqlx::query("DELETE FROM rag_documents WHERE id = $1 AND tenant_id = $2")
            .bind(doc_id)
            .bind(tenant_id)
            .execute(&self.pool)
            .await?;
        Ok(result.rows_affected() > 0)
    }

    /// Admin: list documents for a specific tenant across all users, newest first.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database query failure.
    ///
    /// # Panics
    /// Never.
    pub async fn list_documents_by_tenant(
        &self,
        tenant_id: &str,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<RagDocument>, sqlx::Error> {
        // ARCH: §3.2 — tenant-isolated document listing
        let rows = sqlx::query_as::<_, RagDocumentRow>(
            "SELECT id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at,
                    collection_id, effective_date, version_label, supersedes_document_id
             FROM rag_documents WHERE tenant_id = $1 ORDER BY created_at DESC LIMIT $2 OFFSET $3",
        )
        .bind(tenant_id)
        .bind(limit)
        .bind(offset)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.into()).collect())
    }

    /// Admin: list documents across all users, newest first.
    pub async fn list_all_documents(
        &self,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<RagDocument>, sqlx::Error> {
        let rows = sqlx::query_as::<_, RagDocumentRow>(
            "SELECT id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at,
                    collection_id, effective_date, version_label, supersedes_document_id
             FROM rag_documents ORDER BY created_at DESC LIMIT $1 OFFSET $2",
        )
        .bind(limit)
        .bind(offset)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.into()).collect())
    }

    /// Check if a document with this content hash already exists for the user.
    pub async fn find_by_content_hash(
        &self,
        user_id: &str,
        content_hash: &str,
    ) -> Result<Option<RagDocument>, sqlx::Error> {
        self.find_by_content_hash_scoped("default", user_id, content_hash)
            .await
    }

    /// Check if a document with this content hash already exists for the tenant and user,
    /// preferring active (`status != 'failed'`) records deterministically before failed ones.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on query failure.
    pub async fn find_by_content_hash_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        content_hash: &str,
    ) -> Result<Option<RagDocument>, sqlx::Error> {
        let row = sqlx::query_as::<_, RagDocumentRow>(
            "SELECT id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at,
                    collection_id, effective_date, version_label, supersedes_document_id
             FROM rag_documents
             WHERE user_id = $1 AND content_hash = $2 AND tenant_id = $3
             ORDER BY CASE WHEN status != 'failed' THEN 0 ELSE 1 END, created_at DESC
             LIMIT 1",
        )
        .bind(user_id)
        .bind(content_hash)
        .bind(tenant_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|r| r.into()))
    }

    /// Returns the newest active (`status != 'failed'`) document matching `(tenant_id, user_id, content_hash)`.
    ///
    /// // FIX: H2 — dedicated lookup for concurrent unique-index (`0018`) race resolution.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on query failure.
    pub async fn find_active_by_content_hash_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        content_hash: &str,
    ) -> Result<Option<RagDocument>, sqlx::Error> {
        let row = sqlx::query_as::<_, RagDocumentRow>(
            "SELECT id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at,
                    collection_id, effective_date, version_label, supersedes_document_id
             FROM rag_documents
             WHERE user_id = $1 AND content_hash = $2 AND tenant_id = $3 AND status != 'failed'
             ORDER BY created_at DESC
             LIMIT 1",
        )
        .bind(user_id)
        .bind(content_hash)
        .bind(tenant_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|r| r.into()))
    }

    // ── Collections & Bitemporal Metadata ──────────────────────────────────

    /// Creates a new RAG collection scoped strictly to `(tenant_id, user_id)`.
    ///
    /// # Arguments
    /// * `tenant_id` - Owning tenant identifier.
    /// * `user_id` - Owning user identifier.
    /// * `name` - Unique collection name within `(tenant_id, user_id)` (1..=128 chars).
    /// * `default_domain` - Optional default scenario domain key.
    ///
    /// # Errors
    /// Returns `Err(String)` if `name` is empty/too long, if `(tenant_id, user_id, name)`
    /// already exists, or on any SQLite failure.
    ///
    /// # Panics
    /// Never.
    pub async fn create_collection_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        name: &str,
        default_domain: Option<&str>,
    ) -> Result<RagCollection, String> {
        // ARCH: ARCHITECTURE.md §3.2 — Collections isolate per-(tenant_id, user_id) namespaces.
        let trimmed_name = name.trim();
        if trimmed_name.is_empty() || trimmed_name.chars().count() > 128 {
            return Err("Validation: Collection name must be between 1 and 128 characters".into());
        }
        let clean_domain = default_domain
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let id = Uuid::new_v4().to_string();
        let created_at = chrono::Utc::now();

        sqlx::query(
            "INSERT INTO rag_collections (id, tenant_id, user_id, name, default_domain, created_at)
             VALUES ($1, $2, $3, $4, $5, $6)",
        )
        .bind(&id)
        .bind(tenant_id)
        .bind(user_id)
        .bind(trimmed_name)
        .bind(&clean_domain)
        .bind(created_at)
        .execute(&self.pool)
        .await
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("UNIQUE") {
                format!("Validation: Collection '{trimmed_name}' already exists")
            } else {
                msg
            }
        })?;

        Ok(RagCollection {
            id,
            tenant_id: tenant_id.to_string(),
            user_id: user_id.to_string(),
            name: trimmed_name.to_string(),
            default_domain: clean_domain,
            created_at,
        })
    }

    /// Lists all RAG collections owned by `(tenant_id, user_id)`, newest first.
    ///
    /// # Errors
    /// Returns `Err(String)` on SQLite query failure.
    ///
    /// # Panics
    /// Never.
    pub async fn list_collections_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
    ) -> Result<Vec<RagCollection>, String> {
        // ARCH: ARCHITECTURE.md §3.2 — Tenant-and-user-scoped collection listing (bounded to 200 rows).
        let rows = sqlx::query_as::<_, RagCollectionRow>(
            "SELECT id, tenant_id, user_id, name, default_domain, created_at
             FROM rag_collections
             WHERE tenant_id = $1 AND user_id = $2
             ORDER BY created_at DESC, name ASC
             LIMIT 200",
        )
        .bind(tenant_id)
        .bind(user_id)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| e.to_string())?;

        Ok(rows.into_iter().map(Into::into).collect())
    }

    /// Deletes a collection scoped to `(tenant_id, user_id)` inside a transaction, clearing
    /// `collection_id = NULL` on any documents assigned to that collection first.
    ///
    /// # Errors
    /// Returns `Err(String)` on transaction or SQLite failure; rolls back atomically on error.
    ///
    /// # Panics
    /// Never.
    ///
    /// # Invariants
    /// Documents remain intact with `collection_id = NULL` whenever the collection is deleted.
    pub async fn delete_collection_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        collection_id: &str,
    ) -> Result<bool, String> {
        // ARCH: ARCHITECTURE.md §3.2, §7 — Atomic unassign + delete in a single transaction.
        let mut tx = self.pool.begin().await.map_err(|e| e.to_string())?;

        sqlx::query(
            "UPDATE rag_documents
             SET collection_id = NULL, updated_at = $1
             WHERE tenant_id = $2 AND user_id = $3 AND collection_id = $4",
        )
        .bind(chrono::Utc::now())
        .bind(tenant_id)
        .bind(user_id)
        .bind(collection_id)
        .execute(&mut *tx)
        .await
        .map_err(|e| e.to_string())?;

        let deleted = sqlx::query(
            "DELETE FROM rag_collections
             WHERE id = $1 AND tenant_id = $2 AND user_id = $3",
        )
        .bind(collection_id)
        .bind(tenant_id)
        .bind(user_id)
        .execute(&mut *tx)
        .await
        .map_err(|e| e.to_string())?;

        tx.commit().await.map_err(|e| e.to_string())?;
        Ok(deleted.rows_affected() > 0)
    }

    /// Updates collection assignment and bitemporal metadata on a document scoped to `(tenant_id, user_id)`.
    ///
    /// # Arguments
    /// * `tenant_id` - Owning tenant identifier.
    /// * `user_id` - Owning user identifier.
    /// * `doc_id` - Target document identifier.
    /// * `collection_id` - Optional collection identifier (`None` unassigns).
    /// * `effective_date` - Optional `YYYY-MM-DD` effective date.
    /// * `version_label` - Optional version label.
    /// * `supersedes_document_id` - Optional superseded document identifier.
    ///
    /// # Errors
    /// Returns `Err(String)` on SQLite failure.
    ///
    /// # Panics
    /// Never.
    #[allow(clippy::too_many_arguments)] // Maps 1:1 to migration 0019 document metadata columns.
    pub async fn update_document_metadata_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        doc_id: &str,
        collection_id: Option<&str>,
        effective_date: Option<&str>,
        version_label: Option<&str>,
        supersedes_document_id: Option<&str>,
    ) -> Result<bool, String> {
        // ARCH: ARCHITECTURE.md §3.2 — Tenant-and-user-scoped bitemporal & collection metadata update.
        let res = sqlx::query(
            "UPDATE rag_documents
             SET collection_id = $1,
                 effective_date = $2,
                 version_label = $3,
                 supersedes_document_id = $4,
                 updated_at = $5
             WHERE id = $6 AND tenant_id = $7 AND user_id = $8",
        )
        .bind(collection_id)
        .bind(effective_date)
        .bind(version_label)
        .bind(supersedes_document_id)
        .bind(chrono::Utc::now())
        .bind(doc_id)
        .bind(tenant_id)
        .bind(user_id)
        .execute(&self.pool)
        .await
        .map_err(|e| e.to_string())?;

        Ok(res.rows_affected() > 0)
    }

    /// Lists all document IDs belonging to `collection_id` scoped strictly to `(tenant_id, user_id)`.
    ///
    /// # Errors
    /// Returns `Err(String)` on SQLite query failure.
    ///
    /// # Panics
    /// Never.
    pub async fn list_document_ids_in_collection_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        collection_id: &str,
    ) -> Result<Vec<String>, String> {
        // ARCH: ARCHITECTURE.md §3.2 — Served by idx_rag_documents_tenant_user_collection.
        let ids: Vec<String> = sqlx::query_scalar(
            "SELECT id
             FROM rag_documents
             WHERE tenant_id = $1 AND user_id = $2 AND collection_id = $3
             ORDER BY created_at DESC",
        )
        .bind(tenant_id)
        .bind(user_id)
        .bind(collection_id)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| e.to_string())?;

        Ok(ids)
    }

    /// Counts `(active_count, superseded_count)` among ready documents owned by `(tenant_id, user_id)`,
    /// optionally scoped to `document_ids`.
    ///
    /// A ready document is classified as superseded when another ready document in the same
    /// `(tenant_id, user_id)` scope references it via `supersedes_document_id` (migration `0019`).
    /// Served by `idx_rag_documents_tenant_user (tenant_id, user_id)`.
    /// Chunks `document_ids` in batches of 500 to stay well below SQLite's bound-parameter ceiling.
    ///
    /// # Arguments
    /// * `tenant_id` - Owning tenant identifier.
    /// * `user_id` - Owning user identifier.
    /// * `document_ids` - Optional allowlist restricting which document IDs are counted.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database query failure.
    ///
    /// # Panics
    /// Never.
    pub async fn count_document_lifecycle_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        document_ids: Option<&[String]>,
    ) -> Result<(usize, usize), sqlx::Error> {
        // ARCH: ARCHITECTURE.md §3.2 — Tenant-and-user-scoped document lifecycle metrics.
        // FIX: H-3 — Deduplicate and chunk doc_ids in groups of 500 to never exceed SQLite parameter limits.
        if let Some(doc_ids) = document_ids {
            if doc_ids.is_empty() {
                return Ok((0, 0));
            }
            let unique_ids = deduplicate_str_refs(doc_ids);
            let mut total_active = 0usize;
            let mut total_superseded = 0usize;
            for chunk in unique_ids.chunks(500) {
                let placeholders: Vec<String> =
                    (0..chunk.len()).map(|i| format!("${}", i + 3)).collect();
                let in_clause = placeholders.join(", ");
                let query_str = format!(
                    "SELECT
                         COALESCE(SUM(CASE WHEN NOT EXISTS (
                             SELECT 1 FROM rag_documents newer
                             WHERE newer.tenant_id = d.tenant_id
                               AND newer.user_id = d.user_id
                               AND newer.status = 'ready'
                               AND newer.supersedes_document_id = d.id
                         ) THEN 1 ELSE 0 END), 0) AS active_count,
                         COALESCE(SUM(CASE WHEN EXISTS (
                             SELECT 1 FROM rag_documents newer
                             WHERE newer.tenant_id = d.tenant_id
                               AND newer.user_id = d.user_id
                               AND newer.status = 'ready'
                               AND newer.supersedes_document_id = d.id
                         ) THEN 1 ELSE 0 END), 0) AS superseded_count
                     FROM rag_documents d
                     WHERE d.tenant_id = $1 AND d.user_id = $2 AND d.status = 'ready'
                       AND d.id IN ({in_clause})"
                );
                let mut q = sqlx::query_as::<_, (i64, i64)>(&query_str)
                    .bind(tenant_id)
                    .bind(user_id);
                for id in chunk {
                    q = q.bind(*id);
                }
                let (active, superseded) = q.fetch_one(&self.pool).await?;
                total_active =
                    total_active.saturating_add(usize::try_from(active.max(0)).unwrap_or(0));
                total_superseded = total_superseded
                    .saturating_add(usize::try_from(superseded.max(0)).unwrap_or(0));
            }
            return Ok((total_active, total_superseded));
        }

        let (active, superseded): (i64, i64) = sqlx::query_as(
            "SELECT
                 COALESCE(SUM(CASE WHEN NOT EXISTS (
                     SELECT 1 FROM rag_documents newer
                     WHERE newer.tenant_id = d.tenant_id
                       AND newer.user_id = d.user_id
                       AND newer.status = 'ready'
                       AND newer.supersedes_document_id = d.id
                 ) THEN 1 ELSE 0 END), 0) AS active_count,
                 COALESCE(SUM(CASE WHEN EXISTS (
                     SELECT 1 FROM rag_documents newer
                     WHERE newer.tenant_id = d.tenant_id
                       AND newer.user_id = d.user_id
                       AND newer.status = 'ready'
                       AND newer.supersedes_document_id = d.id
                 ) THEN 1 ELSE 0 END), 0) AS superseded_count
             FROM rag_documents d
             WHERE d.tenant_id = $1 AND d.user_id = $2 AND d.status = 'ready'",
        )
        .bind(tenant_id)
        .bind(user_id)
        .fetch_one(&self.pool)
        .await?;

        Ok((
            usize::try_from(active.max(0)).unwrap_or(0),
            usize::try_from(superseded.max(0)).unwrap_or(0),
        ))
    }

    // ── Chunk CRUD ─────────────────────────────────────────────────────────

    /// Insert a batch of chunks for a document inside a single SQLite transaction.
    ///
    /// ARCH: §3.2 & Workstream 3 — All chunk inserts are wrapped in a single transaction
    /// so N chunk inserts perform exactly 1 fsync rather than N fsyncs.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database write failure; transaction is rolled back on error.
    pub async fn insert_chunks(&self, chunks: &[RagChunk]) -> Result<(), sqlx::Error> {
        if chunks.is_empty() {
            return Ok(());
        }
        let mut tx = self.pool.begin().await?;
        for chunk in chunks {
            insert_chunk_on_tx(&mut tx, chunk).await?;
        }
        tx.commit().await?;
        Ok(())
    }

    /// Atomically inserts all ingested `chunks` and marks `doc_id` as `ready` with page, chunk,
    /// and domain metadata inside a single SQLite transaction.
    ///
    /// // ARCH: ARCHITECTURE.md §3.1, §7 — Prevents partially-ingested documents (`status = 'processing'`
    /// // with partial chunks or `'ready'` without chunks) from persisting if any write fails.
    ///
    /// # Arguments
    /// * `doc_id` - Target `rag_documents.id`.
    /// * `chunks` - Chunks extracted and embedded for `doc_id`.
    /// * `page_count` - Total extracted PDF pages.
    /// * `detected_domain` - Optional auto-detected scenario domain key.
    ///
    /// # Errors
    /// Returns `sqlx::Error` if any chunk insert, metadata serialization, or status update fails;
    /// the entire transaction is rolled back automatically.
    ///
    /// # Panics
    /// Never.
    ///
    /// # Invariants
    /// Either all `chunks` and the `status = 'ready'` update commit together, or none do.
    pub async fn commit_ingested_document_chunks(
        &self,
        doc_id: &str,
        chunks: &[RagChunk],
        page_count: i64,
        detected_domain: Option<&str>,
    ) -> Result<(), sqlx::Error> {
        // ARCH: ARCHITECTURE.md §3.1 — Single-transaction commit for chunks + document readiness.
        let mut tx = self.pool.begin().await?;
        for chunk in chunks {
            insert_chunk_on_tx(&mut tx, chunk).await?;
        }

        let chunk_count = i64::try_from(chunks.len()).unwrap_or(i64::MAX);
        sqlx::query(
            r#"UPDATE rag_documents
               SET status = $1, chunk_count = $2, page_count = $3, domain = $4, updated_at = $5
               WHERE id = $6"#,
        )
        .bind(DocumentStatus::Ready.as_str())
        .bind(chunk_count)
        .bind(page_count)
        .bind(detected_domain)
        .bind(chrono::Utc::now())
        .bind(doc_id)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(())
    }

    /// Get chunk count for a document.
    pub async fn get_chunk_count(&self, doc_id: &str) -> Result<i64, sqlx::Error> {
        let row: (i64,) = sqlx::query_as("SELECT COUNT(*) FROM rag_chunks WHERE document_id = $1")
            .bind(doc_id)
            .fetch_one(&self.pool)
            .await?;
        Ok(row.0)
    }

    /// Fetches specific sibling `chunk_index` rows for a ready document scoped to `(tenant_id, user_id)`.
    ///
    /// Used by retrieval boundary-stitching so top hits include adjacent provisos/continuations
    /// without violating tenant, user, or document readiness isolation.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database query failure.
    ///
    /// # Panics
    /// Never.
    pub async fn fetch_adjacent_chunks_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        document_id: &str,
        chunk_indices: &[i64],
    ) -> Result<Vec<RagChunk>, sqlx::Error> {
        // ARCH: §3.2 — enforce (user_id, tenant_id, document_id, status='ready') boundary on sibling lookup.
        if chunk_indices.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders: Vec<String> = (0..chunk_indices.len())
            .map(|i| format!("${}", i + 4))
            .collect();
        let in_clause = placeholders.join(", ");
        let query_str = format!(
            "SELECT c.id, c.document_id, c.chunk_index, c.content, c.metadata, c.token_count,
                    c.created_at, c.embedding_model, c.model_version
             FROM rag_chunks c
             JOIN rag_documents d ON c.document_id = d.id
             WHERE d.user_id = $1 AND d.tenant_id = $2 AND c.document_id = $3
               AND d.status = 'ready' AND c.chunk_index IN ({in_clause})
             ORDER BY c.chunk_index ASC"
        );
        let mut q = sqlx::query_as::<_, AdjacentChunkRow>(&query_str)
            .bind(user_id)
            .bind(tenant_id)
            .bind(document_id);
        for &idx in chunk_indices {
            q = q.bind(idx);
        }
        let rows = q.fetch_all(&self.pool).await?;
        Ok(rows.into_iter().map(adjacent_row_to_chunk).collect())
    }

    /// Fetches all requested `(document_id, chunk_indices)` sibling rows for ready documents scoped
    /// to `(tenant_id, user_id)` in a single parameterized SQL query.
    ///
    /// // ARCH: ARCHITECTURE.md §3.2 — Eliminates N+1 sibling round-trips during top-4 context
    /// // stitching while enforcing strict `(user_id, tenant_id, status = 'ready')` isolation.
    ///
    /// # Arguments
    /// * `tenant_id` - Owning tenant identifier.
    /// * `user_id` - Owning user identifier.
    /// * `targets` - `(document_id, chunk_indices)` pairs to fetch.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database query failure.
    ///
    /// # Panics
    /// Never.
    pub async fn fetch_adjacent_chunks_batch_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        targets: &[(String, Vec<i64>)],
    ) -> Result<Vec<RagChunk>, sqlx::Error> {
        let valid_targets: Vec<(&str, &[i64])> = targets
            .iter()
            .filter(|(doc_id, indices)| !doc_id.is_empty() && !indices.is_empty())
            .map(|(doc_id, indices)| (doc_id.as_str(), indices.as_slice()))
            .collect();
        if valid_targets.is_empty() {
            return Ok(Vec::new());
        }

        let mut param_idx = 3usize;
        let mut or_clauses = Vec::with_capacity(valid_targets.len());
        for (_, indices) in &valid_targets {
            let doc_param = param_idx;
            param_idx += 1;
            let mut idx_placeholders = Vec::with_capacity(indices.len());
            for _ in *indices {
                idx_placeholders.push(format!("${param_idx}"));
                param_idx += 1;
            }
            or_clauses.push(format!(
                "(c.document_id = ${doc_param} AND c.chunk_index IN ({}))",
                idx_placeholders.join(", ")
            ));
        }

        let predicate = or_clauses.join(" OR ");
        let query_str = format!(
            "SELECT c.id, c.document_id, c.chunk_index, c.content, c.metadata, c.token_count,
                    c.created_at, c.embedding_model, c.model_version
             FROM rag_chunks c
             JOIN rag_documents d ON c.document_id = d.id
             WHERE d.user_id = $1 AND d.tenant_id = $2
               AND d.status = 'ready'
               AND ({predicate})
             ORDER BY c.document_id ASC, c.chunk_index ASC"
        );

        let mut q = sqlx::query_as::<_, AdjacentChunkRow>(&query_str)
            .bind(user_id)
            .bind(tenant_id);
        for (doc_id, indices) in &valid_targets {
            q = q.bind(*doc_id);
            for &idx in *indices {
                q = q.bind(idx);
            }
        }

        let rows = q.fetch_all(&self.pool).await?;
        Ok(rows.into_iter().map(adjacent_row_to_chunk).collect())
    }

    /// Fetches ready chunks owned by `(tenant_id, user_id)` whose `(embedding_model, model_version)`
    /// differs from `(target_model, target_version)`, bounded to `limit` rows.
    ///
    /// // ARCH: ARCHITECTURE.md §3.2, §8 — Enforces strict `(tenant_id, user_id, status = 'ready')`
    /// // isolation while selecting stale hash or legacy-model vectors for re-embedding.
    ///
    /// # Arguments
    /// * `tenant_id` - Owning tenant identifier.
    /// * `user_id` - Owning user identifier.
    /// * `target_model` - Active embedding model identifier.
    /// * `target_version` - Active embedding model version.
    /// * `limit` - Maximum rows to fetch (clamped to `1..=10_000`).
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database query failure.
    ///
    /// # Panics
    /// Never.
    pub async fn fetch_stale_model_chunks_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        target_model: &str,
        target_version: &str,
        limit: usize,
    ) -> Result<Vec<StaleChunkRecord>, sqlx::Error> {
        let clamped_limit = i64::try_from(limit.clamp(1, 10_000)).unwrap_or(10_000);
        let rows = sqlx::query_as::<_, StaleChunkRow>(
            "SELECT c.id AS chunk_id, d.filename, d.effective_date, c.content, c.metadata
             FROM rag_chunks c
             JOIN rag_documents d ON c.document_id = d.id
             WHERE d.tenant_id = $1
               AND d.user_id = $2
               AND d.status = 'ready'
               AND (c.embedding_model != $3 OR c.model_version != $4)
             ORDER BY d.created_at ASC, c.chunk_index ASC
             LIMIT $5",
        )
        .bind(tenant_id)
        .bind(user_id)
        .bind(target_model)
        .bind(target_version)
        .bind(clamped_limit)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .into_iter()
            .map(|r| StaleChunkRecord {
                chunk_id: r.chunk_id,
                filename: r.filename,
                effective_date: r.effective_date,
                content: r.content,
                metadata: r
                    .metadata
                    .as_deref()
                    .and_then(|raw| serde_json::from_str::<ChunkMetadata>(raw).ok()),
            })
            .collect())
    }

    /// Atomically updates `(embedding, embedding_model, model_version)` for a batch of chunks
    /// scoped strictly to `(tenant_id, user_id)` inside a single SQLite transaction.
    ///
    /// // ARCH: ARCHITECTURE.md §3.2, §7 — Keeps DB transactions write-only (never open across
    /// // ONNX inference) and enforces `(tenant_id, user_id, status = 'ready')` ownership.
    ///
    /// # Arguments
    /// * `tenant_id` - Owning tenant identifier.
    /// * `user_id` - Owning user identifier.
    /// * `updates` - Re-computed chunk vectors and active model metadata.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on transaction or SQLite failure; rolls back atomically on error.
    ///
    /// # Panics
    /// Never.
    pub async fn update_chunk_embeddings_batch(
        &self,
        tenant_id: &str,
        user_id: &str,
        updates: &[ChunkEmbeddingUpdate],
    ) -> Result<usize, sqlx::Error> {
        if updates.is_empty() {
            return Ok(0);
        }
        let mut tx = self.pool.begin().await?;
        let mut rows_updated = 0usize;
        for item in updates {
            let blob = embedding_to_bytes(&item.embedding);
            let res = sqlx::query(
                "UPDATE rag_chunks
                 SET embedding = $1, embedding_model = $2, model_version = $3
                 WHERE id = $4
                   AND EXISTS (
                       SELECT 1 FROM rag_documents d
                       WHERE d.id = rag_chunks.document_id
                         AND d.tenant_id = $5
                         AND d.user_id = $6
                         AND d.status = 'ready'
                   )",
            )
            .bind(&blob)
            .bind(&item.embedding_model)
            .bind(&item.model_version)
            .bind(&item.chunk_id)
            .bind(tenant_id)
            .bind(user_id)
            .execute(&mut *tx)
            .await?;
            rows_updated += usize::try_from(res.rows_affected()).unwrap_or(0);
        }
        tx.commit().await?;
        Ok(rows_updated)
    }

    // ── Vector Search ──────────────────────────────────────────────────────

    /// Retrieve the top-K most similar chunks to the query embedding.
    pub async fn search(
        &self,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
    ) -> Result<Vec<SearchResult>, sqlx::Error> {
        self.search_scoped(
            "default",
            query_embedding,
            user_id,
            document_ids,
            top_k,
            min_similarity,
        )
        .await
    }

    /// Retrieve top-K most similar chunks scoped to `tenant_id` and `user_id`.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database failure.
    pub async fn search_scoped(
        &self,
        tenant_id: &str,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
    ) -> Result<Vec<SearchResult>, sqlx::Error> {
        self.search_filtered_scoped(
            tenant_id,
            query_embedding,
            user_id,
            document_ids,
            top_k,
            min_similarity,
            &|_: &SearchResult| true,
        )
        .await
    }

    /// Dense top-K search where `filter` is applied to every candidate BEFORE ranking/truncation.
    ///
    /// Because this is a full scan, a candidate that passes `filter` and `min_similarity`
    /// is never lost to higher-ranked candidates that `filter` rejects.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database failure (e.g. missing tables).
    pub async fn search_filtered<F>(
        &self,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
        filter: &F,
    ) -> Result<Vec<SearchResult>, sqlx::Error>
    where
        F: Fn(&SearchResult) -> bool + Sync,
    {
        self.search_filtered_scoped(
            "default",
            query_embedding,
            user_id,
            document_ids,
            top_k,
            min_similarity,
            filter,
        )
        .await
    }

    /// Dense top-K search scoped to a specific tenant ID using `DEFAULT_EMBEDDING_MODEL`
    /// and `DEFAULT_MODEL_VERSION`.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database failure.
    pub async fn search_filtered_scoped<F>(
        &self,
        tenant_id: &str,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
        filter: &F,
    ) -> Result<Vec<SearchResult>, sqlx::Error>
    where
        F: Fn(&SearchResult) -> bool + Sync,
    {
        self.search_filtered_scoped_for_model(
            tenant_id,
            query_embedding,
            user_id,
            document_ids,
            top_k,
            min_similarity,
            DEFAULT_EMBEDDING_MODEL,
            DEFAULT_MODEL_VERSION,
            filter,
        )
        .await
    }

    /// Dense top-K search scoped to `(tenant_id, user_id)` and strictly filtered by
    /// `(embedding_model, model_version)` so neural ONNX and FNV-1a hash vectors never mix,
    /// excluding superseded document versions by default.
    ///
    /// // FIX: C2 — served by `idx_rag_chunks_model (embedding_model, model_version)` and
    /// // `idx_rag_documents_tenant_user (tenant_id, user_id)`.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database or scoring worker failure.
    ///
    /// # Panics
    /// Never.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_filtered_scoped_for_model<F>(
        &self,
        tenant_id: &str,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
        embedding_model: &str,
        model_version: &str,
        filter: &F,
    ) -> Result<Vec<SearchResult>, sqlx::Error>
    where
        F: Fn(&SearchResult) -> bool + Sync,
    {
        self.search_filtered_scoped_for_model_with_lifecycle(
            tenant_id,
            query_embedding,
            user_id,
            document_ids,
            top_k,
            min_similarity,
            embedding_model,
            model_version,
            false,
            filter,
        )
        .await
    }

    /// Dense top-K search scoped to `(tenant_id, user_id)` and `(embedding_model, model_version)`
    /// with configurable superseded-document lifecycle filtering and `spawn_blocking` cosine scoring.
    ///
    /// // ARCH: ARCHITECTURE.md §3.2 — Excludes superseded documents unless `include_superseded` is
    /// // `true` and offloads `bytes_to_embedding` + `cosine_similarity` scans from Tokio workers.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database failure, invalid lifecycle alias, or worker join error.
    ///
    /// # Panics
    /// Never.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_filtered_scoped_for_model_with_lifecycle<F>(
        &self,
        tenant_id: &str,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
        embedding_model: &str,
        model_version: &str,
        include_superseded: bool,
        filter: &F,
    ) -> Result<Vec<SearchResult>, sqlx::Error>
    where
        F: Fn(&SearchResult) -> bool + Sync,
    {
        let lifecycle_clause = if include_superseded {
            String::new()
        } else {
            let predicate = DocumentLifecycleFilter::active_only_sql_clause("d")
                .map_err(sqlx::Error::Protocol)?;
            format!(" AND {predicate}")
        };

        // Load candidate chunks with their embeddings + document metadata matching active model.
        // FIX: H-3 — Chunk doc_ids in batches of 500 to stay below SQLite bound-parameter ceiling.
        let rows = if let Some(doc_ids) = document_ids {
            if doc_ids.is_empty() {
                return Ok(vec![]);
            }
            let unique_ids = deduplicate_str_refs(doc_ids);
            let mut merged_rows = Vec::new();
            for chunk in unique_ids.chunks(500) {
                let placeholders: Vec<String> =
                    (0..chunk.len()).map(|i| format!("${}", i + 5)).collect();
                let in_clause = placeholders.join(", ");
                let query_str = format!(
                    "SELECT c.id, c.document_id, c.chunk_index, c.content, c.embedding, c.metadata, c.token_count, c.created_at,
                            d.filename, d.domain, c.embedding_model, c.model_version
                     FROM rag_chunks c
                     JOIN rag_documents d ON c.document_id = d.id
                     WHERE d.user_id = $1 AND d.tenant_id = $2
                       AND c.embedding_model = $3 AND c.model_version = $4
                       AND d.id IN ({in_clause}) AND d.status = 'ready' AND c.embedding IS NOT NULL{lifecycle_clause}"
                );
                let mut q = sqlx::query_as::<_, ChunkSearchRow>(&query_str)
                    .bind(user_id)
                    .bind(tenant_id)
                    .bind(embedding_model)
                    .bind(model_version);
                for id in chunk {
                    q = q.bind(*id);
                }
                merged_rows.extend(q.fetch_all(&self.pool).await?);
            }
            merged_rows
        } else {
            let query_str = format!(
                "SELECT c.id, c.document_id, c.chunk_index, c.content, c.embedding, c.metadata, c.token_count, c.created_at,
                        d.filename, d.domain, c.embedding_model, c.model_version
                 FROM rag_chunks c
                 JOIN rag_documents d ON c.document_id = d.id
                 WHERE d.user_id = $1 AND d.tenant_id = $2
                   AND c.embedding_model = $3 AND c.model_version = $4
                   AND d.status = 'ready' AND c.embedding IS NOT NULL{lifecycle_clause}"
            );
            sqlx::query_as::<_, ChunkSearchRow>(&query_str)
                .bind(user_id)
                .bind(tenant_id)
                .bind(embedding_model)
                .bind(model_version)
                .fetch_all(&self.pool)
                .await?
        };

        // ARCH: ARCHITECTURE.md §3.2 — Offload CPU-bound BLOB decoding and cosine scan to spawn_blocking.
        let query_vec = query_embedding.to_vec();
        let scored = tokio::task::spawn_blocking(move || {
            rows.into_iter()
                .filter_map(|row| {
                    let emb_bytes = row.embedding?;
                    let chunk_embedding = bytes_to_embedding(&emb_bytes);
                    let score = cosine_similarity(&query_vec, &chunk_embedding);
                    if score < min_similarity {
                        return None;
                    }

                    let metadata: Option<ChunkMetadata> = row
                        .metadata
                        .as_ref()
                        .and_then(|m| serde_json::from_str(m).ok());

                    Some(SearchResult {
                        chunk: RagChunk {
                            id: row.id,
                            document_id: row.document_id,
                            chunk_index: row.chunk_index,
                            content: row.content,
                            embedding: None, // Don't return embedding in search results
                            metadata,
                            token_count: row.token_count,
                            created_at: row.created_at,
                            embedding_model: row.embedding_model,
                            model_version: row.model_version,
                        },
                        similarity_score: score,
                        document_filename: row.filename,
                        document_domain: row.domain,
                    })
                })
                .collect::<Vec<SearchResult>>()
        })
        .await
        .map_err(|e| sqlx::Error::Protocol(format!("Cosine scoring worker failed: {e}")))?;

        // FIX: D2 — caller filters (e.g. scenario namespace guard) must run before
        // truncation; filtering after top_k let other domains crowd out valid chunks.
        let mut results: Vec<SearchResult> = scored.into_iter().filter(|r| filter(r)).collect();

        // Sort deterministically by similarity descending, then take top_k
        results.sort_by(|a, b| {
            b.similarity_score
                .total_cmp(&a.similarity_score)
                .then_with(|| a.chunk.document_id.cmp(&b.chunk.document_id))
                .then_with(|| a.chunk.chunk_index.cmp(&b.chunk.chunk_index))
        });
        results.truncate(top_k);
        Ok(results)
    }

    /// Retrieve chunks matching query using SQLite FTS5 BM25 lexical search under default tenant.
    pub async fn search_fts(
        &self,
        query_text: &str,
        user_id: &str,
        limit: usize,
    ) -> Result<Vec<SearchResult>, sqlx::Error> {
        self.search_fts_scoped("default", query_text, user_id, None, limit)
            .await
    }

    /// Retrieve chunks matching query using SQLite FTS5 BM25 lexical search scoped to
    /// `(tenant_id, user_id)`, excluding superseded documents.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database failure.
    ///
    /// # Panics
    /// Never.
    pub async fn search_fts_scoped(
        &self,
        tenant_id: &str,
        query_text: &str,
        user_id: &str,
        document_ids: Option<&[String]>,
        limit: usize,
    ) -> Result<Vec<SearchResult>, sqlx::Error> {
        self.search_fts_scoped_with_lifecycle(
            tenant_id,
            query_text,
            user_id,
            document_ids,
            limit,
            false,
        )
        .await
    }

    /// Retrieve chunks matching query using SQLite FTS5 BM25 lexical search scoped to
    /// `(tenant_id, user_id)` with configurable superseded-document lifecycle filtering.
    ///
    /// // ARCH: ARCHITECTURE.md §3.2 — Excludes superseded documents unless `include_superseded` is
    /// // `true`, preserving `(tenant_id, user_id, status = 'ready')` isolation on both branches.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database failure or invalid lifecycle alias.
    ///
    /// # Panics
    /// Never.
    pub async fn search_fts_scoped_with_lifecycle(
        &self,
        tenant_id: &str,
        query_text: &str,
        user_id: &str,
        document_ids: Option<&[String]>,
        limit: usize,
        include_superseded: bool,
    ) -> Result<Vec<SearchResult>, sqlx::Error> {
        if let Some(doc_ids) = document_ids {
            if doc_ids.is_empty() {
                return Ok(vec![]);
            }
        }

        let Some(match_expr) = FtsQueryBuilder::build_bm25_match_expr(query_text) else {
            return Ok(vec![]);
        };
        let lifecycle_clause = if include_superseded {
            String::new()
        } else {
            let active_clause = DocumentLifecycleFilter::active_only_sql_clause("d")
                .map_err(sqlx::Error::Protocol)?;
            format!(" AND {active_clause}")
        };

        let clamped_limit = limit.clamp(1, 200);
        let limit_i64 = i64::try_from(clamped_limit).unwrap_or(200);

        // FIX: H-3 — Chunk doc_ids in batches of 500 and merge by global BM25 score before truncating.
        let rows: Vec<FtsChunkSearchRow> = if let Some(doc_ids) = document_ids {
            let unique_ids = deduplicate_str_refs(doc_ids);
            let mut merged: Vec<FtsChunkSearchRow> = Vec::new();
            for chunk in unique_ids.chunks(500) {
                let placeholders: Vec<String> =
                    (0..chunk.len()).map(|i| format!("${}", i + 5)).collect();
                let in_clause = placeholders.join(", ");
                let query_str = format!(
                    "SELECT c.id, c.document_id, c.chunk_index, c.content, c.metadata, c.token_count, c.created_at,
                            d.filename, d.domain, c.embedding_model, c.model_version,
                            bm25(rag_chunks_fts) AS bm25_score
                     FROM rag_chunks_fts f
                     JOIN rag_chunks c ON f.chunk_id = c.id
                     JOIN rag_documents d ON c.document_id = d.id
                     WHERE d.user_id = $1 AND d.tenant_id = $2 AND d.status = 'ready'{lifecycle_clause}
                       AND d.id IN ({in_clause}) AND rag_chunks_fts MATCH $3
                     ORDER BY bm25(rag_chunks_fts) ASC
                     LIMIT $4"
                );
                let mut q = sqlx::query_as::<_, FtsChunkSearchRow>(&query_str)
                    .bind(user_id)
                    .bind(tenant_id)
                    .bind(&match_expr)
                    .bind(limit_i64);
                for id in chunk {
                    q = q.bind(*id);
                }
                match q.fetch_all(&self.pool).await {
                    Ok(r) => merged.extend(r),
                    Err(e) => {
                        tracing::debug!("FTS5 search skipped or table pending: {}", e);
                        return Ok(vec![]);
                    }
                }
            }
            if unique_ids.len() > 500 {
                merged.sort_by(|a, b| {
                    a.bm25_score
                        .total_cmp(&b.bm25_score)
                        .then_with(|| a.document_id.cmp(&b.document_id))
                        .then_with(|| a.chunk_index.cmp(&b.chunk_index))
                });
                merged.truncate(clamped_limit);
            }
            merged
        } else {
            let query_str = format!(
                "SELECT c.id, c.document_id, c.chunk_index, c.content, c.metadata, c.token_count, c.created_at,
                        d.filename, d.domain, c.embedding_model, c.model_version,
                        bm25(rag_chunks_fts) AS bm25_score
                 FROM rag_chunks_fts f
                 JOIN rag_chunks c ON f.chunk_id = c.id
                 JOIN rag_documents d ON c.document_id = d.id
                 WHERE d.user_id = $1 AND d.tenant_id = $2 AND d.status = 'ready'{lifecycle_clause}
                   AND rag_chunks_fts MATCH $3
                 ORDER BY bm25(rag_chunks_fts) ASC
                 LIMIT $4"
            );

            match sqlx::query_as::<_, FtsChunkSearchRow>(&query_str)
                .bind(user_id)
                .bind(tenant_id)
                .bind(&match_expr)
                .bind(limit_i64)
                .fetch_all(&self.pool)
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    tracing::debug!("FTS5 search skipped or table pending: {}", e);
                    return Ok(vec![]);
                }
            }
        };

        let results = rows
            .into_iter()
            .enumerate()
            .map(|(rank, row)| {
                let metadata: Option<ChunkMetadata> = row
                    .metadata
                    .as_ref()
                    .and_then(|m| serde_json::from_str(m).ok());

                // Normalize rank score into an estimated similarity pseudo-score in [0.5, 0.95]
                let score =
                    (0.95 - (f32::from(u16::try_from(rank).unwrap_or(u16::MAX)) * 0.05)).max(0.50);

                SearchResult {
                    chunk: RagChunk {
                        id: row.id,
                        document_id: row.document_id,
                        chunk_index: row.chunk_index,
                        content: row.content,
                        embedding: None,
                        metadata,
                        token_count: row.token_count,
                        created_at: row.created_at,
                        embedding_model: row.embedding_model,
                        model_version: row.model_version,
                    },
                    similarity_score: score,
                    document_filename: row.filename,
                    document_domain: row.domain,
                }
            })
            .collect();

        Ok(results)
    }

    /// Hybrid search combining Dense Vector Similarity and Sparse BM25 (FTS5) using Reciprocal Rank Fusion (RRF).
    ///
    /// # Invariants
    /// RRF score formula: score = sum_m( 1.0 / (k + rank_m) ) with k = 60.
    pub async fn search_hybrid(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
    ) -> Result<Vec<SearchResult>, sqlx::Error> {
        // Unfiltered: sparse fetch window stays top_k * 2, identical to pre-D2 behaviour.
        self.hybrid_inner(
            query_text,
            query_embedding,
            user_id,
            document_ids,
            top_k,
            min_similarity,
            top_k * 2,
            &|_: &SearchResult| true,
        )
        .await
    }

    /// Hybrid (dense + BM25, RRF) search where `filter` is applied before ranking/truncation.
    ///
    /// The dense side is a full scan, so filtering there is exact. The sparse side has a SQL
    /// `LIMIT`, so it over-fetches `top_k * SPARSE_FILTER_OVERFETCH` rows before filtering;
    /// that side is best-effort for very skewed corpora.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on dense-search database failure.
    #[allow(clippy::too_many_arguments)] // mirrors search_hybrid + filter; a params struct is P2 scope.
    pub async fn search_hybrid_filtered<F>(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
        filter: &F,
    ) -> Result<Vec<SearchResult>, sqlx::Error>
    where
        F: Fn(&SearchResult) -> bool + Sync,
    {
        self.search_hybrid_filtered_scoped(
            "default",
            query_text,
            query_embedding,
            user_id,
            document_ids,
            top_k,
            min_similarity,
            filter,
        )
        .await
    }

    /// Hybrid search scoped to a specific tenant ID using `DEFAULT_EMBEDDING_MODEL`
    /// and `DEFAULT_MODEL_VERSION`.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database failure.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_hybrid_filtered_scoped<F>(
        &self,
        tenant_id: &str,
        query_text: &str,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
        filter: &F,
    ) -> Result<Vec<SearchResult>, sqlx::Error>
    where
        F: Fn(&SearchResult) -> bool + Sync,
    {
        self.search_hybrid_filtered_scoped_for_model(
            tenant_id,
            query_text,
            query_embedding,
            user_id,
            document_ids,
            top_k,
            min_similarity,
            DEFAULT_EMBEDDING_MODEL,
            DEFAULT_MODEL_VERSION,
            filter,
        )
        .await
    }

    /// Hybrid (dense + BM25, RRF) search scoped to `(tenant_id, user_id)` and filtered on the
    /// dense side by `(embedding_model, model_version)`, applying separate `dense_filter` and
    /// `sparse_filter` predicates and excluding superseded documents.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database failure.
    ///
    /// # Panics
    /// Never.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_hybrid_split_filtered_scoped_for_model<FDense, FSparse>(
        &self,
        tenant_id: &str,
        query_text: &str,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
        embedding_model: &str,
        model_version: &str,
        dense_filter: &FDense,
        sparse_filter: &FSparse,
    ) -> Result<Vec<DetailedSearchResult>, sqlx::Error>
    where
        FDense: Fn(&SearchResult) -> bool + Sync,
        FSparse: Fn(&SearchResult) -> bool + Sync,
    {
        self.search_hybrid_split_filtered_scoped_for_model_with_lifecycle(
            tenant_id,
            query_text,
            query_embedding,
            user_id,
            document_ids,
            top_k,
            min_similarity,
            embedding_model,
            model_version,
            false,
            dense_filter,
            sparse_filter,
        )
        .await
    }

    /// Hybrid (dense + BM25, RRF) search scoped to `(tenant_id, user_id)` and filtered on the
    /// dense side by `(embedding_model, model_version)`, with configurable `include_superseded`
    /// lifecycle filtering on both dense and FTS5 channels.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database failure.
    ///
    /// # Panics
    /// Never.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_hybrid_split_filtered_scoped_for_model_with_lifecycle<FDense, FSparse>(
        &self,
        tenant_id: &str,
        query_text: &str,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
        embedding_model: &str,
        model_version: &str,
        include_superseded: bool,
        dense_filter: &FDense,
        sparse_filter: &FSparse,
    ) -> Result<Vec<DetailedSearchResult>, sqlx::Error>
    where
        FDense: Fn(&SearchResult) -> bool + Sync,
        FSparse: Fn(&SearchResult) -> bool + Sync,
    {
        /// Sparse over-fetch multiplier when a filter is active.
        const SPARSE_FILTER_OVERFETCH: usize = 10;
        self.hybrid_inner_scoped_detailed(
            tenant_id,
            query_text,
            query_embedding,
            user_id,
            document_ids,
            top_k,
            min_similarity,
            top_k.saturating_mul(SPARSE_FILTER_OVERFETCH),
            embedding_model,
            model_version,
            include_superseded,
            dense_filter,
            sparse_filter,
        )
        .await
    }

    /// Hybrid (dense + BM25, RRF) search scoped to `(tenant_id, user_id)` and filtered on the
    /// dense side by `(embedding_model, model_version)`.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database failure.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_hybrid_filtered_scoped_for_model<F>(
        &self,
        tenant_id: &str,
        query_text: &str,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
        embedding_model: &str,
        model_version: &str,
        filter: &F,
    ) -> Result<Vec<SearchResult>, sqlx::Error>
    where
        F: Fn(&SearchResult) -> bool + Sync,
    {
        let detailed = self
            .search_hybrid_split_filtered_scoped_for_model(
                tenant_id,
                query_text,
                query_embedding,
                user_id,
                document_ids,
                top_k,
                min_similarity,
                embedding_model,
                model_version,
                filter,
                filter,
            )
            .await?;
        Ok(detailed.into_iter().map(|d| d.result).collect())
    }

    /// Shared RRF implementation for filtered and unfiltered hybrid search.
    #[allow(clippy::too_many_arguments)]
    async fn hybrid_inner<F>(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
        sparse_fetch_limit: usize,
        filter: &F,
    ) -> Result<Vec<SearchResult>, sqlx::Error>
    where
        F: Fn(&SearchResult) -> bool + Sync,
    {
        let detailed = self
            .hybrid_inner_scoped_detailed(
                "default",
                query_text,
                query_embedding,
                user_id,
                document_ids,
                top_k,
                min_similarity,
                sparse_fetch_limit,
                DEFAULT_EMBEDDING_MODEL,
                DEFAULT_MODEL_VERSION,
                false,
                filter,
                filter,
            )
            .await?;
        Ok(detailed.into_iter().map(|d| d.result).collect())
    }

    /// Scoped RRF implementation for tenant-isolated hybrid search with separate dense/sparse
    /// filters, single-document cap relaxation, and calibrated RRF + dense cosine scoring.
    #[allow(clippy::too_many_arguments)]
    async fn hybrid_inner_scoped_detailed<FDense, FSparse>(
        &self,
        tenant_id: &str,
        query_text: &str,
        query_embedding: &[f32],
        user_id: &str,
        document_ids: Option<&[String]>,
        top_k: usize,
        min_similarity: f32,
        sparse_fetch_limit: usize,
        embedding_model: &str,
        model_version: &str,
        include_superseded: bool,
        dense_filter: &FDense,
        sparse_filter: &FSparse,
    ) -> Result<Vec<DetailedSearchResult>, sqlx::Error>
    where
        FDense: Fn(&SearchResult) -> bool + Sync,
        FSparse: Fn(&SearchResult) -> bool + Sync,
    {
        let dense_results = self
            .search_filtered_scoped_for_model_with_lifecycle(
                tenant_id,
                query_embedding,
                user_id,
                document_ids,
                top_k.saturating_mul(2),
                min_similarity,
                embedding_model,
                model_version,
                include_superseded,
                dense_filter,
            )
            .await?;
        // UNVERIFIED/pre-existing: sparse errors are downgraded to "no sparse hits" here and in
        // search_fts (FTS table may be absent on old DBs). Left unchanged in P0; dense errors propagate.
        let sparse_results: Vec<SearchResult> = self
            .search_fts_scoped_with_lifecycle(
                tenant_id,
                query_text,
                user_id,
                document_ids,
                sparse_fetch_limit,
                include_superseded,
            )
            .await
            .unwrap_or_default()
            .into_iter()
            .filter(|r| sparse_filter(r))
            .take(top_k.saturating_mul(2))
            .collect();

        let has_dense_hits = !dense_results.is_empty();
        if sparse_results.is_empty() {
            let distinct_docs: std::collections::HashSet<&str> = dense_results
                .iter()
                .map(|r| r.chunk.document_id.as_str())
                .collect();
            let max_per_doc = resolve_max_per_doc(document_ids, distinct_docs.len(), top_k);
            let detailed_dense: Vec<DetailedSearchResult> = dense_results
                .into_iter()
                .map(|r| {
                    let cos = r.similarity_score;
                    DetailedSearchResult {
                        result: r,
                        semantic_score: Some(cos),
                        in_dense: true,
                        in_sparse: false,
                    }
                })
                .collect();
            return Ok(
                crate::utils::chunker::OryxTextChunker::deduplicate_and_diversify(
                    detailed_dense,
                    top_k,
                    0.78,
                    0.25,
                    max_per_doc,
                    |d| &d.result.chunk.content,
                    |d| &d.result.chunk.document_id,
                    |d| d.result.similarity_score,
                ),
            );
        }

        // ARCH: ARCHITECTURE.md §3.2 — Normalized RRF fusion without `cos.max(rrf_scaled)` distortion.
        let k = crate::utils::math::OryxVectorMath::RRF_SMOOTHING_K;
        let meaningful_terms = extract_meaningful_sparse_guard_terms(query_text);
        let fused =
            HybridRankFuser::fuse_dense_and_sparse_rrf(dense_results, sparse_results, k, |item| {
                !has_dense_hits
                    || passes_sparse_only_quality_guard(
                        &item.chunk.content,
                        item.chunk
                            .metadata
                            .as_ref()
                            .and_then(|m| m.section_title.as_deref()),
                        &meaningful_terms,
                    )
            });

        let distinct_docs: std::collections::HashSet<&str> = fused
            .iter()
            .map(|d| d.result.chunk.document_id.as_str())
            .collect();
        let max_per_doc = resolve_max_per_doc(document_ids, distinct_docs.len(), top_k);
        Ok(
            crate::utils::chunker::OryxTextChunker::deduplicate_and_diversify(
                fused,
                top_k,
                0.78,
                0.25,
                max_per_doc,
                |d| &d.result.chunk.content,
                |d| &d.result.chunk.document_id,
                |d| d.result.similarity_score,
            ),
        )
    }

    // ── Retrieval Logging ──────────────────────────────────────────────────

    /// Log a retrieval event for analytics with redacted query text under default tenant.
    pub async fn log_retrieval(
        &self,
        user_id: &str,
        history_id: Option<&str>,
        query_text: &str,
        chunks_retrieved: i64,
        top_similarity: f32,
        retrieval_time_ms: i64,
    ) -> Result<(), sqlx::Error> {
        self.log_retrieval_scoped(
            "default",
            user_id,
            history_id,
            query_text,
            chunks_retrieved,
            top_similarity,
            retrieval_time_ms,
        )
        .await
    }

    /// Log a retrieval event for analytics scoped to a specific tenant ID.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on insert failure.
    #[allow(clippy::too_many_arguments)]
    pub async fn log_retrieval_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        history_id: Option<&str>,
        query_text: &str,
        chunks_retrieved: i64,
        top_similarity: f32,
        retrieval_time_ms: i64,
    ) -> Result<(), sqlx::Error> {
        let id = Uuid::new_v4().to_string();
        let sanitized_query = redact_query_text(query_text);
        if tenant_id == "default" {
            sqlx::query(
                r#"INSERT INTO rag_retrieval_logs (id, user_id, history_id, query_text, chunks_retrieved, top_similarity_score, retrieval_time_ms, created_at)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8)"#,
            )
            .bind(&id)
            .bind(user_id)
            .bind(history_id)
            .bind(&sanitized_query)
            .bind(chunks_retrieved)
            .bind(top_similarity)
            .bind(retrieval_time_ms)
            .bind(chrono::Utc::now())
            .execute(&self.pool)
            .await?;
        } else {
            sqlx::query(
                r#"INSERT INTO rag_retrieval_logs (id, user_id, history_id, query_text, chunks_retrieved, top_similarity_score, retrieval_time_ms, created_at, tenant_id)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)"#,
            )
            .bind(&id)
            .bind(user_id)
            .bind(history_id)
            .bind(&sanitized_query)
            .bind(chunks_retrieved)
            .bind(top_similarity)
            .bind(retrieval_time_ms)
            .bind(chrono::Utc::now())
            .bind(tenant_id)
            .execute(&self.pool)
            .await?;
        }
        Ok(())
    }
}

static BEARER_JWT_RE: Lazy<Option<Regex>> = Lazy::new(|| {
    Regex::new(
        r"(?i)(?:\bbearer\s+[a-z0-9\-._~+/]+=*|\beyj[a-z0-9_-]{4,}\.[a-z0-9_-]{4,}\.[a-z0-9_-]{4,}\b)",
    )
    .ok()
});
static SECRET_PREFIX_RE: Lazy<Option<Regex>> = Lazy::new(|| {
    Regex::new(r"\b(?:sk-[A-Za-z0-9_-]{6,}|ghp_[A-Za-z0-9]{6,}|AKIA[0-9A-Z]{8,})\b").ok()
});
static EMAIL_RE: Lazy<Option<Regex>> =
    Lazy::new(|| Regex::new(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b").ok());
static SSN_RE: Lazy<Option<Regex>> = Lazy::new(|| Regex::new(r"\b\d{3}-\d{2}-\d{4}\b").ok());
static PHONE_RE: Lazy<Option<Regex>> = Lazy::new(|| {
    Regex::new(r"(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)[\s.-]?|\b\d{3}[\s.-])\d{3}[\s.-]\d{4}\b|\+\d{1,3}[\s.-]?\d{4,5}[\s.-]?\d{4,6}\b").ok()
});

/// Redacts PII and secrets (Bearer/JWT tokens, `sk-`/`ghp_`/`AKIA` keys, emails, SSNs,
/// and phone numbers) and bounds query text for analytics logging to at most 256 characters.
///
/// // FIX: C2 — ensures PII and credentials never persist into `rag_retrieval_logs.query_text`.
///
/// # Panics
/// Never.
pub fn redact_query_text(raw: &str) -> String {
    let mut sanitized = raw.trim().to_string();
    if let Some(re) = BEARER_JWT_RE.as_ref() {
        sanitized = re.replace_all(&sanitized, "[REDACTED_TOKEN]").into_owned();
    }
    if let Some(re) = SECRET_PREFIX_RE.as_ref() {
        sanitized = re.replace_all(&sanitized, "[REDACTED_SECRET]").into_owned();
    }
    if let Some(re) = EMAIL_RE.as_ref() {
        sanitized = re.replace_all(&sanitized, "[REDACTED_EMAIL]").into_owned();
    }
    if let Some(re) = SSN_RE.as_ref() {
        sanitized = re.replace_all(&sanitized, "[REDACTED_SSN]").into_owned();
    }
    if let Some(re) = PHONE_RE.as_ref() {
        sanitized = re.replace_all(&sanitized, "[REDACTED_PHONE]").into_owned();
    }

    if sanitized.chars().count() <= 256 {
        sanitized
    } else {
        let truncated: String = sanitized.chars().take(253).collect();
        format!("{truncated}...")
    }
}

// ── SQLx Row Mapping Types ─────────────────────────────────────────────────

#[derive(sqlx::FromRow)]
struct RagDocumentRow {
    id: String,
    user_id: String,
    filename: String,
    domain: Option<String>,
    content_hash: String,
    page_count: Option<i64>,
    chunk_count: Option<i64>,
    status: String,
    created_at: chrono::DateTime<chrono::Utc>,
    updated_at: chrono::DateTime<chrono::Utc>,
    collection_id: Option<String>,
    effective_date: Option<String>,
    version_label: Option<String>,
    supersedes_document_id: Option<String>,
}

impl From<RagDocumentRow> for RagDocument {
    fn from(row: RagDocumentRow) -> Self {
        Self {
            id: row.id,
            user_id: row.user_id,
            filename: row.filename,
            domain: row.domain,
            content_hash: row.content_hash,
            page_count: row.page_count,
            chunk_count: row.chunk_count,
            status: DocumentStatus::from_str(&row.status),
            created_at: row.created_at,
            updated_at: row.updated_at,
            collection_id: row.collection_id,
            effective_date: row.effective_date,
            version_label: row.version_label,
            supersedes_document_id: row.supersedes_document_id,
        }
    }
}

#[derive(sqlx::FromRow)]
struct RagCollectionRow {
    id: String,
    tenant_id: String,
    user_id: String,
    name: String,
    default_domain: Option<String>,
    created_at: chrono::DateTime<chrono::Utc>,
}

impl From<RagCollectionRow> for RagCollection {
    fn from(row: RagCollectionRow) -> Self {
        Self {
            id: row.id,
            tenant_id: row.tenant_id,
            user_id: row.user_id,
            name: row.name,
            default_domain: row.default_domain,
            created_at: row.created_at,
        }
    }
}

/// Preserves unique document IDs in deterministic first-seen order before chunked `IN (...)` binding.
fn deduplicate_str_refs(ids: &[String]) -> Vec<&str> {
    let mut seen = std::collections::HashSet::with_capacity(ids.len());
    let mut unique = Vec::with_capacity(ids.len());
    for id in ids {
        if seen.insert(id.as_str()) {
            unique.push(id.as_str());
        }
    }
    unique
}

#[derive(sqlx::FromRow)]
struct ChunkSearchRow {
    id: String,
    document_id: String,
    chunk_index: i64,
    content: String,
    embedding: Option<Vec<u8>>,
    metadata: Option<String>,
    token_count: Option<i64>,
    created_at: chrono::DateTime<chrono::Utc>,
    filename: String,
    domain: Option<String>,
    embedding_model: String,
    model_version: String,
}

#[derive(sqlx::FromRow)]
struct FtsChunkSearchRow {
    id: String,
    document_id: String,
    chunk_index: i64,
    content: String,
    metadata: Option<String>,
    token_count: Option<i64>,
    created_at: chrono::DateTime<chrono::Utc>,
    filename: String,
    domain: Option<String>,
    embedding_model: String,
    model_version: String,
    bm25_score: f64,
}

#[derive(sqlx::FromRow)]
struct AdjacentChunkRow {
    id: String,
    document_id: String,
    chunk_index: i64,
    content: String,
    metadata: Option<String>,
    token_count: Option<i64>,
    created_at: chrono::DateTime<chrono::Utc>,
    embedding_model: String,
    model_version: String,
}

#[derive(sqlx::FromRow)]
struct StaleChunkRow {
    chunk_id: String,
    filename: String,
    effective_date: Option<String>,
    content: String,
    metadata: Option<String>,
}

/// Inserts a single `RagChunk` row inside an open SQLite transaction.
async fn insert_chunk_on_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    chunk: &RagChunk,
) -> Result<(), sqlx::Error> {
    let embedding_blob = chunk.embedding.as_ref().map(|e| embedding_to_bytes(e));
    let metadata_json = chunk
        .metadata
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .map_err(|e| sqlx::Error::Protocol(format!("Chunk metadata serialization failed: {e}")))?;

    sqlx::query(
        r#"INSERT INTO rag_chunks (id, document_id, chunk_index, content, embedding, metadata, token_count, created_at, embedding_model, model_version)
           VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)"#,
    )
    .bind(&chunk.id)
    .bind(&chunk.document_id)
    .bind(chunk.chunk_index)
    .bind(&chunk.content)
    .bind(&embedding_blob)
    .bind(&metadata_json)
    .bind(chunk.token_count)
    .bind(chunk.created_at)
    .bind(&chunk.embedding_model)
    .bind(&chunk.model_version)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Maps an [`AdjacentChunkRow`] SQL projection into a [`RagChunk`].
fn adjacent_row_to_chunk(row: AdjacentChunkRow) -> RagChunk {
    let metadata: Option<ChunkMetadata> = row
        .metadata
        .as_ref()
        .and_then(|m| serde_json::from_str(m).ok());
    RagChunk {
        id: row.id,
        document_id: row.document_id,
        chunk_index: row.chunk_index,
        content: row.content,
        embedding: None,
        metadata,
        token_count: row.token_count,
        created_at: row.created_at,
        embedding_model: row.embedding_model,
        model_version: row.model_version,
    }
}

/// Relaxes the per-document diversity cap when searching a single document (`document_ids`
/// length == 1 or distinct candidate documents <= 1) so single-PDF queries use the full `top_k`.
fn resolve_max_per_doc(
    document_ids: Option<&[String]>,
    distinct_doc_count: usize,
    top_k: usize,
) -> Option<usize> {
    if document_ids.is_some_and(|ids| ids.len() == 1) || distinct_doc_count <= 1 {
        None
    } else {
        Some(top_k.div_ceil(2).max(2))
    }
}

/// Extracts meaningful alphanumeric query terms (`len >= 3`, excluding common glue words
/// and generic query meta-words when specific domain terms exist) for gating sparse-only
/// FTS5 candidates when dense matches are already present.
fn extract_meaningful_sparse_guard_terms(query_text: &str) -> Vec<String> {
    let base_terms: Vec<String> =
        crate::utils::text::OryxTextMatcher::tokenize_alphanumeric_words(query_text)
            .into_iter()
            .filter(|w| {
                w.len() >= 3
                    && !matches!(
                        w.as_str(),
                        "the"
                            | "and"
                            | "for"
                            | "with"
                            | "that"
                            | "this"
                            | "from"
                            | "what"
                            | "how"
                            | "when"
                            | "where"
                            | "which"
                            | "are"
                            | "was"
                            | "were"
                            | "not"
                            | "but"
                            | "can"
                            | "will"
                            | "has"
                            | "have"
                            | "into"
                            | "about"
                    )
            })
            .collect();

    let specific_terms: Vec<String> = base_terms
        .iter()
        .filter(|w| !crate::scenario::guards::GENERIC_QUERY_META_WORDS.contains(&w.as_str()))
        .cloned()
        .collect();

    let mut terms = if specific_terms.is_empty() {
        base_terms
    } else {
        specific_terms
    };
    terms.sort();
    terms.dedup();
    terms
}

/// Checks whether a sparse query term matches `content_words` directly, via simple plural/singular,
/// or via concise financial synonym equivalence.
fn sparse_term_matches_words(
    term: &str,
    content_words: &std::collections::HashSet<String>,
) -> bool {
    if content_words.contains(term) {
        return true;
    }
    if term.ends_with('s') && term.len() > 4 && content_words.contains(&term[..term.len() - 1]) {
        return true;
    }
    if !term.ends_with('s') && content_words.contains(&format!("{term}s")) {
        return true;
    }
    let synonyms: &[&str] = match term {
        "revenue" | "revenues" => &[
            "revenue", "revenues", "sales", "turnover", "arr", "mrr", "income",
        ],
        "profit" | "profits" | "earnings" => &[
            "profit", "profits", "ebitda", "margin", "margins", "earnings",
        ],
        "margin" | "margins" => &["margin", "margins", "ebitda", "profit", "gross"],
        "cost" | "costs" | "expense" | "expenses" => &[
            "cost", "costs", "expense", "expenses", "opex", "cogs", "burn",
        ],
        _ => &[],
    };
    synonyms.iter().any(|&syn| content_words.contains(syn))
}

/// Returns `true` when `content` (plus optional `section_title`) matches enough meaningful query
/// terms (`>= min(2, terms.len())`) to justify admitting a sparse-only hit alongside existing
/// dense hits.
fn passes_sparse_only_quality_guard(
    content: &str,
    section_title: Option<&str>,
    meaningful_terms: &[String],
) -> bool {
    if meaningful_terms.is_empty() {
        return false;
    }
    // ARCH: ARCHITECTURE.md §3.2 — Include `section_title` tokens so distant tabular sections
    // (e.g. "Revenue Breakdown" on p.8) pass the sparse guard alongside p.1 prose hits.
    let mut content_words: std::collections::HashSet<String> =
        crate::utils::text::OryxTextMatcher::tokenize_alphanumeric_words(content)
            .into_iter()
            .collect();
    if let Some(sec) = section_title.map(str::trim).filter(|s| !s.is_empty()) {
        content_words.extend(crate::utils::text::OryxTextMatcher::tokenize_alphanumeric_words(sec));
    }
    let required = meaningful_terms.len().min(2);
    let matches = meaningful_terms
        .iter()
        .filter(|t| sparse_term_matches_words(t.as_str(), &content_words))
        .count();
    matches >= required
}

#[cfg(test)]
mod tests {
    use super::*;
    use sqlx::sqlite::SqlitePoolOptions;

    #[test]
    fn test_redact_query_text_scrubs_pii_and_secrets() {
        let raw = "Contact alice.smith@example.com or +1-555-234-5678, SSN 123-45-6789, \
                   Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.sig12345, \
                   keys sk-live_abc123456 ghp_token987654 AKIAIOSFODNN7EXAMPLE";
        let redacted = redact_query_text(raw);
        assert!(!redacted.contains("alice.smith@example.com"));
        assert!(!redacted.contains("555-234-5678"));
        assert!(!redacted.contains("123-45-6789"));
        assert!(!redacted.contains("eyJhbGciOiJIUzI1NiJ9"));
        assert!(!redacted.contains("sk-live_abc123456"));
        assert!(!redacted.contains("ghp_token987654"));
        assert!(!redacted.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(redacted.contains("[REDACTED_EMAIL]"));
        assert!(redacted.contains("[REDACTED_PHONE]"));
        assert!(redacted.contains("[REDACTED_SSN]"));
        assert!(redacted.contains("[REDACTED_TOKEN]"));
        assert!(redacted.contains("[REDACTED_SECRET]"));
        assert!(redacted.chars().count() <= 256);

        // Standalone JWT without Bearer prefix and long input truncation
        let jwt_and_long = format!(
            "Check token eyJhbGciOiJIUzI1NiJ9.eyJ1c2VyIjoiYSJ9.abcd1234 {}",
            "word ".repeat(80)
        );
        let truncated = redact_query_text(&jwt_and_long);
        assert!(!truncated.contains("eyJhbGciOiJIUzI1NiJ9"));
        assert!(truncated.contains("[REDACTED_TOKEN]"));
        assert_eq!(truncated.chars().count(), 256);
        assert!(truncated.ends_with("..."));

        // Preserves benign dates and normal financial queries
        let benign = "Compare 2026-10-15 Q3 revenue $4.2M";
        assert_eq!(redact_query_text(benign), benign);
    }

    #[tokio::test]
    async fn test_model_filtered_search_and_unique_hash_index() {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .expect("memory sqlite");
        sqlx::migrate!("./migrations")
            .run(&pool)
            .await
            .expect("migrations");
        sqlx::query(
            "INSERT INTO users (id, username, password_hash, email) VALUES ('u1', 'u1', 'x', 'u1@test.local')",
        )
        .execute(&pool)
        .await
        .expect("insert user");

        let store = RagStore::new(pool);
        let now = chrono::Utc::now();

        let doc_ready = RagDocument {
            id: "doc_ready".to_string(),
            user_id: "u1".to_string(),
            filename: "a.pdf".to_string(),
            domain: Some("finance".to_string()),
            content_hash: "same_hash".to_string(),
            page_count: Some(1),
            chunk_count: Some(2),
            status: DocumentStatus::Ready,
            created_at: now,
            updated_at: now,
            collection_id: None,
            effective_date: None,
            version_label: None,
            supersedes_document_id: None,
        };
        store
            .insert_document_with_tenant(&doc_ready, "default")
            .await
            .expect("first active doc succeeds");

        // Second non-failed document with same (tenant_id, user_id, content_hash) must fail due to 0018 unique index
        let doc_dup = RagDocument {
            id: "doc_dup".to_string(),
            ..doc_ready.clone()
        };
        assert!(
            store
                .insert_document_with_tenant(&doc_dup, "default")
                .await
                .is_err(),
            "Unique index 0018 must reject concurrent duplicate active hash"
        );

        // Failed document with same hash is still permitted by partial index `WHERE status != 'failed'`
        let doc_failed = RagDocument {
            id: "doc_failed".to_string(),
            status: DocumentStatus::Failed,
            ..doc_ready.clone()
        };
        store
            .insert_document_with_tenant(&doc_failed, "default")
            .await
            .expect("failed record allowed alongside active doc");

        // Insert one neural-tagged chunk and one hash-tagged chunk with identical unit vector
        let unit_vec = vec![1.0_f32 / (EMBEDDING_DIM as f32).sqrt(); EMBEDDING_DIM];
        let chunks = vec![
            RagChunk {
                id: "c_neural".to_string(),
                document_id: "doc_ready".to_string(),
                chunk_index: 0,
                content: "Neural chunk".to_string(),
                embedding: Some(unit_vec.clone()),
                metadata: None,
                token_count: Some(2),
                created_at: now,
                embedding_model: DEFAULT_EMBEDDING_MODEL.to_string(),
                model_version: DEFAULT_MODEL_VERSION.to_string(),
            },
            RagChunk {
                id: "c_hash".to_string(),
                document_id: "doc_ready".to_string(),
                chunk_index: 1,
                content: "Hash chunk".to_string(),
                embedding: Some(unit_vec.clone()),
                metadata: None,
                token_count: Some(2),
                created_at: now,
                embedding_model: HASH_FALLBACK_EMBEDDING_MODEL.to_string(),
                model_version: "1.0".to_string(),
            },
        ];
        store.insert_chunks(&chunks).await.expect("insert chunks");

        let neural_hits = store
            .search_filtered_scoped_for_model(
                "default",
                &unit_vec,
                "u1",
                None,
                10,
                0.1,
                DEFAULT_EMBEDDING_MODEL,
                DEFAULT_MODEL_VERSION,
                &|_| true,
            )
            .await
            .expect("neural search");
        assert_eq!(neural_hits.len(), 1);
        assert_eq!(neural_hits[0].chunk.id, "c_neural");

        let hash_hits = store
            .search_filtered_scoped_for_model(
                "default",
                &unit_vec,
                "u1",
                None,
                10,
                0.1,
                HASH_FALLBACK_EMBEDDING_MODEL,
                "1.0",
                &|_| true,
            )
            .await
            .expect("hash search");
        assert_eq!(hash_hits.len(), 1);
        assert_eq!(hash_hits[0].chunk.id, "c_hash");
    }

    #[tokio::test]
    async fn test_collections_crud_tenant_isolation_and_temporal_metadata() {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .expect("memory sqlite");
        sqlx::migrate!("./migrations")
            .run(&pool)
            .await
            .expect("migrations");
        sqlx::query(
            "INSERT INTO users (id, username, password_hash, email, tenant_id) VALUES
             ('u1', 'u1', 'x', 'u1@t.local', 'tenant_a'),
             ('u2', 'u2', 'x', 'u2@t.local', 'tenant_a'),
             ('u1_b', 'u1_b', 'x', 'u1b@t.local', 'tenant_b')",
        )
        .execute(&pool)
        .await
        .expect("insert users");

        let store = RagStore::new(pool);
        let now = chrono::Utc::now();

        let col_a = store
            .create_collection_scoped(
                "tenant_a",
                "u1",
                "Series A Data Room",
                Some("founder_dataroom"),
            )
            .await
            .expect("create col_a");
        assert_eq!(col_a.name, "Series A Data Room");
        assert_eq!(col_a.default_domain.as_deref(), Some("founder_dataroom"));

        // Duplicate name for same (tenant, user) rejected
        assert!(store
            .create_collection_scoped("tenant_a", "u1", "Series A Data Room", None)
            .await
            .is_err());

        // Same name allowed in another tenant or another user
        let col_b = store
            .create_collection_scoped("tenant_b", "u1_b", "Series A Data Room", None)
            .await
            .expect("create col_b");
        assert_ne!(col_a.id, col_b.id);

        assert_eq!(
            store
                .list_collections_scoped("tenant_a", "u1")
                .await
                .expect("list u1")
                .len(),
            1
        );
        assert!(store
            .list_collections_scoped("tenant_a", "u2")
            .await
            .expect("list u2")
            .is_empty());

        // Insert two documents for (tenant_a, u1)
        for (doc_id, filename) in [("d1", "deck_v1.pdf"), ("d2", "deck_v2.pdf")] {
            store
                .insert_document_with_tenant(
                    &RagDocument {
                        id: doc_id.to_string(),
                        user_id: "u1".to_string(),
                        filename: filename.to_string(),
                        domain: Some("business".to_string()),
                        content_hash: format!("hash_{doc_id}"),
                        page_count: Some(5),
                        chunk_count: Some(5),
                        status: DocumentStatus::Ready,
                        created_at: now,
                        updated_at: now,
                        collection_id: None,
                        effective_date: None,
                        version_label: None,
                        supersedes_document_id: None,
                    },
                    "tenant_a",
                )
                .await
                .expect("insert doc");
        }

        // Cross-tenant metadata update must return Ok(false)
        assert!(!store
            .update_document_metadata_scoped(
                "tenant_b",
                "u1",
                "d2",
                Some(&col_a.id),
                Some("2026-06-01"),
                Some("v2.0"),
                Some("d1"),
            )
            .await
            .expect("cross-tenant update returns false"));

        // Scoped metadata update succeeds and persists bitemporal fields
        assert!(store
            .update_document_metadata_scoped(
                "tenant_a",
                "u1",
                "d2",
                Some(&col_a.id),
                Some("2026-06-01"),
                Some("v2.0"),
                Some("d1"),
            )
            .await
            .expect("scoped metadata update"));

        let d2 = store
            .get_document_scoped("tenant_a", "u1", "d2")
            .await
            .expect("get d2")
            .expect("d2 exists");
        assert_eq!(d2.collection_id.as_deref(), Some(col_a.id.as_str()));
        assert_eq!(d2.effective_date.as_deref(), Some("2026-06-01"));
        assert_eq!(d2.version_label.as_deref(), Some("v2.0"));
        assert_eq!(d2.supersedes_document_id.as_deref(), Some("d1"));

        let col_docs = store
            .list_document_ids_in_collection_scoped("tenant_a", "u1", &col_a.id)
            .await
            .expect("list col docs");
        assert_eq!(col_docs, vec!["d2".to_string()]);
        assert!(store
            .list_document_ids_in_collection_scoped("tenant_b", "u1", &col_a.id)
            .await
            .expect("cross-tenant list empty")
            .is_empty());

        // Cross-tenant delete_collection_scoped returns false and leaves col_a intact
        assert!(!store
            .delete_collection_scoped("tenant_b", "u1", &col_a.id)
            .await
            .expect("cross-tenant delete false"));

        // Deleting collection unassigns d2.collection_id -> NULL atomically
        assert!(store
            .delete_collection_scoped("tenant_a", "u1", &col_a.id)
            .await
            .expect("delete col_a"));
        let d2_after = store
            .get_document_scoped("tenant_a", "u1", "d2")
            .await
            .expect("get d2 after delete")
            .expect("d2 still exists");
        assert_eq!(d2_after.collection_id, None);
        assert_eq!(d2_after.effective_date.as_deref(), Some("2026-06-01"));
    }

    #[tokio::test]
    async fn test_split_hybrid_single_doc_cap_score_calibration_and_lifecycle_counts() {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .expect("memory sqlite");
        sqlx::migrate!("./migrations")
            .run(&pool)
            .await
            .expect("migrations");
        sqlx::query(
            "INSERT INTO users (id, username, password_hash, email, tenant_id) VALUES
             ('u_w', 'u_w', 'x', 'uw@t.local', 't1'),
             ('u_other', 'u_other', 'x', 'uo@t.local', 't2')",
        )
        .execute(&pool)
        .await
        .expect("insert users");

        let store = RagStore::new(pool);
        let now = chrono::Utc::now();

        // Insert d_old (superseded by d_new), d_new (active), d_failed (ignored), and cross-tenant d_t2
        for (id, user, tenant, status, supersedes) in [
            ("d_old", "u_w", "t1", DocumentStatus::Ready, None),
            ("d_new", "u_w", "t1", DocumentStatus::Ready, Some("d_old")),
            ("d_fail", "u_w", "t1", DocumentStatus::Failed, Some("d_new")),
            (
                "d_t2",
                "u_other",
                "t2",
                DocumentStatus::Ready,
                Some("d_new"),
            ),
        ] {
            store
                .insert_document_with_tenant(
                    &RagDocument {
                        id: id.to_string(),
                        user_id: user.to_string(),
                        filename: format!("{id}.pdf"),
                        domain: Some("finance".to_string()),
                        content_hash: format!("hash_{id}"),
                        page_count: Some(5),
                        chunk_count: Some(5),
                        status,
                        created_at: now,
                        updated_at: now,
                        collection_id: None,
                        effective_date: None,
                        version_label: None,
                        supersedes_document_id: supersedes.map(str::to_string),
                    },
                    tenant,
                )
                .await
                .expect("insert doc");
        }

        // Lifecycle counts: d_old is superseded by ready d_new; d_fail and d_t2 do not affect t1/u_w
        assert_eq!(
            store
                .count_document_lifecycle_scoped("t1", "u_w", None)
                .await
                .expect("lifecycle all"),
            (1, 1)
        );
        assert_eq!(
            store
                .count_document_lifecycle_scoped("t1", "u_w", Some(&["d_new".to_string()]))
                .await
                .expect("lifecycle d_new"),
            (1, 0)
        );
        assert_eq!(
            store
                .count_document_lifecycle_scoped("t1", "u_w", Some(&[]))
                .await
                .expect("lifecycle empty"),
            (0, 0)
        );

        // Insert 5 distinct chunks into single document d_new and verify single-doc cap is disabled
        let query_vec = {
            let mut v = vec![0.0_f32; EMBEDDING_DIM];
            v[0] = 1.0;
            v
        };
        let high_cos_vec = {
            let mut v = vec![0.0_f32; EMBEDDING_DIM];
            v[0] = 0.85;
            v[1] = (1.0_f32 - 0.85 * 0.85).sqrt();
            v
        };
        let topics = [
            "Alpha segment recurring subscription revenue expanded 28 percent across North America.",
            "Beta enterprise operating margin reached 24 percent after cloud infrastructure optimization.",
            "Gamma customer retention metrics achieved 118 percent net dollar retention in Q3.",
            "Delta cash flow runway covers 36 months with zero convertible debt covenants.",
            "Epsilon gross margin profile improved 420 basis points from automated support tooling.",
        ];
        let mut chunks = Vec::new();
        for (idx, topic) in topics.iter().enumerate() {
            let idx_i64 = i64::try_from(idx).unwrap_or(0);
            chunks.push(RagChunk {
                id: format!("c_{idx}"),
                document_id: "d_new".to_string(),
                chunk_index: idx_i64,
                content: (*topic).to_string(),
                embedding: Some(high_cos_vec.clone()),
                metadata: Some(ChunkMetadata {
                    page_number: Some(idx_i64 + 1),
                    section_title: Some(format!("Section {idx}")),
                    ..Default::default()
                }),
                token_count: Some(15),
                created_at: now,
                embedding_model: DEFAULT_EMBEDDING_MODEL.to_string(),
                model_version: DEFAULT_MODEL_VERSION.to_string(),
            });
        }
        store.insert_chunks(&chunks).await.expect("insert chunks");

        // Single-doc scope (document_ids len == 1) with top_k = 5 must return all 5 chunks (no 3-chunk cap)
        let doc_scope = vec!["d_new".to_string()];
        let hits = store
            .search_hybrid_split_filtered_scoped_for_model(
                "t1",
                "revenue margin retention runway",
                &query_vec,
                "u_w",
                Some(&doc_scope),
                5,
                0.2,
                DEFAULT_EMBEDDING_MODEL,
                DEFAULT_MODEL_VERSION,
                &|_| true,
                &|_| true,
            )
            .await
            .expect("single doc split hybrid");
        assert_eq!(
            hits.len(),
            5,
            "Single-doc query must relax max_per_doc cap and return all 5 chunks"
        );
        for hit in &hits {
            assert!(hit.in_dense);
            let sem = hit.semantic_score.expect("dense semantic_score present");
            assert!((sem - 0.85).abs() < 1e-3);
            assert!(
                hit.result.similarity_score >= sem - 1e-4,
                "Calibrated similarity_score ({}) must be >= dense cosine ({sem})",
                hit.result.similarity_score
            );
        }

        // Split filter: reject dense channel, allow sparse channel -> in_dense = false, in_sparse = true, semantic_score = None
        let sparse_only = store
            .search_hybrid_split_filtered_scoped_for_model(
                "t1",
                "revenue margin retention",
                &query_vec,
                "u_w",
                Some(&doc_scope),
                3,
                0.2,
                DEFAULT_EMBEDDING_MODEL,
                DEFAULT_MODEL_VERSION,
                &|_| false,
                &|_| true,
            )
            .await
            .expect("sparse-only via split filter");
        assert!(!sparse_only.is_empty());
        assert!(sparse_only
            .iter()
            .all(|h| !h.in_dense && h.in_sparse && h.semantic_score.is_none()));
    }

    #[tokio::test]
    async fn test_lifecycle_excludes_superseded_batch_siblings_atomic_commit_and_fts_metadata() {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .expect("memory sqlite");
        sqlx::migrate!("./migrations")
            .run(&pool)
            .await
            .expect("migrations");
        sqlx::query(
            "INSERT INTO users (id, username, password_hash, email, tenant_id) VALUES
             ('u_tr', 'u_tr', 'x', 'utr@t.local', 't_a'),
             ('u_other', 'u_other', 'x', 'uo@t.local', 't_b')",
        )
        .execute(&pool)
        .await
        .expect("insert users");

        let store = RagStore::new(pool);
        let now = chrono::Utc::now();

        // Old document (superseded) and new document (active)
        for (id, filename, status, supersedes) in [
            ("doc_v1", "msa_2024.pdf", DocumentStatus::Ready, None),
            (
                "doc_v2",
                "msa_2026_addendum.pdf",
                DocumentStatus::Processing,
                Some("doc_v1"),
            ),
        ] {
            store
                .insert_document_with_tenant(
                    &RagDocument {
                        id: id.to_string(),
                        user_id: "u_tr".to_string(),
                        filename: filename.to_string(),
                        domain: Some("legal".to_string()),
                        content_hash: format!("h_{id}"),
                        page_count: None,
                        chunk_count: None,
                        status,
                        created_at: now,
                        updated_at: now,
                        collection_id: None,
                        effective_date: None,
                        version_label: None,
                        supersedes_document_id: supersedes.map(str::to_string),
                    },
                    "t_a",
                )
                .await
                .expect("insert doc");
        }

        let unit_vec = vec![1.0_f32 / (EMBEDDING_DIM as f32).sqrt(); EMBEDDING_DIM];
        store
            .insert_chunks(&[RagChunk {
                id: "v1_c0".to_string(),
                document_id: "doc_v1".to_string(),
                chunk_index: 0,
                content: "AI liability cap is $500k under legacy terms.".to_string(),
                embedding: Some(unit_vec.clone()),
                metadata: Some(ChunkMetadata {
                    page_number: Some(1),
                    section_title: Some("Liability".to_string()),
                    ..Default::default()
                }),
                token_count: Some(9),
                created_at: now,
                embedding_model: DEFAULT_EMBEDDING_MODEL.to_string(),
                model_version: DEFAULT_MODEL_VERSION.to_string(),
            }])
            .await
            .expect("insert v1 chunks");

        // Atomic commit inserts chunks AND flips doc_v2 -> ready
        let v2_chunks = vec![
            RagChunk {
                id: "v2_c0".to_string(),
                document_id: "doc_v2".to_string(),
                chunk_index: 0,
                content: "AI liability cap is $2M under updated enterprise terms.".to_string(),
                embedding: Some(unit_vec.clone()),
                metadata: Some(ChunkMetadata {
                    page_number: Some(1),
                    section_title: Some("Indemnity Schedule".to_string()),
                    ..Default::default()
                }),
                token_count: Some(10),
                created_at: now,
                embedding_model: DEFAULT_EMBEDDING_MODEL.to_string(),
                model_version: DEFAULT_MODEL_VERSION.to_string(),
            },
            RagChunk {
                id: "v2_c1".to_string(),
                document_id: "doc_v2".to_string(),
                chunk_index: 1,
                content: "Proviso: IP indemnity survives for 36 months.".to_string(),
                embedding: Some(unit_vec.clone()),
                metadata: Some(ChunkMetadata {
                    page_number: Some(1),
                    section_title: Some("Indemnity Schedule".to_string()),
                    ..Default::default()
                }),
                token_count: Some(8),
                created_at: now,
                embedding_model: DEFAULT_EMBEDDING_MODEL.to_string(),
                model_version: DEFAULT_MODEL_VERSION.to_string(),
            },
        ];
        store
            .commit_ingested_document_chunks("doc_v2", &v2_chunks, 2, Some("legal"))
            .await
            .expect("atomic commit");

        let v2_doc = store
            .get_document_scoped("t_a", "u_tr", "doc_v2")
            .await
            .expect("get v2")
            .expect("v2 exists");
        assert_eq!(v2_doc.status, DocumentStatus::Ready);
        assert_eq!(v2_doc.chunk_count, Some(2));
        assert_eq!(v2_doc.page_count, Some(2));

        // Atomic commit fails cleanly and rolls back on FK violation
        let bad_chunk = RagChunk {
            id: "bad_c0".to_string(),
            document_id: "nonexistent_doc".to_string(),
            chunk_index: 0,
            content: "orphan".to_string(),
            embedding: None,
            metadata: None,
            token_count: Some(1),
            created_at: now,
            embedding_model: DEFAULT_EMBEDDING_MODEL.to_string(),
            model_version: DEFAULT_MODEL_VERSION.to_string(),
        };
        assert!(store
            .commit_ingested_document_chunks("nonexistent_doc", &[bad_chunk], 1, None)
            .await
            .is_err());

        // Dense default search excludes superseded doc_v1
        let dense_active = store
            .search_filtered_scoped_for_model(
                "t_a",
                &unit_vec,
                "u_tr",
                None,
                10,
                0.1,
                DEFAULT_EMBEDDING_MODEL,
                DEFAULT_MODEL_VERSION,
                &|_| true,
            )
            .await
            .expect("dense active");
        assert!(dense_active.iter().all(|r| r.chunk.document_id == "doc_v2"));
        assert_eq!(dense_active.len(), 2);

        // Lifecycle opt-in includes superseded doc_v1
        let dense_all = store
            .search_filtered_scoped_for_model_with_lifecycle(
                "t_a",
                &unit_vec,
                "u_tr",
                None,
                10,
                0.1,
                DEFAULT_EMBEDDING_MODEL,
                DEFAULT_MODEL_VERSION,
                true,
                &|_| true,
            )
            .await
            .expect("dense with superseded");
        assert_eq!(dense_all.len(), 3);

        // FTS5 searches 2-char acronym "AI", section_title ("Schedule"), and filename ("addendum"),
        // while excluding superseded doc_v1.
        let fts_hits = store
            .search_fts_scoped(
                "t_a",
                "What is the AI Schedule in addendum?",
                "u_tr",
                None,
                10,
            )
            .await
            .expect("fts hits");
        assert!(!fts_hits.is_empty());
        assert!(fts_hits.iter().all(|r| r.chunk.document_id == "doc_v2"));

        // Batched adjacent lookup retrieves doc_v2 index 1 and ignores cross-tenant requests
        let batch = store
            .fetch_adjacent_chunks_batch_scoped(
                "t_a",
                "u_tr",
                &[
                    ("doc_v2".to_string(), vec![1]),
                    ("doc_v1".to_string(), vec![0]),
                ],
            )
            .await
            .expect("batch siblings");
        assert_eq!(batch.len(), 2);
        assert!(store
            .fetch_adjacent_chunks_batch_scoped(
                "t_b",
                "u_other",
                &[("doc_v2".to_string(), vec![0, 1])],
            )
            .await
            .expect("cross tenant empty")
            .is_empty());
    }

    #[tokio::test]
    async fn test_large_doc_id_lists_chunked_cleanly_past_500_limit() {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .expect("memory sqlite");
        sqlx::migrate!("./migrations")
            .run(&pool)
            .await
            .expect("migrations");
        let store = RagStore::new(pool);
        let now = chrono::Utc::now();

        sqlx::query("INSERT INTO users (id, username, password_hash, email, tenant_id) VALUES ('u_big', 'u_big', 'x', 'big@test.local', 't_big')")
            .execute(&store.pool())
            .await
            .expect("insert user");

        // Insert two real documents (one positioned at index 0, one beyond index 550 in the filter list)
        // plus 650 total document IDs in the allowlist so chunking at 500 is exercised across all 3 methods.
        for (doc_id, filename, text) in [
            (
                "big_doc_first",
                "first_policy.pdf",
                "Liability cap is $250,000 for indemnification breaches.",
            ),
            (
                "big_doc_last",
                "last_policy.pdf",
                "Termination notice requires 90 days written notice before renewal.",
            ),
        ] {
            store
                .insert_document_with_tenant(
                    &RagDocument {
                        id: doc_id.to_string(),
                        user_id: "u_big".to_string(),
                        filename: filename.to_string(),
                        domain: Some("legal".to_string()),
                        content_hash: format!("hash_{doc_id}"),
                        page_count: Some(1),
                        chunk_count: Some(1),
                        status: DocumentStatus::Ready,
                        created_at: now,
                        updated_at: now,
                        collection_id: None,
                        effective_date: None,
                        version_label: None,
                        supersedes_document_id: None,
                    },
                    "t_big",
                )
                .await
                .expect("insert doc");

            let mut vec = vec![0.0_f32; EMBEDDING_DIM];
            vec[0] = 1.0;
            store
                .insert_chunks(&[RagChunk {
                    id: format!("chunk_{doc_id}"),
                    document_id: doc_id.to_string(),
                    chunk_index: 0,
                    content: text.to_string(),
                    embedding: Some(vec),
                    metadata: None,
                    token_count: Some(10),
                    created_at: now,
                    embedding_model: DEFAULT_EMBEDDING_MODEL.to_string(),
                    model_version: DEFAULT_MODEL_VERSION.to_string(),
                }])
                .await
                .expect("insert chunk");
        }

        let mut large_doc_ids = vec!["big_doc_first".to_string()];
        for i in 0..648 {
            large_doc_ids.push(format!("missing_doc_{i}"));
        }
        large_doc_ids.push("big_doc_last".to_string());
        assert!(large_doc_ids.len() > 600);

        let (active, superseded) = store
            .count_document_lifecycle_scoped("t_big", "u_big", Some(&large_doc_ids))
            .await
            .expect("chunked lifecycle count");
        assert_eq!(active, 2);
        assert_eq!(superseded, 0);

        let mut query_vec = vec![0.0_f32; EMBEDDING_DIM];
        query_vec[0] = 1.0;
        let dense = store
            .search_filtered_scoped_for_model_with_lifecycle(
                "t_big",
                &query_vec,
                "u_big",
                Some(&large_doc_ids),
                10,
                0.5,
                DEFAULT_EMBEDDING_MODEL,
                DEFAULT_MODEL_VERSION,
                false,
                &|_| true,
            )
            .await
            .expect("chunked dense search");
        assert_eq!(dense.len(), 2);

        let fts = store
            .search_fts_scoped(
                "t_big",
                "Termination notice renewal",
                "u_big",
                Some(&large_doc_ids),
                10,
            )
            .await
            .expect("chunked fts search");
        assert_eq!(fts.len(), 1);
        assert_eq!(fts[0].chunk.document_id, "big_doc_last");
    }

    #[tokio::test]
    async fn test_include_superseded_returns_both_versions_across_dense_and_fts_scoped(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await?;
        sqlx::migrate!("./migrations").run(&pool).await?;
        let store = RagStore::new(pool);
        let now = chrono::Utc::now();

        sqlx::query(
            "INSERT INTO users (id, username, password_hash, email, tenant_id) VALUES ('u_diff', 'u_diff', 'x', 'diff@t.local', 't_diff'), ('u_other', 'u_other', 'x', 'other@t.local', 't_diff')",
        )
        .execute(&store.pool())
        .await?;

        let mut vec_unit = vec![0.0_f32; EMBEDDING_DIM];
        vec_unit[0] = 1.0;

        for (doc_id, uid, tid, filename, superseding) in [
            ("doc_v1", "u_diff", "t_diff", "msa_v1.pdf", None::<&str>),
            ("doc_v2", "u_diff", "t_diff", "msa_v2.pdf", Some("doc_v1")),
            (
                "doc_other_tenant",
                "u_diff",
                "t_other",
                "msa_other_tenant.pdf",
                None,
            ),
            (
                "doc_other_user",
                "u_other",
                "t_diff",
                "msa_other_user.pdf",
                None,
            ),
        ] {
            let doc = RagDocument {
                id: doc_id.to_string(),
                user_id: uid.to_string(),
                filename: filename.to_string(),
                domain: Some("legal_docs".to_string()),
                content_hash: format!("h_{doc_id}"),
                page_count: Some(1),
                chunk_count: Some(1),
                status: DocumentStatus::Ready,
                created_at: now,
                updated_at: now,
                collection_id: None,
                effective_date: None,
                version_label: None,
                supersedes_document_id: superseding.map(str::to_string),
            };
            store.insert_document_with_tenant(&doc, tid).await?;
            let content = match doc_id {
                "doc_v1" => "Liability cap in Master Services Agreement v1 is $2M.",
                "doc_v2" => "Liability cap in Master Services Agreement v2 is $5M.",
                _ => "Liability cap in cross-tenant Master Services Agreement is $99M.",
            };
            store
                .insert_chunks(&[RagChunk {
                    id: format!("c_{doc_id}"),
                    document_id: doc_id.to_string(),
                    chunk_index: 0,
                    content: content.to_string(),
                    embedding: Some(vec_unit.clone()),
                    metadata: Some(ChunkMetadata {
                        page_number: Some(1),
                        section_title: Some("Liability".to_string()),
                        source_reliability: Some(SourceReliability::Primary),
                        verification_status: Some(VerificationStatus::Verified),
                        ..Default::default()
                    }),
                    token_count: Some(12),
                    created_at: now,
                    embedding_model: DEFAULT_EMBEDDING_MODEL.to_string(),
                    model_version: DEFAULT_MODEL_VERSION.to_string(),
                }])
                .await?;
        }

        // Default (include_superseded = false): returns only active v2 on both dense and FTS5
        let active_only = store
            .search_hybrid_split_filtered_scoped_for_model_with_lifecycle(
                "t_diff",
                "Liability cap Master Services Agreement",
                &vec_unit,
                "u_diff",
                None,
                10,
                0.2,
                DEFAULT_EMBEDDING_MODEL,
                DEFAULT_MODEL_VERSION,
                false,
                &|_| true,
                &|_| true,
            )
            .await?;
        assert_eq!(active_only.len(), 1);
        assert_eq!(active_only[0].result.chunk.document_id, "doc_v2");

        // Version-diff mode (include_superseded = true): returns both v1 and v2, still scoped strictly
        let with_superseded_hybrid = store
            .search_hybrid_split_filtered_scoped_for_model_with_lifecycle(
                "t_diff",
                "Liability cap Master Services Agreement",
                &vec_unit,
                "u_diff",
                None,
                10,
                0.2,
                DEFAULT_EMBEDDING_MODEL,
                DEFAULT_MODEL_VERSION,
                true,
                &|_| true,
                &|_| true,
            )
            .await?;
        let hybrid_ids: Vec<&str> = with_superseded_hybrid
            .iter()
            .map(|d| d.result.chunk.document_id.as_str())
            .collect();
        assert_eq!(hybrid_ids.len(), 2);
        assert!(hybrid_ids.contains(&"doc_v1"));
        assert!(hybrid_ids.contains(&"doc_v2"));
        assert!(!hybrid_ids.contains(&"doc_other_tenant"));
        assert!(!hybrid_ids.contains(&"doc_other_user"));

        let fts_with_superseded = store
            .search_fts_scoped_with_lifecycle(
                "t_diff",
                "Liability cap Master Services Agreement",
                "u_diff",
                None,
                10,
                true,
            )
            .await?;
        let fts_ids: Vec<&str> = fts_with_superseded
            .iter()
            .map(|r| r.chunk.document_id.as_str())
            .collect();
        assert_eq!(fts_ids.len(), 2);
        assert!(fts_ids.contains(&"doc_v1"));
        assert!(fts_ids.contains(&"doc_v2"));
        Ok(())
    }
}
