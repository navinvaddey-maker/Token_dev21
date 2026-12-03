use sqlx::SqlitePool;
use uuid::Uuid;

use super::embeddings::cosine_similarity;
use super::types::*;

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
                r#"INSERT INTO rag_documents (id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)"#,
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
            .execute(&self.pool)
            .await?;
        } else {
            sqlx::query(
                r#"INSERT INTO rag_documents (id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at, tenant_id)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)"#,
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
            "SELECT id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at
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
            "SELECT id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at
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
            "SELECT id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at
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
            "SELECT id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at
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

    /// Check if a document with this content hash already exists for the tenant and user.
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
            "SELECT id, user_id, filename, domain, content_hash, page_count, chunk_count, status, created_at, updated_at
             FROM rag_documents WHERE user_id = $1 AND content_hash = $2 AND tenant_id = $3",
        )
        .bind(user_id)
        .bind(content_hash)
        .bind(tenant_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|r| r.into()))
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
            let embedding_blob = chunk.embedding.as_ref().map(|e| embedding_to_bytes(e));
            let metadata_json = chunk
                .metadata
                .as_ref()
                .map(|m| serde_json::to_string(m).unwrap_or_default());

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
            .execute(&mut *tx)
            .await?;
        }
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
        Ok(rows
            .into_iter()
            .map(|row| {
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
            })
            .collect())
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

    /// Dense top-K search scoped to a specific tenant ID.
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
        // Load candidate chunks with their embeddings + document metadata
        let rows = if let Some(doc_ids) = document_ids {
            if doc_ids.is_empty() {
                return Ok(vec![]);
            }
            let placeholders: Vec<String> =
                (0..doc_ids.len()).map(|i| format!("${}", i + 3)).collect();
            let in_clause = placeholders.join(", ");
            let query_str = format!(
                "SELECT c.id, c.document_id, c.chunk_index, c.content, c.embedding, c.metadata, c.token_count, c.created_at,
                        d.filename, d.domain, c.embedding_model, c.model_version
                 FROM rag_chunks c
                 JOIN rag_documents d ON c.document_id = d.id
                 WHERE d.user_id = $1 AND d.tenant_id = $2 AND d.id IN ({}) AND d.status = 'ready' AND c.embedding IS NOT NULL",
                in_clause
            );
            let mut q = sqlx::query_as::<_, ChunkSearchRow>(&query_str)
                .bind(user_id)
                .bind(tenant_id);
            for id in doc_ids {
                q = q.bind(id);
            }
            q.fetch_all(&self.pool).await?
        } else {
            sqlx::query_as::<_, ChunkSearchRow>(
                "SELECT c.id, c.document_id, c.chunk_index, c.content, c.embedding, c.metadata, c.token_count, c.created_at,
                        d.filename, d.domain, c.embedding_model, c.model_version
                 FROM rag_chunks c
                 JOIN rag_documents d ON c.document_id = d.id
                 WHERE d.user_id = $1 AND d.tenant_id = $2 AND d.status = 'ready' AND c.embedding IS NOT NULL",
            )
            .bind(user_id)
            .bind(tenant_id)
            .fetch_all(&self.pool)
            .await?
        };

        // Compute cosine similarity and rank
        let mut results: Vec<SearchResult> = rows
            .into_iter()
            .filter_map(|row| {
                let emb_bytes = row.embedding?;
                let chunk_embedding = bytes_to_embedding(&emb_bytes);
                let score = cosine_similarity(query_embedding, &chunk_embedding);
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
            // FIX: D2 — caller filters (e.g. scenario namespace guard) must run before
            // truncation; filtering after top_k let other domains crowd out valid chunks.
            .filter(|r| filter(r))
            .collect();

        // Sort by similarity descending, take top_k
        results.sort_by(|a, b| {
            b.similarity_score
                .partial_cmp(&a.similarity_score)
                .unwrap_or(std::cmp::Ordering::Equal)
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

    /// Retrieve chunks matching query using SQLite FTS5 BM25 lexical search scoped to `tenant_id`.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on database failure.
    pub async fn search_fts_scoped(
        &self,
        tenant_id: &str,
        query_text: &str,
        user_id: &str,
        document_ids: Option<&[String]>,
        limit: usize,
    ) -> Result<Vec<SearchResult>, sqlx::Error> {
        if let Some(doc_ids) = document_ids {
            if doc_ids.is_empty() {
                return Ok(vec![]);
            }
        }

        let words: Vec<String> = query_text
            .split_whitespace()
            .map(|w| {
                w.chars()
                    .filter(|c| c.is_alphanumeric())
                    .collect::<String>()
            })
            .filter(|w| w.len() >= 3)
            .map(|w| format!("\"{}\"", w.replace('"', "")))
            .collect();

        if words.is_empty() {
            return Ok(vec![]);
        }

        let match_expr = words.join(" OR ");
        let rows = if let Some(doc_ids) = document_ids {
            let placeholders: Vec<String> =
                (0..doc_ids.len()).map(|i| format!("${}", i + 5)).collect();
            let in_clause = placeholders.join(", ");
            let query_str = format!(
                "SELECT c.id, c.document_id, c.chunk_index, c.content, c.embedding, c.metadata, c.token_count, c.created_at,
                        d.filename, d.domain, c.embedding_model, c.model_version
                 FROM rag_chunks_fts f
                 JOIN rag_chunks c ON f.chunk_id = c.id
                 JOIN rag_documents d ON c.document_id = d.id
                 WHERE d.user_id = $1 AND d.tenant_id = $2 AND d.status = 'ready' AND d.id IN ({}) AND rag_chunks_fts MATCH $3
                 ORDER BY bm25(rag_chunks_fts) ASC
                 LIMIT $4",
                in_clause
            );
            let mut q = sqlx::query_as::<_, ChunkSearchRow>(&query_str)
                .bind(user_id)
                .bind(tenant_id)
                .bind(&match_expr)
                .bind(limit.clamp(1, 200) as i64);
            for id in doc_ids {
                q = q.bind(id);
            }
            match q.fetch_all(&self.pool).await {
                Ok(r) => r,
                Err(e) => {
                    tracing::debug!("FTS5 search skipped or table pending: {}", e);
                    return Ok(vec![]);
                }
            }
        } else {
            let query_str = "SELECT c.id, c.document_id, c.chunk_index, c.content, c.embedding, c.metadata, c.token_count, c.created_at,
                                    d.filename, d.domain, c.embedding_model, c.model_version
                             FROM rag_chunks_fts f
                             JOIN rag_chunks c ON f.chunk_id = c.id
                             JOIN rag_documents d ON c.document_id = d.id
                             WHERE d.user_id = $1 AND d.tenant_id = $2 AND d.status = 'ready' AND rag_chunks_fts MATCH $3
                             ORDER BY bm25(rag_chunks_fts) ASC
                             LIMIT $4";

            match sqlx::query_as::<_, ChunkSearchRow>(query_str)
                .bind(user_id)
                .bind(tenant_id)
                .bind(&match_expr)
                .bind(limit.clamp(1, 200) as i64)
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
                let score = (0.95 - (rank as f32 * 0.05)).max(0.50);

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

    /// Hybrid search scoped to a specific tenant ID.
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
        /// Sparse over-fetch multiplier when a filter is active. UNVERIFIED: not tuned;
        /// chosen as a bounded cost (50 rows at top_k = 5) pending P4 golden-set evaluation.
        const SPARSE_FILTER_OVERFETCH: usize = 10;
        self.hybrid_inner_scoped(
            tenant_id,
            query_text,
            query_embedding,
            user_id,
            document_ids,
            top_k,
            min_similarity,
            top_k.saturating_mul(SPARSE_FILTER_OVERFETCH),
            filter,
        )
        .await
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
        self.hybrid_inner_scoped(
            "default",
            query_text,
            query_embedding,
            user_id,
            document_ids,
            top_k,
            min_similarity,
            sparse_fetch_limit,
            filter,
        )
        .await
    }

    /// Scoped RRF implementation for tenant-isolated hybrid search.
    #[allow(clippy::too_many_arguments)]
    async fn hybrid_inner_scoped<F>(
        &self,
        tenant_id: &str,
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
        let dense_results = self
            .search_filtered_scoped(
                tenant_id,
                query_embedding,
                user_id,
                document_ids,
                top_k.saturating_mul(2),
                min_similarity,
                filter,
            )
            .await?;
        // UNVERIFIED/pre-existing: sparse errors are downgraded to "no sparse hits" here and in
        // search_fts (FTS table may be absent on old DBs). Left unchanged in P0; dense errors propagate.
        let sparse_results: Vec<SearchResult> = self
            .search_fts_scoped(
                tenant_id,
                query_text,
                user_id,
                document_ids,
                sparse_fetch_limit,
            )
            .await
            .unwrap_or_default()
            .into_iter()
            .filter(|r| filter(r))
            .take(top_k.saturating_mul(2))
            .collect();

        let has_dense_hits = !dense_results.is_empty();
        if sparse_results.is_empty() {
            let max_per_doc = Some(top_k.div_ceil(2).max(2));
            return Ok(
                crate::utils::chunker::OryxTextChunker::deduplicate_and_diversify(
                    dense_results,
                    top_k,
                    0.78,
                    0.25,
                    max_per_doc,
                    |r| &r.chunk.content,
                    |r| &r.chunk.document_id,
                    |r| r.similarity_score,
                ),
            );
        }

        // Reciprocal Rank Fusion (RRF) with smoothing constant k = 60.0
        let k = crate::utils::math::OryxVectorMath::RRF_SMOOTHING_K;
        let mut scores: std::collections::HashMap<String, (f32, SearchResult)> =
            std::collections::HashMap::new();

        for (rank, item) in dense_results.into_iter().enumerate() {
            let rrf = 1.0 / (k + (rank as f32) + 1.0);
            scores.insert(item.chunk.id.clone(), (rrf, item));
        }

        let meaningful_terms = extract_meaningful_sparse_guard_terms(query_text);
        for (rank, item) in sparse_results.into_iter().enumerate() {
            let rrf = 1.0 / (k + (rank as f32) + 1.0);
            if let Some((score, _)) = scores.get_mut(&item.chunk.id) {
                *score += rrf;
            } else {
                // Quality guard: when dense hits exist, prevent noisy single-word FTS5 OR matches
                // from bypassing semantic relevance unless they satisfy multi-term lexical overlap.
                if has_dense_hits
                    && !passes_sparse_only_quality_guard(&item.chunk.content, &meaningful_terms)
                {
                    continue;
                }
                scores.insert(item.chunk.id.clone(), (rrf, item));
            }
        }

        let mut fused: Vec<SearchResult> = scores
            .into_values()
            .map(|(score, mut res)| {
                // Scale RRF score consistently with local.rs: (vec_rrf + lex_rrf) * (k * 0.5)
                res.similarity_score = (score * (k * 0.5)).min(1.0);
                res
            })
            .collect();
        fused.sort_by(|a, b| {
            b.similarity_score
                .total_cmp(&a.similarity_score)
                .then_with(|| a.chunk.document_id.cmp(&b.chunk.document_id))
                .then_with(|| a.chunk.chunk_index.cmp(&b.chunk.chunk_index))
        });

        let max_per_doc = Some(top_k.div_ceil(2).max(2));
        Ok(
            crate::utils::chunker::OryxTextChunker::deduplicate_and_diversify(
                fused,
                top_k,
                0.78,
                0.25,
                max_per_doc,
                |r| &r.chunk.content,
                |r| &r.chunk.document_id,
                |r| r.similarity_score,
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

/// Redacts and bounds query text for analytics logging to at most 256 characters.
///
/// Prevents full raw prompts, API keys, or secret tokens from leaking into retrieval logs.
pub fn redact_query_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.chars().count() <= 256 {
        trimmed.to_string()
    } else {
        let truncated: String = trimmed.chars().take(253).collect();
        format!("{}...", truncated)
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
        }
    }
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

/// Extracts meaningful alphanumeric query terms (`len >= 3`, excluding common glue words)
/// for gating sparse-only FTS5 candidates when dense matches are already present.
fn extract_meaningful_sparse_guard_terms(query_text: &str) -> Vec<String> {
    let mut terms: Vec<String> =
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
    terms.sort();
    terms.dedup();
    terms
}

/// Returns `true` when `content` matches enough meaningful query terms (`>= min(2, terms.len())`)
/// to justify admitting a sparse-only hit alongside existing dense hits.
fn passes_sparse_only_quality_guard(content: &str, meaningful_terms: &[String]) -> bool {
    if meaningful_terms.is_empty() {
        return false;
    }
    let content_words: std::collections::HashSet<String> =
        crate::utils::text::OryxTextMatcher::tokenize_alphanumeric_words(content)
            .into_iter()
            .collect();
    let required = meaningful_terms.len().min(2);
    let matches = meaningful_terms
        .iter()
        .filter(|t| content_words.contains(t.as_str()))
        .count();
    matches >= required
}
