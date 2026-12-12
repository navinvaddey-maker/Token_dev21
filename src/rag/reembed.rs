//! Tenant-scoped chunk re-embedding backfill for model upgrades (`fnv1a-hash-384` / `MiniLM` → `BGE`).
//!
//! // ARCH: ARCHITECTURE.md §3.2, §8 — Upgrades stale chunk vectors asynchronously in bounded
//! // `spawn_blocking` batches while enforcing strict `(tenant_id, user_id)` isolation and short
//! // write-only SQLite transactions.

use crate::utils::chunker::OryxTextChunker;

use super::embeddings::EmbeddingEngine;
use super::store::{ChunkEmbeddingUpdate, RagStore, StaleChunkRecord};

/// Typed errors returned by [`DocumentReembedder::reembed_stale_chunks_scoped`].
#[derive(Debug, thiserror::Error)]
pub enum ReembedError {
    /// Active engine is running on FNV-1a hash fallback; aborting so neural/stale vectors are never overwritten.
    #[error(
        "neural embedding model unavailable; refusing to overwrite vectors with hash fallback"
    )]
    NeuralModelUnavailable,
    /// ONNX inference failed mid-batch and silently fell back to hash vectors.
    #[error(
        "runtime embedding fallback detected (expected {expected}, got {actual}); aborting batch"
    )]
    RuntimeModelFallback {
        /// Expected active neural embedding model identifier.
        expected: String,
        /// Actual embedding model identifier returned by the batch worker.
        actual: String,
    },
    /// Blocking worker thread panicked or was cancelled.
    #[error("worker thread join error: {0}")]
    WorkerJoin(String),
    /// Underlying SQLite read or write error.
    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),
}

/// Summary report returned after a scoped re-embedding pass.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ReembedReport {
    /// Total stale ready chunks scanned for `(tenant_id, user_id)`.
    pub chunks_scanned: usize,
    /// Total chunks atomically updated with new vectors and model metadata.
    pub chunks_updated: usize,
    /// Active target embedding model identifier.
    pub target_model: String,
    /// Active target embedding model version.
    pub target_version: String,
    /// `true` when the scan reached the 10,000-chunk per-pass ceiling and additional stale chunks may remain.
    pub truncated: bool,
}

/// Stateless tenant-scoped re-embedding orchestrator for migrating stale chunk vectors to the active model.
///
/// // ARCH: ARCHITECTURE.md §3.2, §8 — Offloads CPU-bound ONNX inference to `spawn_blocking`
/// // and commits each bounded batch atomically via [`RagStore::update_chunk_embeddings_batch`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DocumentReembedder;

impl DocumentReembedder {
    /// Re-embeds ready chunks belonging to `(tenant_id, user_id)` whose
    /// `(embedding_model, model_version)` differs from the active neural model on `engine`.
    ///
    /// Processes up to 10,000 chunks per call in bounded batches (`batch_size.clamp(1, 64)`) inside
    /// `tokio::task::spawn_blocking` using [`OryxTextChunker::format_contextual_embedding_text`]
    /// and commits each batch atomically via [`RagStore::update_chunk_embeddings_batch`].
    ///
    /// # Arguments
    /// * `store` - Backing [`RagStore`] instance.
    /// * `engine` - Active [`EmbeddingEngine`] handle.
    /// * `tenant_id` - Owning tenant identifier.
    /// * `user_id` - Owning user identifier.
    /// * `batch_size` - Requested batch size (clamped to `1..=64`).
    ///
    /// # Errors
    /// Returns [`ReembedError::NeuralModelUnavailable`] if `!engine.is_neural()`,
    /// [`ReembedError::RuntimeModelFallback`] if a runtime ONNX error falls back to hash vectors,
    /// [`ReembedError::WorkerJoin`] if the `spawn_blocking` worker task panics/cancels, or
    /// [`ReembedError::Database`] if `tenant_id`/`user_id` is blank or SQLite read/write fails.
    ///
    /// # Panics
    /// Never.
    pub async fn reembed_stale_chunks_scoped(
        store: &RagStore,
        engine: EmbeddingEngine,
        tenant_id: &str,
        user_id: &str,
        batch_size: usize,
    ) -> Result<ReembedReport, ReembedError> {
        Self::reembed_stale_chunks_scoped_with_neural_check(
            store,
            engine,
            engine.is_neural(),
            tenant_id,
            user_id,
            batch_size,
        )
        .await
    }

    /// Internal testable core allowing deterministic verification of neural-unavailable refusal.
    async fn reembed_stale_chunks_scoped_with_neural_check(
        store: &RagStore,
        engine: EmbeddingEngine,
        is_neural: bool,
        tenant_id: &str,
        user_id: &str,
        batch_size: usize,
    ) -> Result<ReembedReport, ReembedError> {
        const MAX_CHUNKS_PER_PASS: usize = 10_000;

        // FIX: H-1 — Refuse to overwrite existing vectors with FNV-1a hash fallback.
        if !is_neural {
            return Err(ReembedError::NeuralModelUnavailable);
        }

        let clean_tenant = tenant_id.trim();
        let clean_user = user_id.trim();
        if clean_tenant.is_empty() || clean_user.is_empty() {
            return Err(ReembedError::Database(sqlx::Error::Protocol(
                "Validation: tenant_id and user_id must not be empty".to_string(),
            )));
        }

        let target_model = engine.active_model_name();
        let target_version = engine.active_model_version();
        let clamped_batch = batch_size.clamp(1, 64);

        let stale = store
            .fetch_stale_model_chunks_scoped(
                clean_tenant,
                clean_user,
                target_model,
                target_version,
                MAX_CHUNKS_PER_PASS,
            )
            .await?;

        let chunks_scanned = stale.len();
        let truncated = chunks_scanned >= MAX_CHUNKS_PER_PASS;
        if stale.is_empty() {
            return Ok(ReembedReport {
                chunks_scanned: 0,
                chunks_updated: 0,
                target_model: target_model.to_string(),
                target_version: target_version.to_string(),
                truncated: false,
            });
        }

        let mut chunks_updated = 0usize;
        for batch in stale.chunks(clamped_batch) {
            let batch_owned: Vec<StaleChunkRecord> = batch.to_vec();
            let expected_model = target_model.to_string();
            let updates = tokio::task::spawn_blocking(move || {
                let contextual_texts: Vec<String> = batch_owned
                    .iter()
                    .map(|rec| {
                        let meta = rec.metadata.as_ref();
                        OryxTextChunker::format_contextual_embedding_text(
                            &rec.filename,
                            meta.and_then(|m| m.section_title.as_deref()),
                            meta.and_then(|m| m.page_number),
                            rec.effective_date.as_deref(),
                            &rec.content,
                        )
                    })
                    .collect();
                let text_refs: Vec<&str> = contextual_texts.iter().map(String::as_str).collect();
                let (vectors, actual_model, actual_version) =
                    engine.embed_batch_with_model(&text_refs);

                if actual_model != expected_model {
                    return Err(ReembedError::RuntimeModelFallback {
                        expected: expected_model,
                        actual: actual_model.to_string(),
                    });
                }

                Ok(batch_owned
                    .into_iter()
                    .zip(vectors)
                    .map(|(rec, embedding)| ChunkEmbeddingUpdate {
                        chunk_id: rec.chunk_id,
                        embedding,
                        embedding_model: actual_model.to_string(),
                        model_version: actual_version.to_string(),
                    })
                    .collect::<Vec<_>>())
            })
            .await
            .map_err(|e| ReembedError::WorkerJoin(e.to_string()))??;

            let batch_count = store
                .update_chunk_embeddings_batch(clean_tenant, clean_user, &updates)
                .await?;
            chunks_updated += batch_count;
        }

        Ok(ReembedReport {
            chunks_scanned,
            chunks_updated,
            target_model: target_model.to_string(),
            target_version: target_version.to_string(),
            truncated,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::types::{
        bytes_to_embedding, ChunkMetadata, DocumentStatus, RagChunk, RagDocument, EMBEDDING_DIM,
        HASH_FALLBACK_EMBEDDING_MODEL,
    };
    use sqlx::sqlite::SqlitePoolOptions;

    async fn setup_reembed_db() -> RagStore {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .expect("connect in-memory sqlite");
        sqlx::migrate!("./migrations")
            .run(&pool)
            .await
            .expect("run migrations");
        sqlx::query(
            "INSERT INTO users (id, username, password_hash, email, tenant_id) VALUES
             ('user_a', 'user_a', 'x', 'a@test.local', 'tenant_a'),
             ('user_b', 'user_b', 'x', 'b@test.local', 'tenant_b')",
        )
        .execute(&pool)
        .await
        .expect("seed users");
        RagStore::new(pool)
    }

    #[tokio::test]
    async fn reembed_stale_chunks_scoped_updates_only_target_tenant() {
        let store = setup_reembed_db().await;
        let engine = EmbeddingEngine::new();
        let active_model = engine.active_model_name().to_string();
        let active_version = engine.active_model_version().to_string();
        let now = chrono::Utc::now();

        for (doc_id, tenant_id, user_id, filename) in [
            ("doc_a", "tenant_a", "user_a", "msa_tenant_a.pdf"),
            ("doc_b", "tenant_b", "user_b", "msa_tenant_b.pdf"),
        ] {
            store
                .insert_document_with_tenant(
                    &RagDocument {
                        id: doc_id.to_string(),
                        user_id: user_id.to_string(),
                        filename: filename.to_string(),
                        domain: Some("legal".to_string()),
                        content_hash: format!("hash_{doc_id}"),
                        page_count: Some(1),
                        chunk_count: Some(2),
                        status: DocumentStatus::Ready,
                        created_at: now,
                        updated_at: now,
                        collection_id: None,
                        effective_date: Some("2026-01-15".to_string()),
                        version_label: None,
                        supersedes_document_id: None,
                    },
                    tenant_id,
                )
                .await
                .expect("insert doc");
        }

        let stale_vec = vec![0.25_f32; EMBEDDING_DIM];
        let current_vec = engine.embed("Already active chunk");
        store
            .insert_chunks(&[
                RagChunk {
                    id: "a_stale_1".to_string(),
                    document_id: "doc_a".to_string(),
                    chunk_index: 0,
                    content: "Liability cap is limited to twelve months of fees.".to_string(),
                    embedding: Some(stale_vec.clone()),
                    metadata: Some(ChunkMetadata {
                        page_number: Some(2),
                        section_title: Some("Limitation of Liability".to_string()),
                        ..Default::default()
                    }),
                    token_count: Some(10),
                    created_at: now,
                    embedding_model: HASH_FALLBACK_EMBEDDING_MODEL.to_string(),
                    model_version: "1.0".to_string(),
                },
                RagChunk {
                    id: "a_stale_2".to_string(),
                    document_id: "doc_a".to_string(),
                    chunk_index: 1,
                    content: "Termination requires sixty days prior written notice.".to_string(),
                    embedding: Some(stale_vec.clone()),
                    metadata: Some(ChunkMetadata {
                        page_number: Some(3),
                        section_title: Some("Term and Termination".to_string()),
                        ..Default::default()
                    }),
                    token_count: Some(9),
                    created_at: now,
                    embedding_model: HASH_FALLBACK_EMBEDDING_MODEL.to_string(),
                    model_version: "1.0".to_string(),
                },
                RagChunk {
                    id: "a_current".to_string(),
                    document_id: "doc_a".to_string(),
                    chunk_index: 2,
                    content: "Already active chunk".to_string(),
                    embedding: Some(current_vec),
                    metadata: None,
                    token_count: Some(3),
                    created_at: now,
                    embedding_model: active_model.clone(),
                    model_version: active_version.clone(),
                },
                RagChunk {
                    id: "b_stale_1".to_string(),
                    document_id: "doc_b".to_string(),
                    chunk_index: 0,
                    content: "Tenant B confidential clause must remain untouched.".to_string(),
                    embedding: Some(stale_vec.clone()),
                    metadata: None,
                    token_count: Some(8),
                    created_at: now,
                    embedding_model: HASH_FALLBACK_EMBEDDING_MODEL.to_string(),
                    model_version: "1.0".to_string(),
                },
            ])
            .await
            .expect("insert chunks");

        let res = DocumentReembedder::reembed_stale_chunks_scoped(
            &store, engine, "tenant_a", "user_a", 1,
        )
        .await;

        let pool = store.pool();
        if !engine.is_neural() {
            assert!(
                matches!(res, Err(ReembedError::NeuralModelUnavailable)),
                "Must refuse re-embedding when neural model is unavailable, got: {res:?}"
            );
            let (a_model, a_version, a_blob): (String, String, Vec<u8>) = sqlx::query_as(
                "SELECT embedding_model, model_version, embedding FROM rag_chunks WHERE id = 'a_stale_1'",
            )
            .fetch_one(&pool)
            .await
            .expect("fetch a_stale_1");
            assert_eq!(a_model, HASH_FALLBACK_EMBEDDING_MODEL);
            assert_eq!(a_version, "1.0");
            assert_eq!(bytes_to_embedding(&a_blob), stale_vec);
            return;
        }

        let report = res.expect("reembed tenant_a");

        assert_eq!(report.chunks_scanned, 2);
        assert_eq!(report.chunks_updated, 2);
        assert_eq!(report.target_model, active_model);
        assert_eq!(report.target_version, active_version);
        assert!(!report.truncated);

        let (a_model, a_version, a_blob): (String, String, Vec<u8>) = sqlx::query_as(
            "SELECT embedding_model, model_version, embedding FROM rag_chunks WHERE id = 'a_stale_1'",
        )
        .fetch_one(&pool)
        .await
        .expect("fetch a_stale_1");
        assert_eq!(a_model, active_model);
        assert_eq!(a_version, active_version);
        let a_vec = bytes_to_embedding(&a_blob);
        assert_eq!(a_vec.len(), EMBEDDING_DIM);
        assert_ne!(a_vec, stale_vec);

        let expected_contextual = OryxTextChunker::format_contextual_embedding_text(
            "msa_tenant_a.pdf",
            Some("Limitation of Liability"),
            Some(2),
            Some("2026-01-15"),
            "Liability cap is limited to twelve months of fees.",
        );
        let expected_vec = engine.embed(&expected_contextual);
        assert_eq!(a_vec, expected_vec);

        // Tenant B stale chunk must remain untouched!
        let (b_model, b_version, b_blob): (String, String, Vec<u8>) = sqlx::query_as(
            "SELECT embedding_model, model_version, embedding FROM rag_chunks WHERE id = 'b_stale_1'",
        )
        .fetch_one(&pool)
        .await
        .expect("fetch b_stale_1");
        assert_eq!(b_model, HASH_FALLBACK_EMBEDDING_MODEL);
        assert_eq!(b_version, "1.0");
        assert_eq!(bytes_to_embedding(&b_blob), stale_vec);

        // Second pass for tenant_a is a no-op
        let second = DocumentReembedder::reembed_stale_chunks_scoped(
            &store, engine, "tenant_a", "user_a", 32,
        )
        .await
        .expect("second pass");
        assert_eq!(second.chunks_scanned, 0);
        assert_eq!(second.chunks_updated, 0);
        assert!(!second.truncated);
    }

    #[tokio::test]
    async fn reembed_refuses_when_neural_model_unavailable() {
        let store = setup_reembed_db().await;
        let engine = EmbeddingEngine::new();
        let now = chrono::Utc::now();

        store
            .insert_document_with_tenant(
                &RagDocument {
                    id: "doc_refuse".to_string(),
                    user_id: "user_a".to_string(),
                    filename: "policy.pdf".to_string(),
                    domain: Some("legal".to_string()),
                    content_hash: "hash_refuse".to_string(),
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
                "tenant_a",
            )
            .await
            .expect("insert doc");

        let original_vec = vec![0.42_f32; EMBEDDING_DIM];
        store
            .insert_chunks(&[RagChunk {
                id: "c_refuse".to_string(),
                document_id: "doc_refuse".to_string(),
                chunk_index: 0,
                content: "Existing chunk vector must never be overwritten by hash fallback."
                    .to_string(),
                embedding: Some(original_vec.clone()),
                metadata: None,
                token_count: Some(10),
                created_at: now,
                embedding_model: HASH_FALLBACK_EMBEDDING_MODEL.to_string(),
                model_version: "1.0".to_string(),
            }])
            .await
            .expect("insert chunk");

        let err = DocumentReembedder::reembed_stale_chunks_scoped_with_neural_check(
            &store, engine, false, "tenant_a", "user_a", 16,
        )
        .await
        .expect_err("must refuse when neural model is unavailable");
        assert!(matches!(err, ReembedError::NeuralModelUnavailable));

        let pool = store.pool();
        let (model, blob): (String, Vec<u8>) = sqlx::query_as(
            "SELECT embedding_model, embedding FROM rag_chunks WHERE id = 'c_refuse'",
        )
        .fetch_one(&pool)
        .await
        .expect("fetch chunk");
        assert_eq!(model, HASH_FALLBACK_EMBEDDING_MODEL);
        assert_eq!(bytes_to_embedding(&blob), original_vec);
    }
}
