//! Document retrieval orchestrator with comparison query decomposition and boundary stitching.
//!
//! // ARCH: ARCHITECTURE.md §2.1, §3.2 — Coordinates query embedding (`spawn_blocking`),
//! // comparison subquery fusion, hybrid store lookup, adjacent `±1` chunk stitching, and
//! // tenant-scoped retrieval logging.

use std::collections::HashMap;
use std::time::Instant;
use tracing::warn;

use super::embeddings::{sigmoid_logit, EmbeddingEngine, OryxReranker};
use super::store::RagStore;
use super::types::{RetrievalQuery, SearchResult};
use crate::utils::chunker::OryxTextChunker;

/// RAG Retriever Component
pub struct DocumentRetriever {
    store: RagStore,
    embeddings: EmbeddingEngine,
    reranker: OryxReranker,
}

impl DocumentRetriever {
    pub fn new(store: RagStore) -> Self {
        Self {
            store,
            embeddings: EmbeddingEngine::new(),
            reranker: OryxReranker::new(),
        }
    }

    /// Retrieve the top-K relevant chunks for a user query under default tenant.
    pub async fn retrieve(
        &self,
        query: &RetrievalQuery,
        history_id: Option<&str>,
    ) -> Result<Vec<SearchResult>, String> {
        self.retrieve_scoped("default", query, history_id).await
    }

    /// Retrieve the top-K relevant chunks for a user query scoped to `tenant_id`.
    ///
    /// # Errors
    /// Returns `Err` if embedding generation or database search fails.
    pub async fn retrieve_scoped(
        &self,
        tenant_id: &str,
        query: &RetrievalQuery,
        history_id: Option<&str>,
    ) -> Result<Vec<SearchResult>, String> {
        self.retrieve_filtered_scoped(tenant_id, query, history_id, &|_: &SearchResult| true)
            .await
    }

    /// Retrieve top-K relevant chunks matching query and passing a custom filter predicate.
    pub async fn retrieve_filtered<F>(
        &self,
        query: &RetrievalQuery,
        history_id: Option<&str>,
        filter: &F,
    ) -> Result<Vec<SearchResult>, String>
    where
        F: Fn(&SearchResult) -> bool + Sync,
    {
        self.retrieve_filtered_scoped("default", query, history_id, filter)
            .await
    }

    /// Retrieve top-K relevant chunks scoped to `tenant_id` and matching `filter`.
    ///
    /// - Automatically decomposes comparison queries (`compare X and Y`, `X vs Y`, etc.) into
    ///   balanced subqueries and fuses/diversifies results across documents.
    /// - Enriches the top 2 hits with non-overlapping adjacent `chunk_index ± 1` sibling sentences
    ///   (same `document_id` and `section_title`, capped at 350 words) while preserving the
    ///   primary hit's `chunk_index`.
    ///
    /// The predicate is applied before truncation and sorting, preventing out-of-namespace chunks
    /// from crowding out valid documents.
    ///
    /// # Errors
    /// Returns `Err` if query embedding or hybrid database retrieval fails.
    pub async fn retrieve_filtered_scoped<F>(
        &self,
        tenant_id: &str,
        query: &RetrievalQuery,
        history_id: Option<&str>,
        filter: &F,
    ) -> Result<Vec<SearchResult>, String>
    where
        F: Fn(&SearchResult) -> bool + Sync,
    {
        let start = Instant::now();
        let embeddings_engine = self.embeddings;
        let reranker = self.reranker;
        let rerank_active = reranker.is_active();
        let fetch_top_k = if rerank_active {
            query.top_k.saturating_mul(3).min(30).max(query.top_k)
        } else {
            query.top_k
        };

        let active_model = self.embeddings.active_model_name();
        let active_version = self.embeddings.active_model_version();

        let mut results = if let Some(subqueries) =
            OryxTextChunker::extract_comparison_subqueries(&query.query_text)
        {
            // ARCH: §6 Async Rules — CPU-bound ONNX neural inference runs on spawn_blocking.
            let subqueries_for_embed = subqueries.clone();
            let vectors = tokio::task::spawn_blocking(move || {
                embeddings_engine.embed_batch(&subqueries_for_embed)
            })
            .await
            .map_err(|e| format!("Worker thread error generating comparison embeddings: {e}"))?;

            let per_sub_top_k = fetch_top_k.div_ceil(2).max(2);
            let mut fused_by_id: HashMap<String, SearchResult> = HashMap::new();

            for (subq, vec) in subqueries.iter().zip(vectors) {
                let sub_hits = match self
                    .store
                    .search_hybrid_filtered_scoped_for_model(
                        tenant_id,
                        subq,
                        &vec,
                        &query.user_id,
                        query.document_ids.as_deref(),
                        per_sub_top_k,
                        query.min_similarity,
                        active_model,
                        active_version,
                        filter,
                    )
                    .await
                {
                    Ok(r) => r,
                    Err(e) => {
                        tracing::error!(
                            tenant_id = %tenant_id,
                            error = %e,
                            "Hybrid RAG comparison subquery search failed"
                        );
                        return Err("Retrieval storage error".to_string());
                    }
                };
                for hit in sub_hits {
                    fused_by_id
                        .entry(hit.chunk.id.clone())
                        .and_modify(|existing| {
                            if hit.similarity_score > existing.similarity_score {
                                existing.similarity_score = hit.similarity_score;
                            }
                        })
                        .or_insert(hit);
                }
            }

            let max_per_doc = Some(fetch_top_k.div_ceil(2).max(1));
            let mut merged_hits: Vec<SearchResult> = fused_by_id.into_values().collect();
            merged_hits.sort_by(|a, b| {
                b.similarity_score
                    .total_cmp(&a.similarity_score)
                    .then_with(|| a.chunk.document_id.cmp(&b.chunk.document_id))
                    .then_with(|| a.chunk.chunk_index.cmp(&b.chunk.chunk_index))
            });
            OryxTextChunker::deduplicate_and_diversify(
                merged_hits,
                fetch_top_k,
                0.78,
                0.25,
                max_per_doc,
                |r| &r.chunk.content,
                |r| &r.chunk.document_id,
                |r| r.similarity_score,
            )
        } else {
            // ARCH: §6 Async Rules — CPU-bound ONNX neural inference must not run on async Tokio worker threads.
            let query_text_cloned = query.query_text.clone();
            let query_vector =
                tokio::task::spawn_blocking(move || embeddings_engine.embed(&query_text_cloned))
                    .await
                    .map_err(|e| format!("Worker thread error generating query embedding: {e}"))?;

            // Perform hybrid cosine similarity + BM25 search in database with pre-truncation filtering
            match self
                .store
                .search_hybrid_filtered_scoped_for_model(
                    tenant_id,
                    &query.query_text,
                    &query_vector,
                    &query.user_id,
                    query.document_ids.as_deref(),
                    fetch_top_k,
                    query.min_similarity,
                    active_model,
                    active_version,
                    filter,
                )
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    tracing::error!(tenant_id = %tenant_id, error = %e, "Hybrid RAG search failed");
                    return Err("Retrieval storage error".to_string());
                }
            }
        };

        // Optional ONNX cross-encoder reranking when enabled & cached locally; offloaded to spawn_blocking.
        if rerank_active && results.len() > 1 {
            let query_for_rerank = query.query_text.clone();
            let doc_texts: Vec<String> = results.iter().map(|r| r.chunk.content.clone()).collect();
            let reranked_opt = tokio::task::spawn_blocking(move || {
                let refs: Vec<&str> = doc_texts.iter().map(String::as_str).collect();
                reranker.rerank(&query_for_rerank, &refs)
            })
            .await
            .map_err(|e| format!("Worker thread error running cross-encoder reranker: {e}"))?;

            if let Some(reranked) = reranked_opt {
                let mut slots: Vec<Option<SearchResult>> = results.into_iter().map(Some).collect();
                let mut reordered = Vec::with_capacity(slots.len());
                for rr in reranked {
                    if let Some(mut item) = slots.get_mut(rr.index).and_then(Option::take) {
                        item.similarity_score = sigmoid_logit(rr.score);
                        reordered.push(item);
                    }
                }
                for leftover in slots.into_iter().flatten() {
                    reordered.push(leftover);
                }
                results = reordered;
            }
        }
        results.truncate(query.top_k);

        // Enrich the top 2 hits with adjacent `chunk_index ± 1` sibling context (same doc & section,
        // 350-word cap) so boundary provisos/exceptions are preserved without mutating `chunk_index`.
        enrich_top_hits_with_siblings(&self.store, tenant_id, &query.user_id, &mut results).await;

        let duration_ms = i64::try_from(start.elapsed().as_millis()).unwrap_or(i64::MAX);
        let chunks_count = i64::try_from(results.len()).unwrap_or(i64::MAX);
        let top_similarity = results.first().map_or(0.0, |r| r.similarity_score);

        // Log retrieval event for analysis
        if let Err(e) = self
            .store
            .log_retrieval_scoped(
                tenant_id,
                &query.user_id,
                history_id,
                &query.query_text,
                chunks_count,
                top_similarity,
                duration_ms,
            )
            .await
        {
            warn!("Failed to write RAG retrieval log: {}", e);
        }

        Ok(results)
    }
}

/// Fetches adjacent `chunk_index ± 1` siblings for the top 2 retrieved hits (matching `document_id`
/// and `section_title`) and stitches non-overlapping boundary sentences within a 350-word cap.
async fn enrich_top_hits_with_siblings(
    store: &RagStore,
    tenant_id: &str,
    user_id: &str,
    results: &mut [SearchResult],
) {
    for hit in results.iter_mut().take(2) {
        let mut adj_indices = Vec::with_capacity(2);
        if let Some(prev_idx) = hit.chunk.chunk_index.checked_sub(1).filter(|&i| i >= 0) {
            adj_indices.push(prev_idx);
        }
        if let Some(next_idx) = hit.chunk.chunk_index.checked_add(1) {
            adj_indices.push(next_idx);
        }
        if adj_indices.is_empty() {
            continue;
        }
        let siblings = match store
            .fetch_adjacent_chunks_scoped(tenant_id, user_id, &hit.chunk.document_id, &adj_indices)
            .await
        {
            Ok(s) => s,
            Err(e) => {
                tracing::debug!(
                    tenant_id = %tenant_id,
                    doc_id = %hit.chunk.document_id,
                    error = %e,
                    "Adjacent sibling lookup skipped"
                );
                continue;
            }
        };
        if siblings.is_empty() {
            continue;
        }

        let hit_section = hit
            .chunk
            .metadata
            .as_ref()
            .and_then(|m| m.section_title.as_deref());
        let prev_sib = hit.chunk.chunk_index.checked_sub(1).and_then(|prev_idx| {
            siblings
                .iter()
                .find(|s| {
                    s.chunk_index == prev_idx
                        && s.metadata.as_ref().and_then(|m| m.section_title.as_deref())
                            == hit_section
                })
                .map(|s| s.content.as_str())
        });
        let next_sib = hit.chunk.chunk_index.checked_add(1).and_then(|next_idx| {
            siblings
                .iter()
                .find(|s| {
                    s.chunk_index == next_idx
                        && s.metadata.as_ref().and_then(|m| m.section_title.as_deref())
                            == hit_section
                })
                .map(|s| s.content.as_str())
        });

        if prev_sib.is_some() || next_sib.is_some() {
            hit.chunk.content = OryxTextChunker::stitch_adjacent_context(
                &hit.chunk.content,
                prev_sib,
                next_sib,
                350,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::types::{
        embedding_to_bytes, ChunkMetadata, DocumentStatus, RagChunk, RagDocument,
    };
    use sqlx::sqlite::SqlitePoolOptions;
    use std::collections::HashSet;

    #[tokio::test]
    async fn test_retriever_comparison_fusion_and_adjacent_stitching() {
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
            "INSERT INTO users (id, username, password_hash, email) VALUES ('u_cmp', 'u_cmp', 'x', 'cmp@test.local')",
        )
        .execute(&pool)
        .await
        .expect("insert user");

        let store = RagStore::new(pool);
        let engine = EmbeddingEngine::new();
        let now = chrono::Utc::now();

        for (doc_id, filename) in [
            ("doc_gold", "gold_tier.pdf"),
            ("doc_silver", "silver_tier.pdf"),
        ] {
            store
                .insert_document(&RagDocument {
                    id: doc_id.to_string(),
                    user_id: "u_cmp".to_string(),
                    filename: filename.to_string(),
                    domain: Some("finance".to_string()),
                    content_hash: format!("hash_{doc_id}"),
                    page_count: Some(1),
                    chunk_count: Some(2),
                    status: DocumentStatus::Ready,
                    created_at: now,
                    updated_at: now,
                    collection_id: None,
                    effective_date: None,
                    version_label: None,
                    supersedes_document_id: None,
                })
                .await
                .expect("insert doc");
        }

        let chunks = vec![
            RagChunk {
                id: "g0".to_string(),
                document_id: "doc_gold".to_string(),
                chunk_index: 0,
                content: "Gold Tier pricing is $100 per month for enterprise seats.".to_string(),
                embedding: Some(
                    engine.embed("Gold Tier pricing is $100 per month for enterprise seats."),
                ),
                metadata: Some(ChunkMetadata {
                    page_number: Some(1),
                    section_title: Some("Pricing".to_string()),
                    ..Default::default()
                }),
                token_count: Some(10),
                created_at: now,
                embedding_model: engine.active_model_name().to_string(),
                model_version: engine.active_model_version().to_string(),
            },
            RagChunk {
                id: "g1".to_string(),
                document_id: "doc_gold".to_string(),
                chunk_index: 1,
                content: "Proviso: Gold Tier guarantees 99.95% SLA uptime.".to_string(),
                embedding: Some(engine.embed("Proviso: Gold Tier guarantees 99.95% SLA uptime.")),
                metadata: Some(ChunkMetadata {
                    page_number: Some(1),
                    section_title: Some("Pricing".to_string()),
                    ..Default::default()
                }),
                token_count: Some(8),
                created_at: now,
                embedding_model: engine.active_model_name().to_string(),
                model_version: engine.active_model_version().to_string(),
            },
            RagChunk {
                id: "s0".to_string(),
                document_id: "doc_silver".to_string(),
                chunk_index: 0,
                content: "Silver Tier pricing is $40 per month for standard seats.".to_string(),
                embedding: Some(
                    engine.embed("Silver Tier pricing is $40 per month for standard seats."),
                ),
                metadata: Some(ChunkMetadata {
                    page_number: Some(1),
                    section_title: Some("Pricing".to_string()),
                    ..Default::default()
                }),
                token_count: Some(10),
                created_at: now,
                embedding_model: engine.active_model_name().to_string(),
                model_version: engine.active_model_version().to_string(),
            },
        ];
        // Verify embedding_to_bytes compiles and store.insert_chunks succeeds
        let _ = embedding_to_bytes(&[0.0; 4]);
        store.insert_chunks(&chunks).await.expect("insert chunks");

        let retriever = DocumentRetriever::new(store);
        let hits = retriever
            .retrieve_scoped(
                "default",
                &RetrievalQuery {
                    query_text: "Compare Gold Tier pricing and Silver Tier pricing".to_string(),
                    user_id: "u_cmp".to_string(),
                    document_ids: None,
                    top_k: 2,
                    min_similarity: 0.1,
                },
                None,
            )
            .await
            .expect("comparison retrieve");

        let doc_ids: HashSet<&str> = hits.iter().map(|h| h.chunk.document_id.as_str()).collect();
        assert!(doc_ids.contains("doc_gold"));
        assert!(doc_ids.contains("doc_silver"));

        let gold_hit = hits
            .iter()
            .find(|h| h.chunk.document_id == "doc_gold")
            .expect("gold hit");
        assert_eq!(gold_hit.chunk.chunk_index, 0);
        assert!(
            gold_hit.chunk.content.contains("99.95% SLA uptime"),
            "adjacent sibling chunk_index=1 must stitch into hit content: {}",
            gold_hit.chunk.content
        );
    }
}
