//! Reciprocal Rank Fusion (RRF) and cross-encoder score calibration for hybrid RAG retrieval.
//!
//! // ARCH: ARCHITECTURE.md §3.2 — Eliminates `cos.max(rrf_scaled)` score distortion by normalizing
//! // RRF against the theoretical dual-channel ceiling `2.0 / (k + 1.0)` so dual-channel consensus
//! // strictly outranks single-channel hits while preserving raw dense cosine in `semantic_score`.

use std::collections::HashMap;

use super::embeddings::sigmoid_logit;
use super::types::{DetailedSearchResult, SearchResult};

/// Calibration weights and abstention threshold applied after cross-encoder reranking.
///
/// // ARCH: ARCHITECTURE.md §3.2 — Combines calibrated cross-encoder sigmoid probability with
/// // original RRF score and filters out low-confidence hits below `min_rerank_score`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RerankCalibrationConfig {
    /// Weight applied to the sigmoid-transformed cross-encoder logit (default `0.75`).
    pub rerank_weight: f32,
    /// Weight applied to the pre-rerank RRF `similarity_score` (default `0.25`).
    pub rrf_weight: f32,
    /// Minimum sigmoid probability required to retain a reranked candidate (default `0.15`).
    pub min_rerank_score: f32,
}

impl Default for RerankCalibrationConfig {
    fn default() -> Self {
        Self {
            rerank_weight: 0.75,
            rrf_weight: 0.25,
            min_rerank_score: 0.15,
        }
    }
}

/// Stateless rank fuser and cross-encoder score calibrator for hybrid RAG results.
///
/// // ARCH: ARCHITECTURE.md §3.2 — Coordinates dense + sparse RRF fusion and reranker calibration.
#[derive(Debug, Clone, Copy, Default)]
pub struct HybridRankFuser;

impl HybridRankFuser {
    /// Fuses dense vector hits and sparse FTS5 BM25 hits using pure Reciprocal Rank Fusion (RRF)
    /// normalized by the theoretical dual-channel maximum `2.0 / (k + 1.0)`.
    ///
    /// Because single-channel RRF is bounded above by `1.0 / (k + 1.0)` (`<= 0.5` after
    /// normalization) whereas any dual-channel hit sums two positive terms, dual-channel consensus
    /// naturally outranks single-channel hits without `cos.max(rrf_scaled)` distortion. Raw dense
    /// cosine similarity is preserved intact inside [`DetailedSearchResult::semantic_score`].
    ///
    /// # Arguments
    /// * `dense_results` - Dense vector hits sorted descending by cosine similarity.
    /// * `sparse_results` - Sparse FTS5 BM25 hits sorted by lexical relevance.
    /// * `k` - RRF smoothing constant (typically `60.0`; clamped to `>= 1.0` if non-finite or `<= 0.0`).
    /// * `sparse_only_accept` - Predicate gating sparse-only hits that did not appear in `dense_results`.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn fuse_dense_and_sparse_rrf(
        dense_results: Vec<SearchResult>,
        sparse_results: Vec<SearchResult>,
        k: f32,
        sparse_only_accept: impl Fn(&SearchResult) -> bool,
    ) -> Vec<DetailedSearchResult> {
        struct RrfAccumulator {
            rrf_score: f32,
            dense_cosine: Option<f32>,
            in_sparse: bool,
            result: SearchResult,
        }

        let safe_k = if k.is_finite() && k > 0.0 { k } else { 60.0 };
        let max_dual_rrf = 2.0 / (safe_k + 1.0);
        let mut candidates: HashMap<String, RrfAccumulator> = HashMap::new();

        for (rank, item) in dense_results.into_iter().enumerate() {
            let rank_f = f32::from(u16::try_from(rank).unwrap_or(u16::MAX));
            let rrf = 1.0 / (safe_k + rank_f + 1.0);
            let dense_cosine = item.similarity_score;
            candidates
                .entry(item.chunk.id.clone())
                .or_insert_with(|| RrfAccumulator {
                    rrf_score: rrf,
                    dense_cosine: Some(dense_cosine),
                    in_sparse: false,
                    result: item,
                });
        }

        for (rank, item) in sparse_results.into_iter().enumerate() {
            let rank_f = f32::from(u16::try_from(rank).unwrap_or(u16::MAX));
            let rrf = 1.0 / (safe_k + rank_f + 1.0);
            if let Some(existing) = candidates.get_mut(&item.chunk.id) {
                if !existing.in_sparse {
                    existing.rrf_score += rrf;
                    existing.in_sparse = true;
                }
            } else if sparse_only_accept(&item) {
                candidates.insert(
                    item.chunk.id.clone(),
                    RrfAccumulator {
                        rrf_score: rrf,
                        dense_cosine: None,
                        in_sparse: true,
                        result: item,
                    },
                );
            }
        }

        let mut fused: Vec<DetailedSearchResult> = candidates
            .into_values()
            .map(|mut acc| {
                acc.result.similarity_score = if max_dual_rrf > 0.0 {
                    (acc.rrf_score / max_dual_rrf).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                DetailedSearchResult {
                    result: acc.result,
                    semantic_score: acc.dense_cosine,
                    in_dense: acc.dense_cosine.is_some(),
                    in_sparse: acc.in_sparse,
                }
            })
            .collect();

        sort_detailed_descending(&mut fused);
        fused
    }

    /// Calibrates cross-encoder reranker logits against pre-rerank RRF scores and applies an
    /// abstention floor (`cfg.min_rerank_score`).
    ///
    /// Converts each raw logit via [`sigmoid_logit`], drops candidates whose raw sigmoid falls
    /// strictly below `cfg.min_rerank_score`, blends `cfg.rerank_weight * sigmoid + cfg.rrf_weight * orig_rrf_score`
    /// clamped to `[0.0, 1.0]`, preserves `semantic_score`, and returns candidates sorted
    /// descending by calibrated `similarity_score`.
    ///
    /// # Arguments
    /// * `candidates` - Pre-rerank candidates in original RRF order.
    /// * `reranked` - `(candidate_index, raw_logit)` pairs returned by the cross-encoder reranker.
    /// * `cfg` - Blending weights and abstention threshold.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn calibrate_rerank_scores(
        candidates: Vec<DetailedSearchResult>,
        reranked: Vec<(usize, f32)>,
        cfg: RerankCalibrationConfig,
    ) -> Vec<DetailedSearchResult> {
        if candidates.is_empty() {
            return candidates;
        }

        if reranked.is_empty() {
            let mut fallback = candidates;
            sort_detailed_descending(&mut fallback);
            return fallback;
        }

        let mut score_by_idx: HashMap<usize, f32> = HashMap::with_capacity(reranked.len());
        for (idx, logit) in reranked {
            if idx < candidates.len() {
                score_by_idx.entry(idx).or_insert(logit);
            }
        }

        let rerank_w = if cfg.rerank_weight.is_finite() {
            cfg.rerank_weight.max(0.0)
        } else {
            0.0
        };
        let rrf_w = if cfg.rrf_weight.is_finite() {
            cfg.rrf_weight.max(0.0)
        } else {
            0.0
        };
        let min_sig = if cfg.min_rerank_score.is_finite() {
            cfg.min_rerank_score
        } else {
            0.0
        };

        let mut calibrated = Vec::with_capacity(candidates.len());
        for (idx, mut cand) in candidates.into_iter().enumerate() {
            if let Some(&raw_logit) = score_by_idx.get(&idx) {
                let sig = sigmoid_logit(raw_logit);
                if sig < min_sig {
                    continue;
                }
                let orig_rrf = cand.result.similarity_score.clamp(0.0, 1.0);
                cand.result.similarity_score = (rerank_w * sig + rrf_w * orig_rrf).clamp(0.0, 1.0);
                calibrated.push(cand);
            } else {
                calibrated.push(cand);
            }
        }

        sort_detailed_descending(&mut calibrated);
        calibrated
    }
}

/// Convenience wrapper for [`HybridRankFuser::fuse_dense_and_sparse_rrf`].
///
/// # Panics
/// Never.
#[must_use]
pub fn fuse_dense_and_sparse_rrf(
    dense_results: Vec<SearchResult>,
    sparse_results: Vec<SearchResult>,
    k: f32,
    sparse_only_accept: impl Fn(&SearchResult) -> bool,
) -> Vec<DetailedSearchResult> {
    HybridRankFuser::fuse_dense_and_sparse_rrf(dense_results, sparse_results, k, sparse_only_accept)
}

/// Convenience wrapper for [`HybridRankFuser::calibrate_rerank_scores`].
///
/// # Panics
/// Never.
#[must_use]
pub fn calibrate_rerank_scores(
    candidates: Vec<DetailedSearchResult>,
    reranked: Vec<(usize, f32)>,
    cfg: RerankCalibrationConfig,
) -> Vec<DetailedSearchResult> {
    HybridRankFuser::calibrate_rerank_scores(candidates, reranked, cfg)
}

fn sort_detailed_descending(items: &mut [DetailedSearchResult]) {
    items.sort_by(|a, b| {
        b.result
            .similarity_score
            .total_cmp(&a.result.similarity_score)
            .then_with(|| a.result.chunk.document_id.cmp(&b.result.chunk.document_id))
            .then_with(|| a.result.chunk.chunk_index.cmp(&b.result.chunk.chunk_index))
            .then_with(|| a.result.chunk.id.cmp(&b.result.chunk.id))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::types::{RagChunk, DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL_VERSION};
    use chrono::Utc;

    fn make_search_result(id: &str, doc_id: &str, chunk_index: i64, score: f32) -> SearchResult {
        SearchResult {
            chunk: RagChunk {
                id: id.to_string(),
                document_id: doc_id.to_string(),
                chunk_index,
                content: format!("content for {id}"),
                embedding: None,
                metadata: None,
                token_count: Some(10),
                created_at: Utc::now(),
                embedding_model: DEFAULT_EMBEDDING_MODEL.to_string(),
                model_version: DEFAULT_MODEL_VERSION.to_string(),
            },
            similarity_score: score,
            document_filename: format!("{doc_id}.pdf"),
            document_domain: Some("legal".to_string()),
        }
    }

    #[test]
    fn dual_channel_consensus_strictly_outranks_single_channel_high_cosine() {
        let dense = vec![
            make_search_result("dense_only", "doc_a", 0, 0.92),
            make_search_result("both", "doc_b", 0, 0.78),
        ];
        let sparse = vec![
            make_search_result("both", "doc_b", 0, 0.45),
            make_search_result("sparse_rejected", "doc_c", 0, 0.40),
            make_search_result("sparse_accepted", "doc_d", 1, 0.35),
        ];

        let fused = HybridRankFuser::fuse_dense_and_sparse_rrf(dense, sparse, 60.0, |r| {
            r.chunk.id == "sparse_accepted"
        });

        assert_eq!(fused.len(), 3);
        assert_eq!(fused[0].result.chunk.id, "both");
        assert!(fused[0].in_dense && fused[0].in_sparse);
        assert_eq!(fused[0].semantic_score, Some(0.78));
        assert!(fused[0].result.similarity_score > 0.5);

        assert_eq!(fused[1].result.chunk.id, "dense_only");
        assert!(fused[1].in_dense && !fused[1].in_sparse);
        assert_eq!(fused[1].semantic_score, Some(0.92));
        assert!(fused[1].result.similarity_score <= 0.5);

        assert_eq!(fused[2].result.chunk.id, "sparse_accepted");
        assert!(!fused[2].in_dense && fused[2].in_sparse);
        assert_eq!(fused[2].semantic_score, None);
    }

    #[test]
    fn fuse_tie_breaks_deterministically_by_document_id_and_chunk_index() {
        let dense = vec![
            make_search_result("c_b1", "doc_b", 1, 0.8),
            make_search_result("c_a2", "doc_a", 2, 0.75),
        ];
        let sparse = vec![
            make_search_result("c_a2", "doc_a", 2, 0.4),
            make_search_result("c_b1", "doc_b", 1, 0.3),
        ];
        // Rank sum is (0,1) vs (1,0) -> identical RRF score, so tie-breaker must pick doc_a first.
        let fused = fuse_dense_and_sparse_rrf(dense, sparse, 60.0, |_| true);
        assert_eq!(fused.len(), 2);
        assert_eq!(fused[0].result.chunk.document_id, "doc_a");
        assert_eq!(fused[1].result.chunk.document_id, "doc_b");
    }

    #[test]
    fn calibrate_rerank_blends_and_applies_abstention_gate() {
        let candidates = vec![
            DetailedSearchResult {
                result: make_search_result("c0", "doc_1", 0, 0.90),
                semantic_score: Some(0.81),
                in_dense: true,
                in_sparse: true,
            },
            DetailedSearchResult {
                result: make_search_result("c1", "doc_2", 0, 0.60),
                semantic_score: Some(0.55),
                in_dense: true,
                in_sparse: false,
            },
            DetailedSearchResult {
                result: make_search_result("c2", "doc_3", 0, 0.85),
                semantic_score: None,
                in_dense: false,
                in_sparse: true,
            },
        ];

        // c0: logit = 0.0 -> sigmoid = 0.5 -> 0.75*0.5 + 0.25*0.90 = 0.60
        // c1: logit = 3.0 -> sigmoid ~ 0.95257 -> 0.75*0.95257 + 0.25*0.60 ~ 0.8644
        // c2: logit = -4.0 -> sigmoid ~ 0.01798 < 0.15 -> filtered out!
        let calibrated = calibrate_rerank_scores(
            candidates,
            vec![(0, 0.0), (1, 3.0), (2, -4.0)],
            RerankCalibrationConfig::default(),
        );

        assert_eq!(calibrated.len(), 2);
        assert_eq!(calibrated[0].result.chunk.id, "c1");
        assert_eq!(calibrated[0].semantic_score, Some(0.55));
        assert_eq!(calibrated[1].result.chunk.id, "c0");
        assert!((calibrated[1].result.similarity_score - 0.60).abs() < 1e-5);
        assert_eq!(calibrated[1].semantic_score, Some(0.81));
    }
}
