//! Bounded query embedding cache and model-aware chunk word-window budgets.
//!
//! // ARCH: ARCHITECTURE.md §3.1, §3.2 — Caches query vectors keyed by `(active_model_name, query)`
//! // in a bounded `DashMap` to eliminate redundant ONNX inference while preventing cross-model vector
//! // mixing, and enforces per-model word caps so chunks fit inside embedding context windows.

use std::sync::Arc;

use dashmap::DashMap;

use super::embeddings::EmbeddingEngine;

/// Default maximum number of cached query embeddings retained in [`QueryEmbeddingCache`].
pub const DEFAULT_QUERY_EMBED_CACHE_MAX_ENTRIES: usize = 2048;

/// Thread-safe bounded cache mapping `(active_model_name, query)` to L2-normalized embeddings.
///
/// // ARCH: ARCHITECTURE.md §3.2 — Avoids holding `DashMap` shard guards across eviction or embedding
/// // computation so concurrent callers never deadlock.
#[derive(Debug, Clone)]
pub struct QueryEmbeddingCache {
    entries: Arc<DashMap<(String, String), Vec<f32>>>,
    max_entries: usize,
}

impl Default for QueryEmbeddingCache {
    fn default() -> Self {
        Self::new()
    }
}

impl QueryEmbeddingCache {
    /// Creates a new [`QueryEmbeddingCache`] with the default capacity (`2048` entries).
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_entries(DEFAULT_QUERY_EMBED_CACHE_MAX_ENTRIES)
    }

    /// Creates a new [`QueryEmbeddingCache`] bounded to `max_entries`.
    ///
    /// # Arguments
    /// * `max_entries` - Maximum cached `(model, query)` entries before eviction occurs.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn with_max_entries(max_entries: usize) -> Self {
        Self {
            entries: Arc::new(DashMap::new()),
            max_entries,
        }
    }

    /// Returns the number of currently cached query vectors.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the cache contains no entries.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all cached query embeddings.
    ///
    /// # Panics
    /// Never.
    pub fn clear(&self) {
        self.entries.clear();
    }

    /// Returns the cached embedding for `(engine.active_model_name(), query)` or computes and
    /// caches it via `engine.embed_query(query)`.
    ///
    /// Evicts existing entries cleanly prior to inserting whenever `len() >= max_entries`.
    /// Blank/whitespace-only queries are embedded directly without polluting the cache.
    ///
    /// # Arguments
    /// * `engine` - Active [`EmbeddingEngine`] instance.
    /// * `query` - Raw query string to embed.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn get_or_embed_query(&self, engine: &EmbeddingEngine, query: &str) -> Vec<f32> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return engine.embed_query(trimmed);
        }

        let model = engine.active_model_name().to_string();
        let key = (model, trimmed.to_string());

        if let Some(hit) = self.entries.get(&key) {
            return hit.value().clone();
        }

        let vector = engine.embed_query(trimmed);
        if self.max_entries == 0 {
            return vector;
        }

        if self.entries.len() >= self.max_entries {
            let excess = self
                .entries
                .len()
                .saturating_sub(self.max_entries)
                .saturating_add(1);
            // Collect victim keys before calling `remove` so no DashMap shard lock is held across writes.
            let victims: Vec<(String, String)> = self
                .entries
                .iter()
                .take(excess)
                .map(|entry| entry.key().clone())
                .collect();
            for victim in victims {
                self.entries.remove(&victim);
            }
        }

        self.entries.insert(key, vector.clone());
        vector
    }
}

/// Model-aware chunk word budget selector preventing silent ONNX token-window truncation.
///
/// // ARCH: ARCHITECTURE.md §3.1 — Maps active embedding model identifiers to safe word-count limits.
#[derive(Debug, Clone, Copy, Default)]
pub struct EmbeddingWindowBudget;

impl EmbeddingWindowBudget {
    /// Returns the safe maximum chunk word count for `model_name` so word-piece expansion stays
    /// within the model's token context window (`140` for `all-MiniLM-L6-v2` / `fnv1a-hash-384`,
    /// `320` for 512-token models such as `BAAI/bge-small-en-v1.5` / `bge-small-en-v1.5`).
    ///
    /// # Arguments
    /// * `model_name` - Embedding model identifier string.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn max_chunk_words_for_model(model_name: &str) -> usize {
        let normalized = model_name.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "baai/bge-small-en-v1.5"
            | "bge-small-en-v1.5"
            | "baai/bge-base-en-v1.5"
            | "bge-base-en-v1.5"
            | "baai/bge-large-en-v1.5"
            | "bge-large-en-v1.5" => 320,
            _ => 140,
        }
    }
}

/// Convenience wrapper for [`EmbeddingWindowBudget::max_chunk_words_for_model`].
///
/// # Panics
/// Never.
#[must_use]
pub fn max_chunk_words_for_model(model_name: &str) -> usize {
    EmbeddingWindowBudget::max_chunk_words_for_model(model_name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::types::{DEFAULT_EMBEDDING_MODEL, HASH_FALLBACK_EMBEDDING_MODEL};

    #[test]
    fn cache_hits_and_evicts_cleanly_at_capacity() {
        let engine = EmbeddingEngine::new();
        let cache = QueryEmbeddingCache::with_max_entries(2);

        let v1 = cache.get_or_embed_query(&engine, "termination notice period");
        let v1_again = cache.get_or_embed_query(&engine, "  termination notice period  ");
        assert_eq!(v1, v1_again);
        assert_eq!(cache.len(), 1);

        let _v2 = cache.get_or_embed_query(&engine, "liability cap indemnification");
        assert_eq!(cache.len(), 2);

        // Third distinct query triggers eviction before insert so len never exceeds max_entries.
        let v3 = cache.get_or_embed_query(&engine, "governing law arbitration");
        assert_eq!(v3.len(), v1.len());
        assert!(cache.len() <= 2);

        // Blank query does not enter cache.
        let blank = cache.get_or_embed_query(&engine, "   ");
        assert!(blank.iter().all(|x| *x == 0.0));
        assert!(cache.len() <= 2);
    }

    #[test]
    fn window_budget_maps_minilm_and_bge_models_accurately() {
        assert_eq!(
            EmbeddingWindowBudget::max_chunk_words_for_model(DEFAULT_EMBEDDING_MODEL),
            140
        );
        assert_eq!(
            EmbeddingWindowBudget::max_chunk_words_for_model(HASH_FALLBACK_EMBEDDING_MODEL),
            140
        );
        assert_eq!(max_chunk_words_for_model("BAAI/bge-small-en-v1.5"), 320);
        assert_eq!(max_chunk_words_for_model("bge-small-en-v1.5"), 320);
        assert_eq!(max_chunk_words_for_model("unknown-compact-model"), 140);
    }
}
