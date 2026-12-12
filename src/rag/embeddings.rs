//! Local in-process ONNX embedding and optional cross-encoder reranking engine.
//!
//! // ARCH: ARCHITECTURE.md §3.1, §3.2 — Provides deterministic 384-dim embeddings
//! // (`bge-small-en-v1.5` asymmetric 512-token or `all-MiniLM-L6-v2` with FNV-1a feature-hashing
//! // fallback) and an optional lazy cross-encoder reranker (`BAAI/bge-reranker-base`) guarded
//! // against unexpected network downloads.

use fastembed::{
    RerankInitOptions, RerankResult, RerankerModel, TextEmbedding, TextInitOptions, TextRerank,
};
use once_cell::sync::Lazy;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use super::model_registry::{ConfiguredEmbeddingModel, EmbeddingModelRegistry};
use super::types::{DEFAULT_MODEL_VERSION, EMBEDDING_DIM, HASH_FALLBACK_EMBEDDING_MODEL};

/// Resolves the FastEmbed cache directory deterministically, checking:
/// 1. `FASTEMBED_CACHE_DIR` environment variable
/// 2. Runtime `CARGO_MANIFEST_DIR/.fastembed_cache`
/// 3. Compile-time `option_env!("CARGO_MANIFEST_DIR")/.fastembed_cache`
/// 4. Executable directory and parent directories containing `.fastembed_cache`
/// 5. Current directory or parent directories containing `.fastembed_cache`
/// 6. Default fallback to `.fastembed_cache`
fn resolve_fastembed_cache_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("FASTEMBED_CACHE_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }

    if let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR") {
        let manifest_cache = PathBuf::from(manifest_dir).join(".fastembed_cache");
        if manifest_cache.exists() {
            return manifest_cache;
        }
    }

    if let Some(compile_manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
        let manifest_cache = PathBuf::from(compile_manifest_dir).join(".fastembed_cache");
        if manifest_cache.exists() {
            return manifest_cache;
        }
    }

    if let Ok(exe_path) = std::env::current_exe() {
        let mut curr_opt = exe_path.parent();
        while let Some(curr) = curr_opt {
            let candidate = curr.join(".fastembed_cache");
            if candidate.exists() {
                return candidate;
            }
            curr_opt = curr.parent();
        }
    }

    // Check current working directory and walk up parents
    if let Ok(cwd) = std::env::current_dir() {
        let mut curr = cwd.as_path();
        loop {
            let candidate = curr.join(".fastembed_cache");
            if candidate.exists() {
                return candidate;
            }
            match curr.parent() {
                Some(parent) => curr = parent,
                None => break,
            }
        }
    }

    PathBuf::from(".fastembed_cache")
}

/// Attempts to initialize `configured` from `cache_dir` via `fastembed` with download progress disabled.
fn try_init_embedding_model(
    cache_dir: &Path,
    configured: ConfiguredEmbeddingModel,
) -> Option<TextEmbedding> {
    let mut options = TextInitOptions::default().with_cache_dir(cache_dir.to_path_buf());
    options.model_name = configured.as_fastembed_model();
    options.show_download_progress = false;

    match TextEmbedding::try_new(options) {
        Ok(model) => {
            tracing::info!(
                cache_dir = %cache_dir.display(),
                model = configured.as_model_name(),
                "FastEmbed neural embedding model initialized successfully"
            );
            Some(model)
        }
        Err(err) => {
            tracing::warn!(
                cache_dir = %cache_dir.display(),
                model = configured.as_model_name(),
                error = %err,
                "FastEmbed neural model failed to initialize"
            );
            None
        }
    }
}

/// Globally shared in-process neural embedding model loaded once.
static FASTEMBED_MODEL: Lazy<Option<(ConfiguredEmbeddingModel, Mutex<TextEmbedding>)>> = Lazy::new(
    || {
        let cache_dir = resolve_fastembed_cache_dir();
        let preferred = EmbeddingModelRegistry::resolve_preferred_model(&cache_dir);

        if let Some(model) = try_init_embedding_model(&cache_dir, preferred) {
            return Some((preferred, Mutex::new(model)));
        }

        // Fall back to `all-MiniLM-L6-v2` if `bge-small-en-v1.5` failed to initialize.
        if preferred == ConfiguredEmbeddingModel::BgeSmallEnV15 {
            if let Some(model) =
                try_init_embedding_model(&cache_dir, ConfiguredEmbeddingModel::AllMiniLmL6V2)
            {
                tracing::warn!(
                    cache_dir = %cache_dir.display(),
                    "Falling back from bge-small-en-v1.5 to all-MiniLM-L6-v2"
                );
                return Some((ConfiguredEmbeddingModel::AllMiniLmL6V2, Mutex::new(model)));
            }
        }

        tracing::error!(
            cache_dir = %cache_dir.display(),
            "CRITICAL: FastEmbed neural model failed to initialize. Falling back to FNV-1a feature hashing. Semantic vector search is degraded!"
        );
        None
    },
);

/// A hybrid embedding engine that produces fixed-dimension (384) vectors from text.
///
/// Features:
/// - Primary: In-process quantized ONNX neural embedding model (`bge-small-en-v1.5` or
///   `all-MiniLM-L6-v2`) via `fastembed-rs`. Runs 100% locally on CPU SIMD with zero cloud API costs.
/// - Fallback: Deterministic feature hashing (random indexing) with TF-IDF term weighting.
///   Ensures 100% availability in offline, test, or constrained environments.
///
/// # Invariants
/// The returned embedding is always of length `EMBEDDING_DIM` (384) and L2-normalized.
#[derive(Debug, Clone, Copy)]
pub struct EmbeddingEngine {
    dim: usize,
}

impl Default for EmbeddingEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl EmbeddingEngine {
    /// Constructs a new `EmbeddingEngine`.
    pub fn new() -> Self {
        // Force lazy initialization on startup
        let _ = &*FASTEMBED_MODEL;
        Self { dim: EMBEDDING_DIM }
    }

    /// Returns `true` if an underlying ONNX neural model (`bge-small-en-v1.5` or
    /// `all-MiniLM-L6-v2`) is active, or `false` if falling back to deterministic FNV-1a hashing.
    pub fn is_neural(&self) -> bool {
        FASTEMBED_MODEL.is_some()
    }

    /// Returns the active embedding model identifier (`BGE_SMALL_EMBEDDING_MODEL` or
    /// `DEFAULT_EMBEDDING_MODEL` when an ONNX neural model is loaded, or
    /// `HASH_FALLBACK_EMBEDDING_MODEL` when falling back to deterministic FNV-1a hashing).
    ///
    /// // ARCH: ARCHITECTURE.md §8 Vector DB Rules — prevents silent mixing of neural and
    /// // hash-projection vectors under the same model identifier.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn active_model_name(&self) -> &'static str {
        match &*FASTEMBED_MODEL {
            Some((configured, _)) => configured.as_model_name(),
            None => HASH_FALLBACK_EMBEDDING_MODEL,
        }
    }

    /// Returns the version string for the active embedding model.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn active_model_version(&self) -> &'static str {
        if self.is_neural() {
            DEFAULT_MODEL_VERSION
        } else {
            "1.0"
        }
    }

    /// Embed a single passage/text string into a fixed-dimension f32 vector.
    pub fn embed(&self, text: &str) -> Vec<f32> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return vec![0.0; self.dim];
        }

        // 1. Try local neural embedding via fastembed if available
        if let Some((_, ref mutex)) = *FASTEMBED_MODEL {
            let mut model = match mutex.lock() {
                Ok(guard) => guard,
                Err(poisoned) => {
                    tracing::warn!("FASTEMBED_MODEL mutex was poisoned; recovering inner guard");
                    poisoned.into_inner()
                }
            };
            if let Ok(mut embeddings) = model.embed(vec![trimmed], None) {
                if let Some(mut vec) = embeddings.pop() {
                    if vec.len() == self.dim {
                        l2_normalize(&mut vec);
                        return vec;
                    }
                }
            }
        }

        // 2. Fallback to deterministic TF-IDF feature hashing
        self.embed_hash_fallback(trimmed)
    }

    /// Embeds a search query using model-appropriate asymmetric formatting (prepending
    /// `BGE_QUERY_PREFIX` when `bge-small-en-v1.5` is active; trimmed unchanged otherwise).
    ///
    /// // ARCH: ARCHITECTURE.md §3.1, §3.2 — Asymmetric query encoding for BGE passage search.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn embed_query(&self, query: &str) -> Vec<f32> {
        let formatted =
            EmbeddingModelRegistry::format_query_for_model(self.active_model_name(), query);
        self.embed(&formatted)
    }

    /// Embed multiple texts — convenience batch method.
    pub fn embed_batch(&self, texts: &[String]) -> Vec<Vec<f32>> {
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        self.embed_batch_with_model(&refs).0
    }

    /// Embeds a batch of text slices and returns `(vectors, actual_model_name, actual_model_version)`.
    ///
    /// // FIX: M3 — returns the actual model used for the batch so a runtime ONNX failure that
    /// // falls back to FNV-1a hashing stamps `HASH_FALLBACK_EMBEDDING_MODEL` rather than neural.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn embed_batch_with_model(
        &self,
        texts: &[&str],
    ) -> (Vec<Vec<f32>>, &'static str, &'static str) {
        if texts.is_empty() {
            return (
                Vec::new(),
                self.active_model_name(),
                self.active_model_version(),
            );
        }

        if let Some((configured, ref mutex)) = *FASTEMBED_MODEL {
            let mut model = match mutex.lock() {
                Ok(guard) => guard,
                Err(poisoned) => {
                    tracing::warn!("FASTEMBED_MODEL mutex was poisoned; recovering inner guard");
                    poisoned.into_inner()
                }
            };
            if let Ok(embeddings) = model.embed(texts.to_vec(), None) {
                if embeddings.len() == texts.len() && embeddings.iter().all(|v| v.len() == self.dim)
                {
                    let normalized = embeddings
                        .into_iter()
                        .map(|mut v| {
                            l2_normalize(&mut v);
                            v
                        })
                        .collect();
                    return (
                        normalized,
                        configured.as_model_name(),
                        DEFAULT_MODEL_VERSION,
                    );
                }
            }
            tracing::warn!(
                "FastEmbed neural batch embedding failed at runtime; falling back to FNV-1a hash vectors"
            );
        }

        let fallback = texts.iter().map(|t| self.embed_hash_fallback(t)).collect();
        (fallback, HASH_FALLBACK_EMBEDDING_MODEL, "1.0")
    }

    /// Deterministic FNV-1a hash projection fallback.
    fn embed_hash_fallback(&self, text: &str) -> Vec<f32> {
        let tokens = tokenize(text);
        if tokens.is_empty() {
            return vec![0.0; self.dim];
        }

        // Count term frequencies
        let mut tf: HashMap<&str, f32> = HashMap::new();
        for token in &tokens {
            *tf.entry(token.as_str()).or_default() += 1.0;
        }

        // Normalize TF by total token count
        let total = tokens.len() as f32;
        for v in tf.values_mut() {
            *v /= total;
        }

        // Build embedding via feature hashing (random indexing)
        let mut embedding = vec![0.0f32; self.dim];
        for (token, weight) in &tf {
            let hash = stable_hash(token);
            let idx = (hash as usize) % self.dim;
            // Use sign from second hash to reduce collision bias
            let sign = if stable_hash_secondary(token).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            embedding[idx] += weight * sign;
        }

        // L2 normalize for cosine similarity compatibility
        l2_normalize(&mut embedding);
        embedding
    }
}

/// Compute cosine similarity between two L2-normalized vectors.
/// Returns value in [-1.0, 1.0] where 1.0 = identical.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    crate::utils::math::OryxVectorMath::compute_unit_dot_similarity(a, b)
}

/// Converts a raw cross-encoder logit score into `(0.0, 1.0)` via monotonic logistic sigmoid.
///
/// # Panics
/// Never.
#[must_use]
pub fn sigmoid_logit(logit: f32) -> f32 {
    if !logit.is_finite() {
        return 0.0;
    }
    1.0 / (1.0 + (-logit.clamp(-30.0, 30.0)).exp())
}

/// Globally shared optional in-process ONNX cross-encoder reranker (`BAAI/bge-reranker-base`).
static FASTEMBED_RERANKER: LazyLock<Option<Mutex<TextRerank>>> = LazyLock::new(|| {
    let cache_dir = resolve_fastembed_cache_dir();
    if !EmbeddingModelRegistry::should_enable_reranker(&cache_dir) {
        tracing::debug!(
            cache_dir = %cache_dir.display(),
            "Cross-encoder reranker disabled or local cache absent; skipping initialization to avoid network download"
        );
        return None;
    }

    let model = RerankerModel::BGERerankerBase;
    let options = RerankInitOptions::new(model.clone())
        .with_cache_dir(cache_dir.clone())
        .with_show_download_progress(false);

    match TextRerank::try_new(options) {
        Ok(reranker) => {
            tracing::info!(
                cache_dir = %cache_dir.display(),
                model = %model,
                "FastEmbed ONNX cross-encoder reranker initialized successfully"
            );
            Some(Mutex::new(reranker))
        }
        Err(err) => {
            tracing::warn!(
                cache_dir = %cache_dir.display(),
                error = %err,
                "FastEmbed cross-encoder reranker failed to initialize; falling back to RRF"
            );
            None
        }
    }
});

/// Optional in-process ONNX cross-encoder reranker (`BAAI/bge-reranker-base`) via `fastembed`.
///
/// Activates automatically when the local model cache is already present (unless explicitly
/// disabled via `ORYX_ENABLE_RERANKER=0`/`false`), ensuring offline tests and CI never initiate
/// network downloads. When disabled or unavailable, [`OryxReranker::rerank`] returns `None` so
/// callers fall back cleanly to hybrid RRF ranking.
///
/// // ARCH: ARCHITECTURE.md §3.2, §6 — Cross-encoder reranking stage for Cloud & Local RAG.
#[derive(Debug, Clone, Copy, Default)]
pub struct OryxReranker;

impl OryxReranker {
    /// Constructs a new [`OryxReranker`] handle, triggering lazy environment/cache inspection.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn new() -> Self {
        let _ = &*FASTEMBED_RERANKER;
        Self
    }

    /// Returns `true` when the in-process ONNX cross-encoder model is initialized and ready.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn is_active(&self) -> bool {
        FASTEMBED_RERANKER.is_some()
    }

    /// Reranks `documents` against `query` using the local ONNX cross-encoder.
    ///
    /// Returns `None` when the reranker is disabled, uncached, `query` is blank, `documents`
    /// is empty, or runtime inference fails—allowing seamless fallback to RRF ordering.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn rerank(&self, query: &str, documents: &[&str]) -> Option<Vec<RerankResult>> {
        let trimmed = query.trim();
        if trimmed.is_empty() || documents.is_empty() {
            return None;
        }
        let mutex = FASTEMBED_RERANKER.as_ref()?;
        let mut model = match mutex.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!("OryxReranker mutex was poisoned; recovering inner guard");
                poisoned.into_inner()
            }
        };
        match model.rerank(trimmed, documents, false, Some(32)) {
            Ok(results) => Some(results),
            Err(err) => {
                tracing::warn!(error = %err, "Cross-encoder reranking failed; falling back to RRF");
                None
            }
        }
    }
}

// ── Internals ──────────────────────────────────────────────────────────────

/// Simple whitespace + punctuation tokenizer with lowercasing and stop-word removal.
fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|s| !s.is_empty() && s.len() > 1)
        .filter(|s| !is_stop_word(s))
        .map(|s| s.to_string())
        .collect()
}

/// Deterministic hash function (FNV-1a) for stable cross-session consistency.
fn stable_hash(s: &str) -> u64 {
    crate::utils::hash::OryxHasher::compute_fnv1a_primary_u64(s)
}

/// Secondary hash for sign determination (different seed).
fn stable_hash_secondary(s: &str) -> u64 {
    crate::utils::hash::OryxHasher::compute_fnv1a_secondary_u64(s)
}

/// L2 normalize a vector in-place.
fn l2_normalize(v: &mut [f32]) {
    crate::utils::math::OryxVectorMath::normalize_l2_in_place(v);
}

/// Minimal English stop-word set.
fn is_stop_word(s: &str) -> bool {
    matches!(
        s,
        "the"
            | "is"
            | "at"
            | "in"
            | "on"
            | "of"
            | "to"
            | "a"
            | "an"
            | "and"
            | "or"
            | "it"
            | "by"
            | "as"
            | "be"
            | "do"
            | "if"
            | "so"
            | "we"
            | "he"
            | "up"
            | "no"
            | "my"
            | "me"
            | "am"
            | "was"
            | "are"
            | "has"
            | "had"
            | "not"
            | "but"
            | "for"
            | "this"
            | "that"
            | "with"
            | "from"
            | "they"
            | "been"
            | "have"
            | "its"
            | "will"
            | "would"
            | "could"
            | "should"
            | "their"
            | "what"
            | "which"
            | "when"
            | "where"
            | "how"
            | "who"
            | "whom"
            | "than"
            | "then"
            | "these"
            | "those"
            | "each"
            | "every"
            | "all"
            | "both"
            | "few"
            | "more"
            | "most"
            | "other"
            | "some"
            | "such"
            | "only"
            | "own"
            | "into"
            | "over"
            | "after"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embed_produces_correct_dim() {
        let engine = EmbeddingEngine::new();
        let vec = engine.embed("hello world this is a test");
        assert_eq!(vec.len(), EMBEDDING_DIM);
    }

    #[test]
    fn test_embed_is_deterministic() {
        let engine = EmbeddingEngine::new();
        let v1 = engine.embed("medical diagnosis for patient");
        let v2 = engine.embed("medical diagnosis for patient");
        assert_eq!(v1, v2);
    }

    #[test]
    fn test_similar_texts_have_higher_similarity() {
        let engine = EmbeddingEngine::new();
        let v1 = engine.embed("machine learning deep neural network");
        let v2 = engine.embed("deep learning neural network model");
        let v3 = engine.embed("chocolate cake baking recipe ingredients");
        let sim_related = cosine_similarity(&v1, &v2);
        let sim_unrelated = cosine_similarity(&v1, &v3);
        assert!(sim_related > sim_unrelated);
    }

    #[test]
    fn test_empty_text_produces_zero_vector() {
        let engine = EmbeddingEngine::new();
        let vec = engine.embed("");
        assert!(vec.iter().all(|x| *x == 0.0));
    }

    #[test]
    fn test_cosine_similarity_self() {
        let engine = EmbeddingEngine::new();
        let v = engine.embed("test sentence for similarity");
        let sim = cosine_similarity(&v, &v);
        assert!((sim - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_is_neural_engine_active() {
        let engine = EmbeddingEngine::new();
        // Since .fastembed_cache exists in the workspace, neural model must initialize
        assert!(
            engine.is_neural(),
            "Expected FastEmbed neural model to be active"
        );
    }

    #[test]
    fn test_cache_dir_resolution_finds_cache() {
        let cache_dir = resolve_fastembed_cache_dir();
        assert!(
            cache_dir.exists(),
            "Expected resolved cache dir {:?} to exist",
            cache_dir
        );
    }

    #[test]
    fn test_reranker_disabled_or_uncached_falls_back_cleanly() {
        let temp_cache =
            std::env::temp_dir().join(format!("oryx_rerank_cache_check_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_cache).expect("create temp dir");
        assert!(!EmbeddingModelRegistry::has_local_reranker_cache(
            &temp_cache,
            &RerankerModel::BGERerankerBase
        ));

        // Even if a snapshot exists, missing refs/main must return false.
        let repo_dir = temp_cache.join("models--BAAI--bge-reranker-base");
        let snap_dir = repo_dir.join("snapshots").join("rev123");
        std::fs::create_dir_all(snap_dir.join("onnx")).expect("create onnx dir");
        std::fs::write(snap_dir.join("onnx/model.onnx"), b"stub").expect("write model");
        for f in [
            "tokenizer.json",
            "config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ] {
            std::fs::write(snap_dir.join(f), b"{}").expect("write tok");
        }
        assert!(!EmbeddingModelRegistry::has_local_reranker_cache(
            &temp_cache,
            &RerankerModel::BGERerankerBase
        ));

        // Adding refs/main pointing to rev123 satisfies the strict cache check.
        std::fs::create_dir_all(repo_dir.join("refs")).expect("create refs dir");
        std::fs::write(repo_dir.join("refs/main"), b"rev123\n").expect("write refs/main");
        assert!(EmbeddingModelRegistry::has_local_reranker_cache(
            &temp_cache,
            &RerankerModel::BGERerankerBase
        ));
        let _ = std::fs::remove_dir_all(temp_cache);

        let reranker = OryxReranker::new();
        // Unless explicitly enabled AND cached locally, reranker stays inactive and returns None.
        if !reranker.is_active() {
            assert!(reranker
                .rerank("notice period", &["Notice period is 30 days."])
                .is_none());
        }
        assert!(reranker.rerank("   ", &["doc"]).is_none());
        assert!(reranker.rerank("query", &[]).is_none());
        assert!((sigmoid_logit(0.0) - 0.5).abs() < 1e-6);
    }
}
