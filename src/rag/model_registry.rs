//! Embedding and cross-encoder model registry with offline-safe cache probing.
//!
//! // ARCH: ARCHITECTURE.md §3.1, §3.2 — Manages model selection (`bge-small-en-v1.5` vs
//! // `all-MiniLM-L6-v2`), asymmetric query formatting for BGE passage retrieval, and
//! // offline-safe auto-activation of locally cached `bge-reranker-base`.

use std::path::Path;

use fastembed::{EmbeddingModel, RerankerModel, TextEmbedding, TextRerank};

use super::types::DEFAULT_EMBEDDING_MODEL;

/// Canonical model identifier for the 384-dim, 512-token asymmetric BGE small English v1.5 encoder.
pub const BGE_SMALL_EMBEDDING_MODEL: &str = "bge-small-en-v1.5";

/// Canonical asymmetric retrieval instruction prepended to queries when `bge-small-en-v1.5` is active.
pub const BGE_QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

/// Supported local ONNX dense embedding models (both 384-dim, L2-normalized).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfiguredEmbeddingModel {
    /// `BAAI/bge-small-en-v1.5` (384-dim, 512-token context window, asymmetric query prefix).
    BgeSmallEnV15,
    /// `all-MiniLM-L6-v2` (384-dim, 256-token context window, symmetric encoding).
    AllMiniLmL6V2,
}

impl ConfiguredEmbeddingModel {
    /// Returns the canonical stored model identifier stamped on `rag_chunks.embedding_model`.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub const fn as_model_name(self) -> &'static str {
        match self {
            Self::BgeSmallEnV15 => BGE_SMALL_EMBEDDING_MODEL,
            Self::AllMiniLmL6V2 => DEFAULT_EMBEDDING_MODEL,
        }
    }

    /// Maps this configured variant to its corresponding `fastembed::EmbeddingModel`.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub const fn as_fastembed_model(self) -> EmbeddingModel {
        match self {
            Self::BgeSmallEnV15 => EmbeddingModel::BGESmallENV15,
            Self::AllMiniLmL6V2 => EmbeddingModel::AllMiniLML6V2,
        }
    }
}

/// Stateless registry resolving active neural embedding and reranker models without unexpected downloads.
///
/// // ARCH: ARCHITECTURE.md §3.1, §3.2 — Guarantees deterministic model resolution across offline,
/// // CI, and production environments while enabling zero-network upgrades once models are cached.
#[derive(Debug, Clone, Copy, Default)]
pub struct EmbeddingModelRegistry;

impl EmbeddingModelRegistry {
    /// Resolves the preferred dense embedding model for `cache_dir`.
    ///
    /// Resolution order:
    /// 1. `ORYX_EMBEDDING_MODEL` env var (`"bge-small-en-v1.5"` / `"bge"` → [`ConfiguredEmbeddingModel::BgeSmallEnV15`];
    ///    `"all-minilm-l6-v2"` / `"minilm"` → [`ConfiguredEmbeddingModel::AllMiniLmL6V2`]).
    /// 2. When unset/blank: selects [`ConfiguredEmbeddingModel::BgeSmallEnV15`] iff its local
    ///    `HuggingFace` cache snapshot is already complete under `cache_dir`; otherwise selects
    ///    [`ConfiguredEmbeddingModel::AllMiniLmL6V2`] so offline deployments never trigger
    ///    network downloads or invalidate existing `MiniLM` vectors.
    ///
    /// # Arguments
    /// * `cache_dir` - Resolved `FastEmbed` cache directory.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn resolve_preferred_model(cache_dir: &Path) -> ConfiguredEmbeddingModel {
        let env_val = std::env::var("ORYX_EMBEDDING_MODEL").ok();
        Self::resolve_preferred_model_with_env(cache_dir, env_val.as_deref())
    }

    /// Deterministic testable core for [`Self::resolve_preferred_model`].
    fn resolve_preferred_model_with_env(
        cache_dir: &Path,
        env_override: Option<&str>,
    ) -> ConfiguredEmbeddingModel {
        if let Some(raw) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
            match raw.to_ascii_lowercase().as_str() {
                "bge-small-en-v1.5" | "baai/bge-small-en-v1.5" | "bge" => {
                    return ConfiguredEmbeddingModel::BgeSmallEnV15;
                }
                "all-minilm-l6-v2" | "minilm" => {
                    return ConfiguredEmbeddingModel::AllMiniLmL6V2;
                }
                other => {
                    tracing::warn!(
                        oryx_embedding_model = %other,
                        "Unrecognized ORYX_EMBEDDING_MODEL value; falling back to local cache detection"
                    );
                }
            }
        }

        if Self::has_local_embedding_cache(cache_dir, ConfiguredEmbeddingModel::BgeSmallEnV15) {
            ConfiguredEmbeddingModel::BgeSmallEnV15
        } else {
            ConfiguredEmbeddingModel::AllMiniLmL6V2
        }
    }

    /// Returns `true` iff `cache_dir` already contains a complete local `refs/main` snapshot
    /// (`model_file`, `additional_files`, and tokenizer/config JSONs) for `model`.
    ///
    /// # Arguments
    /// * `cache_dir` - Resolved `FastEmbed` cache directory.
    /// * `model` - Target embedding model variant.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn has_local_embedding_cache(cache_dir: &Path, model: ConfiguredEmbeddingModel) -> bool {
        let fe_model = model.as_fastembed_model();
        let Ok(model_info) = TextEmbedding::get_model_info(&fe_model) else {
            return false;
        };
        has_local_snapshot_files(
            cache_dir,
            &model_info.model_code,
            &model_info.model_file,
            &model_info.additional_files,
        )
    }

    /// Returns `true` iff `cache_dir` already contains a complete local `refs/main` snapshot
    /// for cross-encoder reranker `model`.
    ///
    /// # Arguments
    /// * `cache_dir` - Resolved `FastEmbed` cache directory.
    /// * `model` - `FastEmbed` reranker model descriptor.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn has_local_reranker_cache(cache_dir: &Path, model: &RerankerModel) -> bool {
        let model_info = TextRerank::get_model_info(model);
        has_local_snapshot_files(
            cache_dir,
            &model_info.model_code,
            &model_info.model_file,
            &model_info.additional_files,
        )
    }

    /// Formats a search query according to the active embedding model's encoding contract.
    ///
    /// Prepends [`BGE_QUERY_PREFIX`] when `model_name == BGE_SMALL_EMBEDDING_MODEL` (unless already
    /// prefixed) and returns the trimmed query unchanged for symmetric models (`all-MiniLM-L6-v2`,
    /// `fnv1a-hash-384`). Blank queries always return an empty string.
    ///
    /// # Arguments
    /// * `model_name` - Active embedding model identifier.
    /// * `query` - Raw user search query.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn format_query_for_model(model_name: &str, query: &str) -> String {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return String::new();
        }
        if model_name.trim() == BGE_SMALL_EMBEDDING_MODEL {
            if trimmed.starts_with(BGE_QUERY_PREFIX) {
                trimmed.to_string()
            } else {
                format!("{BGE_QUERY_PREFIX}{trimmed}")
            }
        } else {
            trimmed.to_string()
        }
    }

    /// Determines whether the ONNX cross-encoder reranker (`BAAI/bge-reranker-base`) should
    /// initialize without risking network downloads.
    ///
    /// Rules:
    /// - Returns `false` if `ORYX_ENABLE_RERANKER` is explicitly `"0"` or `"false"`.
    /// - Returns `true` if `ORYX_ENABLE_RERANKER` is `"1"`/`"true"` AND the local reranker cache exists.
    /// - Returns `true` if `ORYX_ENABLE_RERANKER` is unset AND the local reranker cache is already present.
    /// - Otherwise returns `false` (never initiates network downloads in offline/CI environments).
    ///
    /// # Arguments
    /// * `cache_dir` - Resolved `FastEmbed` cache directory.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn should_enable_reranker(cache_dir: &Path) -> bool {
        let env_val = std::env::var("ORYX_ENABLE_RERANKER").ok();
        Self::should_enable_reranker_with_env(cache_dir, env_val.as_deref())
    }

    /// Deterministic testable core for [`Self::should_enable_reranker`].
    fn should_enable_reranker_with_env(cache_dir: &Path, env_override: Option<&str>) -> bool {
        let cached = Self::has_local_reranker_cache(cache_dir, &RerankerModel::BGERerankerBase);
        match env_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("0" | "false") => false,
            Some("1" | "true") | None => cached,
            Some(other) => {
                tracing::warn!(
                    oryx_enable_reranker = %other,
                    "Unrecognized ORYX_ENABLE_RERANKER value; disabling reranker"
                );
                false
            }
        }
    }
}

/// Validates that `cache_dir/models--<org>--<repo>/refs/main` resolves to an on-disk snapshot
/// containing `model_file`, `additional_files`, and required tokenizer/config JSON files.
fn has_local_snapshot_files(
    cache_dir: &Path,
    model_code: &str,
    model_file: &str,
    additional_files: &[String],
) -> bool {
    let repo_dir = cache_dir.join(format!("models--{}", model_code.replace('/', "--")));
    let refs_main = repo_dir.join("refs").join("main");
    let Ok(rev_raw) = std::fs::read_to_string(&refs_main) else {
        return false;
    };
    let rev = rev_raw.trim();
    if rev.is_empty() || rev == "." || rev == ".." || rev.contains('/') || rev.contains('\\') {
        return false;
    }

    let snap = repo_dir.join("snapshots").join(rev);
    if !snap.is_dir() {
        return false;
    }

    let has_model =
        snap.join(model_file).exists() && additional_files.iter().all(|f| snap.join(f).exists());
    let has_tokenizer = [
        "tokenizer.json",
        "config.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
    ]
    .iter()
    .all(|f| snap.join(f).exists());

    has_model && has_tokenizer
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::types::HASH_FALLBACK_EMBEDDING_MODEL;
    use std::path::PathBuf;

    fn create_temp_cache_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("oryx_registry_{tag}_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create temp cache dir");
        dir
    }

    fn write_stub_snapshot(cache_dir: &Path, model_code: &str, model_file: &str, rev: &str) {
        let repo_dir = cache_dir.join(format!("models--{}", model_code.replace('/', "--")));
        let snap_dir = repo_dir.join("snapshots").join(rev);
        let model_path = snap_dir.join(model_file);
        if let Some(parent) = model_path.parent() {
            std::fs::create_dir_all(parent).expect("create model parent dir");
        }
        std::fs::write(&model_path, b"onnx-stub").expect("write model stub");
        for f in [
            "tokenizer.json",
            "config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ] {
            std::fs::write(snap_dir.join(f), b"{}").expect("write tokenizer stub");
        }
        std::fs::create_dir_all(repo_dir.join("refs")).expect("create refs dir");
        std::fs::write(repo_dir.join("refs/main"), format!("{rev}\n")).expect("write refs/main");
    }

    #[test]
    fn resolve_preferred_model_respects_env_and_cache() {
        let empty_cache = create_temp_cache_dir("empty_embed");
        // Uncached + unset env -> AllMiniLmL6V2 (offline safe)
        assert_eq!(
            EmbeddingModelRegistry::resolve_preferred_model_with_env(&empty_cache, None),
            ConfiguredEmbeddingModel::AllMiniLmL6V2
        );
        // Explicit env overrides work regardless of cache presence
        assert_eq!(
            EmbeddingModelRegistry::resolve_preferred_model_with_env(&empty_cache, Some("bge")),
            ConfiguredEmbeddingModel::BgeSmallEnV15
        );
        assert_eq!(
            EmbeddingModelRegistry::resolve_preferred_model_with_env(
                &empty_cache,
                Some("bge-small-en-v1.5")
            ),
            ConfiguredEmbeddingModel::BgeSmallEnV15
        );
        assert_eq!(
            EmbeddingModelRegistry::resolve_preferred_model_with_env(&empty_cache, Some("minilm")),
            ConfiguredEmbeddingModel::AllMiniLmL6V2
        );
        assert_eq!(
            EmbeddingModelRegistry::resolve_preferred_model_with_env(
                &empty_cache,
                Some("all-minilm-l6-v2")
            ),
            ConfiguredEmbeddingModel::AllMiniLmL6V2
        );

        // Once BGE snapshot is cached locally, unset env automatically upgrades to BgeSmallEnV15
        let bge_info =
            TextEmbedding::get_model_info(&EmbeddingModel::BGESmallENV15).expect("BGE model info");
        write_stub_snapshot(
            &empty_cache,
            &bge_info.model_code,
            &bge_info.model_file,
            "rev_bge",
        );
        assert!(EmbeddingModelRegistry::has_local_embedding_cache(
            &empty_cache,
            ConfiguredEmbeddingModel::BgeSmallEnV15
        ));
        assert_eq!(
            EmbeddingModelRegistry::resolve_preferred_model_with_env(&empty_cache, None),
            ConfiguredEmbeddingModel::BgeSmallEnV15
        );
        // Explicit MiniLM override still wins over cached BGE
        assert_eq!(
            EmbeddingModelRegistry::resolve_preferred_model_with_env(&empty_cache, Some("minilm")),
            ConfiguredEmbeddingModel::AllMiniLmL6V2
        );

        let _ = std::fs::remove_dir_all(&empty_cache);
    }

    #[test]
    fn has_local_embedding_cache_rejects_traversal_refs() {
        let dir = create_temp_cache_dir("traversal");
        let bge_info =
            TextEmbedding::get_model_info(&EmbeddingModel::BGESmallENV15).expect("BGE model info");
        write_stub_snapshot(
            &dir,
            &bge_info.model_code,
            &bge_info.model_file,
            "valid_rev",
        );
        let repo_dir = dir.join(format!(
            "models--{}",
            bge_info.model_code.replace('/', "--")
        ));
        std::fs::write(repo_dir.join("refs/main"), b"../escape\n").expect("write bad rev");

        assert!(!EmbeddingModelRegistry::has_local_embedding_cache(
            &dir,
            ConfiguredEmbeddingModel::BgeSmallEnV15
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_query_for_model_applies_asymmetric_bge_prefix_idempotently() {
        let q = "  What is the indemnification cap?  ";
        let expected_bge = format!("{BGE_QUERY_PREFIX}What is the indemnification cap?");
        assert_eq!(
            EmbeddingModelRegistry::format_query_for_model(BGE_SMALL_EMBEDDING_MODEL, q),
            expected_bge
        );
        // Idempotent when already prefixed
        assert_eq!(
            EmbeddingModelRegistry::format_query_for_model(
                BGE_SMALL_EMBEDDING_MODEL,
                &expected_bge
            ),
            expected_bge
        );
        // Symmetric models return trimmed query unchanged
        assert_eq!(
            EmbeddingModelRegistry::format_query_for_model(DEFAULT_EMBEDDING_MODEL, q),
            "What is the indemnification cap?"
        );
        assert_eq!(
            EmbeddingModelRegistry::format_query_for_model(HASH_FALLBACK_EMBEDDING_MODEL, q),
            "What is the indemnification cap?"
        );
        // Blank query stays blank
        assert_eq!(
            EmbeddingModelRegistry::format_query_for_model(BGE_SMALL_EMBEDDING_MODEL, "   "),
            ""
        );
    }

    #[test]
    fn should_enable_reranker_gates_on_env_and_local_cache() {
        let dir = create_temp_cache_dir("reranker");
        // Without cache, reranker stays off even when env is "1" or unset
        assert!(!EmbeddingModelRegistry::should_enable_reranker_with_env(
            &dir, None
        ));
        assert!(!EmbeddingModelRegistry::should_enable_reranker_with_env(
            &dir,
            Some("1")
        ));
        assert!(!EmbeddingModelRegistry::should_enable_reranker_with_env(
            &dir,
            Some("true")
        ));
        assert!(!EmbeddingModelRegistry::should_enable_reranker_with_env(
            &dir,
            Some("0")
        ));

        // Seed local reranker cache
        let rerank_info = TextRerank::get_model_info(&RerankerModel::BGERerankerBase);
        write_stub_snapshot(
            &dir,
            &rerank_info.model_code,
            &rerank_info.model_file,
            "rev_rerank",
        );

        // Cached + unset env => auto-activates!
        assert!(EmbeddingModelRegistry::should_enable_reranker_with_env(
            &dir, None
        ));
        // Cached + explicit true/1 => active
        assert!(EmbeddingModelRegistry::should_enable_reranker_with_env(
            &dir,
            Some("1")
        ));
        assert!(EmbeddingModelRegistry::should_enable_reranker_with_env(
            &dir,
            Some("true")
        ));
        // Cached + explicit 0/false => stays disabled
        assert!(!EmbeddingModelRegistry::should_enable_reranker_with_env(
            &dir,
            Some("0")
        ));
        assert!(!EmbeddingModelRegistry::should_enable_reranker_with_env(
            &dir,
            Some("false")
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
