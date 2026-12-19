//! Local offline-first RAG engine (`src/rag/local.rs`).
//!
//! Implements `ARCHITECTURE.md` §2.1 (Ask RAG Data Source Boundary — Own Data):
//! - Incremental folder indexing using `(mtime_secs, file_size)` fast-path + SHA-256
//!   deduplication persisted locally in `.rag_local_index.json`.
//! - Local-only extraction for `.pdf` (`pdf-extract`), `.docx` (`zip` + `xml-rs`),
//!   `.csv`/`.tsv`/`.xlsx`/`.pptx` (`rag::extractors`), and UTF-8 `.txt`/`.md` documents,
//!   bounded by 50 MiB raw size and 20 MiB extracted text.
//! - Hybrid search combining `all-MiniLM-L6-v2` ONNX embeddings (`EmbeddingEngine`)
//!   with BM25 lexical scoring via Reciprocal Rank Fusion (RRF, `k = 60.0`).
//! - Strict JSON IPC request/response contracts with zero cloud egress.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{BufReader, Cursor};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use xml::reader::{EventReader, XmlEvent};
use zip::ZipArchive;

use super::embed_cache::EmbeddingWindowBudget;
use super::embeddings::{cosine_similarity, sigmoid_logit, EmbeddingEngine, OryxReranker};
use super::extractors;
use super::model_registry::BGE_SMALL_EMBEDDING_MODEL;
use super::types::{
    SourceReliability, VerificationStatus, DEFAULT_EMBEDDING_MODEL, EMBEDDING_DIM,
    HASH_FALLBACK_EMBEDDING_MODEL,
};
use crate::utils::chunker::{ChunkingOptions, OryxTextChunker};
use crate::utils::{hash::OryxHasher, math::OryxVectorMath};

/// Returns `true` when `model_name` identifies a neural ONNX embedding model (`all-MiniLM-L6-v2`
/// or `bge-small-en-v1.5`) whose vectors must never be overwritten by hash fallback.
fn is_neural_model_name(model_name: &str) -> bool {
    matches!(
        model_name,
        DEFAULT_EMBEDDING_MODEL | BGE_SMALL_EMBEDDING_MODEL
    )
}

/// Builds [`ChunkingOptions`] sized to the active embedding model's safe word window.
fn chunking_options_for_model(model_name: &str) -> ChunkingOptions {
    let target_words = EmbeddingWindowBudget::max_chunk_words_for_model(model_name).max(1);
    let max_words = target_words
        .saturating_add(target_words / 5)
        .max(target_words);
    let overlap_words = (target_words / 5).min(target_words / 2);
    ChunkingOptions {
        target_words,
        max_words,
        overlap_words,
        min_chunk_words: 12,
    }
}

/// Maximum supported local document size (50 MiB).
pub const MAX_LOCAL_FILE_BYTES: u64 = 50 * 1024 * 1024;
/// Maximum allowed extracted text size (20 MiB) before chunking and embedding.
pub const MAX_EXTRACTED_TEXT_BYTES: usize = 20 * 1024 * 1024;
/// Maximum allowed decompressed size for `word/document.xml` (16 MiB) to prevent decompression bombs.
pub const MAX_DOCX_XML_BYTES: u64 = 16 * 1024 * 1024;
/// Default supported local document extensions.
pub const DEFAULT_LOCAL_EXTENSIONS: [&str; 8] = [
    ".pdf", ".docx", ".txt", ".md", ".csv", ".tsv", ".xlsx", ".pptx",
];
/// Default index filename stored inside the watched folder.
pub const DEFAULT_INDEX_FILENAME: &str = ".rag_local_index.json";

/// Errors returned by local folder indexing and retrieval operations.
#[derive(Debug, Error)]
pub enum LocalRagError {
    /// Invalid request contract (empty query, unsupported extension, or invalid `top_k`).
    #[error("validation error: {0}")]
    Validation(String),
    /// Filesystem I/O failure when scanning, reading, or persisting the local index.
    #[error("local filesystem error: {0}")]
    Io(#[from] std::io::Error),
    /// Failed to parse or serialize local index JSON or IPC JSON.
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    /// Failed to extract text from a `.pdf` or `.docx` document.
    #[error("document extraction error ({path}): {reason}")]
    Extraction { path: String, reason: String },
}

fn default_top_k() -> usize {
    5
}

fn default_extensions() -> Vec<String> {
    DEFAULT_LOCAL_EXTENSIONS
        .iter()
        .map(|ext| (*ext).to_string())
        .collect()
}

/// Strict JSON IPC request accepted by `POST http://127.0.0.1:49152/retrieve` and `--stdin`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct LocalRetrieveRequest {
    /// Natural-language search query.
    pub query: String,
    /// Maximum number of top chunks to return (clamped to `1..=50`).
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    /// Allowed file extensions (supported: `.pdf`, `.docx`, `.txt`, `.md`).
    #[serde(default = "default_extensions")]
    pub file_extensions: Vec<String>,
}

/// A single retrieved local document chunk adhering to the strict JSON IPC response contract.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LocalRetrievedChunk {
    /// Relative filename inside the watched folder.
    pub source_file: String,
    /// Normalized lowercase extension (`.pdf` or `.docx`).
    pub file_extension: String,
    /// 1-based page number (or inferred section page for `.docx`).
    pub page_number: u32,
    /// 0-based chunk index within the document.
    pub chunk_index: usize,
    /// Normalized hybrid RRF relevance score.
    pub score: f32,
    /// Extracted chunk text.
    pub content: String,
    /// Active section heading detected for this chunk, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section_title: Option<String>,
    /// Source reliability tier inferred from filename/content cues.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_reliability: Option<SourceReliability>,
    /// Verification status inferred from filename/content cues.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification_status: Option<VerificationStatus>,
}

/// Strict JSON IPC response returned by `POST http://127.0.0.1:49152/retrieve` and `--stdin`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LocalRetrieveResponse {
    /// Status indicator (`"ok"`).
    pub status: String,
    /// Echoed query string.
    pub query: String,
    /// Ranked top-$k$ retrieved chunks.
    pub chunks: Vec<LocalRetrievedChunk>,
    /// Count of files currently indexed locally.
    pub indexed_files: usize,
    /// Query latency in milliseconds.
    pub latency_ms: u64,
}

/// Companion health response returned by `GET http://127.0.0.1:49152/health`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LocalHealthResponse {
    /// Status indicator (`"ok"`).
    pub status: String,
    /// Absolute or configured path of the watched local folder.
    pub watched_dir: String,
    /// Number of indexed local files.
    pub indexed_files: usize,
    /// Total number of indexed chunks.
    pub indexed_chunks: usize,
    /// Whether the ONNX `all-MiniLM-L6-v2` neural model is active.
    pub neural_embeddings: bool,
    /// Supported file extensions.
    pub extensions: Vec<String>,
}

/// Summary of an incremental folder synchronization pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SyncSummary {
    /// Number of files newly parsed and embedded.
    pub indexed: usize,
    /// Number of unchanged files skipped via SHA-256 match.
    pub skipped_unchanged: usize,
    /// Number of deleted files removed from the local index.
    pub removed: usize,
    /// Number of files that failed extraction (logged and skipped).
    pub failed: usize,
}

/// Persisted local index schema stored on disk (`.rag_local_index.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalIndexStore {
    /// Schema version for forward compatibility.
    pub schema_version: u32,
    /// Embedding model identifier (`all-MiniLM-L6-v2`).
    pub embedding_model: String,
    /// Expected vector dimensionality (`384`).
    pub embedding_dim: usize,
    /// Map of relative file path -> indexed file metadata and chunks.
    pub files: BTreeMap<String, IndexedLocalFile>,
}

/// Indexed metadata and chunks for a single local file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexedLocalFile {
    /// Relative path inside the watched folder.
    pub source_file: String,
    /// Lowercase file extension (`.pdf`, `.docx`, `.txt`, or `.md`).
    pub file_extension: String,
    /// Hex-encoded SHA-256 digest of raw file bytes.
    pub sha256: String,
    /// Last-modified UNIX timestamp in whole seconds from filesystem metadata.
    #[serde(default)]
    pub mtime_secs: Option<u64>,
    /// Raw file size in bytes at the time of indexing.
    #[serde(default)]
    pub file_size: Option<u64>,
    /// Extracted and embedded chunks belonging to this file.
    pub chunks: Vec<IndexedLocalChunk>,
}

/// Stored chunk entry with its L2-normalized embedding vector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexedLocalChunk {
    /// 0-based chunk index inside the file.
    pub chunk_index: usize,
    /// 1-based page number.
    pub page_number: u32,
    /// Chunk text content.
    pub content: String,
    /// L2-normalized 384-dim embedding vector.
    pub embedding: Vec<f32>,
    /// Active section heading detected for this chunk, if any.
    #[serde(default)]
    pub section_title: Option<String>,
    /// Source reliability tier inferred during local indexing.
    #[serde(default)]
    pub source_reliability: Option<SourceReliability>,
    /// Verification status inferred during local indexing.
    #[serde(default)]
    pub verification_status: Option<VerificationStatus>,
}

impl Default for LocalIndexStore {
    fn default() -> Self {
        Self {
            schema_version: 1,
            embedding_model: DEFAULT_EMBEDDING_MODEL.to_string(),
            embedding_dim: EMBEDDING_DIM,
            files: BTreeMap::new(),
        }
    }
}

impl LocalIndexStore {
    /// Loads an existing local index JSON file if present, validating against `DEFAULT_EMBEDDING_MODEL`.
    ///
    /// If the existing index uses a mismatched embedding model or dimension, it is
    /// reset so all documents are cleanly re-embedded under the active contract.
    ///
    /// # Errors
    /// Returns `LocalRagError::Io` or `LocalRagError::Json` if reading or parsing fails.
    pub fn load_or_empty(index_path: &Path) -> Result<Self, LocalRagError> {
        Self::load_or_empty_for_model(index_path, DEFAULT_EMBEDDING_MODEL)
    }

    /// Loads an existing local index JSON file if present, validating against the active model
    /// reported by `embeddings` (`DEFAULT_EMBEDDING_MODEL` or `HASH_FALLBACK_EMBEDDING_MODEL`).
    ///
    /// // FIX: C2 — avoids loading neural vectors when running on hash fallback (or vice versa).
    ///
    /// # Errors
    /// Returns `LocalRagError::Io` or `LocalRagError::Json` if reading or parsing fails.
    pub fn load_or_empty_for_engine(
        index_path: &Path,
        embeddings: &EmbeddingEngine,
    ) -> Result<Self, LocalRagError> {
        Self::load_or_empty_for_model(index_path, embeddings.active_model_name())
    }

    fn load_or_empty_for_model(
        index_path: &Path,
        expected_model: &str,
    ) -> Result<Self, LocalRagError> {
        let mut empty = Self {
            embedding_model: expected_model.to_string(),
            ..Self::default()
        };
        if !index_path.exists() {
            return Ok(empty);
        }
        let raw = fs::read_to_string(index_path)?;
        let parsed: Self = serde_json::from_str(&raw)?;
        if parsed.embedding_dim == EMBEDDING_DIM
            && is_neural_model_name(&parsed.embedding_model)
            && expected_model == HASH_FALLBACK_EMBEDDING_MODEL
        {
            tracing::warn!(
                found_model = %parsed.embedding_model,
                active_model = %expected_model,
                "Active engine is in hash fallback mode; preserving existing neural local index on disk and skipping dense scoring"
            );
            return Ok(parsed);
        }
        if parsed.embedding_model != expected_model || parsed.embedding_dim != EMBEDDING_DIM {
            tracing::warn!(
                found_model = %parsed.embedding_model,
                expected_model = %expected_model,
                found_dim = parsed.embedding_dim,
                "Local index embedding contract changed; resetting index for clean re-embedding"
            );
            empty.embedding_model = expected_model.to_string();
            return Ok(empty);
        }
        Ok(parsed)
    }

    /// Atomically persists the local index JSON file using a temp file + rename.
    ///
    /// # Errors
    /// Returns `LocalRagError::Io` or `LocalRagError::Json` on failure.
    pub fn save_atomic(&self, index_path: &Path) -> Result<(), LocalRagError> {
        if let Some(parent) = index_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string(self)?;
        let tmp_path = index_path.with_extension("json.tmp");
        fs::write(&tmp_path, json.as_bytes())?;
        fs::rename(&tmp_path, index_path)?;
        Ok(())
    }

    /// Total number of chunks currently stored across all indexed files.
    pub fn total_chunks(&self) -> usize {
        self.files.values().map(|f| f.chunks.len()).sum()
    }

    /// Incrementally synchronizes `watched_dir` into this store using SHA-256 deduplication.
    ///
    /// - Never re-parses or re-embeds files whose SHA-256 hash matches the local index.
    /// - Removes entries for files deleted from `watched_dir`.
    /// - Persists `index_path` atomically only when changes occur.
    ///
    /// # Errors
    /// Returns `LocalRagError::Io` if `watched_dir` cannot be traversed or `index_path` cannot be written.
    pub fn sync_folder(
        &mut self,
        watched_dir: &Path,
        index_path: &Path,
        embeddings: &EmbeddingEngine,
    ) -> Result<SyncSummary, LocalRagError> {
        // ARCH: §2.1 — Ensure watched folder exists locally; raw files never leave this host.
        if !watched_dir.exists() {
            fs::create_dir_all(watched_dir)?;
        }

        let discovered = discover_supported_files(watched_dir)?;
        let discovered_set: HashSet<String> =
            discovered.iter().map(|(rel, _, _)| rel.clone()).collect();

        let mut summary = SyncSummary::default();
        let mut dirty = false;

        // FIX: C2 / H1 — Preserve an existing neural index on disk if the engine fell back to hash mode;
        // otherwise stamp active embedding model and purge stale vectors on model upgrade/dim change.
        let active_model = embeddings.active_model_name();
        if self.embedding_dim == EMBEDDING_DIM
            && is_neural_model_name(&self.embedding_model)
            && active_model == HASH_FALLBACK_EMBEDDING_MODEL
        {
            tracing::warn!(
                stored_model = %self.embedding_model,
                active_model = %active_model,
                "Preserving existing neural local index while active engine is in hash fallback mode; skipping sync overwrite"
            );
            return Ok(SyncSummary {
                skipped_unchanged: self.files.len(),
                ..Default::default()
            });
        }
        if self.embedding_model != active_model || self.embedding_dim != EMBEDDING_DIM {
            tracing::warn!(
                previous_model = %self.embedding_model,
                active_model = %active_model,
                "Local index embedding model mismatch during sync; clearing stale vectors"
            );
            self.files.clear();
            self.embedding_model = active_model.to_string();
            self.embedding_dim = EMBEDDING_DIM;
            dirty = true;
        } else {
            self.embedding_model = active_model.to_string();
        }

        // Prune files deleted from disk.
        let stale_keys: Vec<String> = self
            .files
            .keys()
            .filter(|k| !discovered_set.contains(*k))
            .cloned()
            .collect();
        for key in stale_keys {
            self.files.remove(&key);
            summary.removed += 1;
            dirty = true;
        }

        // Process new or modified files.
        for (rel_path, ext, full_path) in discovered {
            let meta = match fs::metadata(&full_path) {
                Ok(m) => m,
                Err(err) => {
                    tracing::warn!(file = %rel_path, error = %err, "Failed to stat local file");
                    summary.failed += 1;
                    continue;
                }
            };
            if meta.len() > MAX_LOCAL_FILE_BYTES {
                tracing::warn!(
                    file = %rel_path,
                    bytes = meta.len(),
                    "Skipping local file exceeding 50 MiB limit"
                );
                summary.failed += 1;
                continue;
            }

            let file_size = Some(meta.len());
            let mtime_secs = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs());

            // ARCH: §2.1 — Fast-path skips disk reads and SHA-256 hashing on periodic polls
            // when both filesystem `mtime_secs` and `file_size` match the persisted index.
            if let Some(existing) = self.files.get(&rel_path) {
                if existing.mtime_secs.is_some()
                    && existing.file_size.is_some()
                    && existing.mtime_secs == mtime_secs
                    && existing.file_size == file_size
                {
                    summary.skipped_unchanged += 1;
                    continue;
                }
            }

            let bytes = match fs::read(&full_path) {
                Ok(b) => b,
                Err(err) => {
                    tracing::warn!(file = %rel_path, error = %err, "Failed to read local file");
                    summary.failed += 1;
                    continue;
                }
            };
            let hash = compute_sha256_hex(&bytes);

            if let Some(existing) = self.files.get_mut(&rel_path) {
                if existing.sha256 == hash {
                    if existing.mtime_secs != mtime_secs || existing.file_size != file_size {
                        existing.mtime_secs = mtime_secs;
                        existing.file_size = file_size;
                        dirty = true;
                    }
                    summary.skipped_unchanged += 1;
                    continue;
                }
            }

            let pages = match extract_document_pages(&ext, &bytes, &rel_path) {
                Ok(p) => p,
                Err(err) => {
                    tracing::warn!(file = %rel_path, error = %err, "Document extraction failed");
                    summary.failed += 1;
                    continue;
                }
            };

            let chunk_opts = chunking_options_for_model(active_model);
            let raw_chunks = OryxTextChunker::chunk_pages(&pages, &rel_path, &chunk_opts);
            if raw_chunks.is_empty() {
                // Store an empty chunk list with SHA-256 so empty files aren't re-parsed every poll.
                self.files.insert(
                    rel_path.clone(),
                    IndexedLocalFile {
                        source_file: rel_path,
                        file_extension: ext,
                        sha256: hash,
                        mtime_secs,
                        file_size,
                        chunks: Vec::new(),
                    },
                );
                summary.indexed += 1;
                dirty = true;
                continue;
            }

            let contextual_texts: Vec<String> = raw_chunks
                .iter()
                .map(|c| {
                    OryxTextChunker::format_contextual_embedding_text(
                        &rel_path,
                        c.section_title.as_deref(),
                        Some(i64::from(c.page_number)),
                        None,
                        &c.content,
                    )
                })
                .collect();
            let text_refs: Vec<&str> = contextual_texts.iter().map(String::as_str).collect();
            let (vectors, batch_model, _) = embeddings.embed_batch_with_model(&text_refs);
            if batch_model != self.embedding_model {
                tracing::warn!(
                    previous_model = %self.embedding_model,
                    actual_model = %batch_model,
                    "Embedding model changed during local sync; purging prior vectors to prevent mixing"
                );
                self.files.clear();
                self.embedding_model = batch_model.to_string();
            }
            let mut indexed_chunks = Vec::with_capacity(raw_chunks.len());
            for (draft, embedding) in raw_chunks.into_iter().zip(vectors) {
                if embedding.len() != EMBEDDING_DIM {
                    continue;
                }
                indexed_chunks.push(IndexedLocalChunk {
                    chunk_index: draft.chunk_index,
                    page_number: draft.page_number,
                    content: draft.content,
                    embedding,
                    section_title: draft.section_title,
                    source_reliability: Some(draft.source_reliability),
                    verification_status: Some(draft.verification_status),
                });
            }

            self.files.insert(
                rel_path.clone(),
                IndexedLocalFile {
                    source_file: rel_path,
                    file_extension: ext,
                    sha256: hash,
                    mtime_secs,
                    file_size,
                    chunks: indexed_chunks,
                },
            );
            summary.indexed += 1;
            dirty = true;
        }

        if dirty {
            self.save_atomic(index_path)?;
        }

        Ok(summary)
    }

    /// Executes hybrid (dense cosine + BM25 lexical via RRF) retrieval over the local index.
    ///
    /// # Errors
    /// Returns `LocalRagError::Validation` if `req.query` is blank or `req.file_extensions`
    /// contains unsupported extensions.
    pub fn retrieve(
        &self,
        req: &LocalRetrieveRequest,
        embeddings: &EmbeddingEngine,
    ) -> Result<LocalRetrieveResponse, LocalRagError> {
        let start = Instant::now();
        let query_trimmed = req.query.trim();
        if query_trimmed.is_empty() {
            return Err(LocalRagError::Validation(
                "query must not be empty".to_string(),
            ));
        }

        let top_k = req.top_k.clamp(1, 50);
        let reranker = OryxReranker::new();
        let rerank_active = reranker.is_active();
        let fetch_top_k = if rerank_active {
            top_k.saturating_mul(3).min(30).max(top_k)
        } else {
            top_k
        };
        let allowed_exts = normalize_extensions(&req.file_extensions)?;

        // Collect candidate chunks filtered by requested file extensions.
        let mut candidates: Vec<(&IndexedLocalFile, &IndexedLocalChunk)> = Vec::new();
        for file in self.files.values() {
            if !allowed_exts.contains(&file.file_extension) {
                continue;
            }
            for chunk in &file.chunks {
                if chunk.embedding.len() != EMBEDDING_DIM {
                    continue;
                }
                candidates.push((file, chunk));
            }
        }

        if candidates.is_empty() {
            return Ok(LocalRetrieveResponse {
                status: "ok".to_string(),
                query: query_trimmed.to_string(),
                chunks: Vec::new(),
                indexed_files: self.files.len(),
                latency_ms: start.elapsed().as_millis() as u64,
            });
        }

        // ARCH: ARCHITECTURE.md §2.1 & §3.2 — Include section_title in BM25 lexical tokens so
        // tabular chunks under headings like "Revenue Breakdown" score cleanly alongside prose.
        let doc_tokens: Vec<Vec<String>> = candidates
            .iter()
            .map(|(_, chunk)| {
                let mut tokens = tokenize_terms(&chunk.content);
                if let Some(sec) = chunk.section_title.as_deref() {
                    tokens.extend(tokenize_terms(sec));
                }
                tokens
            })
            .collect();

        // FIX: C2 — never compare cosine similarity across incompatible vector spaces.
        let dense_enabled = self.embedding_model == embeddings.active_model_name();
        if !dense_enabled {
            tracing::warn!(
                stored_model = %self.embedding_model,
                active_model = %embeddings.active_model_name(),
                "Local index embedding model differs from active engine; skipping dense vector scoring"
            );
        }

        // Support comparison subquery fusion when query asks to compare two subjects.
        let scored_pool: Vec<(usize, f32)> = if let Some(subqueries) =
            OryxTextChunker::extract_comparison_subqueries(query_trimmed)
        {
            let per_sub_limit = fetch_top_k.saturating_mul(2).max(4);
            let mut best_by_cand: HashMap<usize, f32> = HashMap::new();
            for subq in &subqueries {
                for (cand_idx, score) in score_local_candidates(
                    subq,
                    &candidates,
                    &doc_tokens,
                    *embeddings,
                    dense_enabled,
                )
                .into_iter()
                .take(per_sub_limit)
                {
                    best_by_cand
                        .entry(cand_idx)
                        .and_modify(|existing| {
                            if score > *existing {
                                *existing = score;
                            }
                        })
                        .or_insert(score);
                }
            }
            best_by_cand.into_iter().collect()
        } else {
            score_local_candidates(
                query_trimmed,
                &candidates,
                &doc_tokens,
                *embeddings,
                dense_enabled,
            )
            .into_iter()
            .take(fetch_top_k.saturating_mul(2))
            .collect()
        };

        let max_per_doc = Some(fetch_top_k.div_ceil(2).max(2));
        let scored_items: Vec<(usize, f32, &str, &str)> = scored_pool
            .into_iter()
            .map(|(idx, score)| {
                let (file, chunk) = candidates[idx];
                (
                    idx,
                    score,
                    chunk.content.as_str(),
                    file.source_file.as_str(),
                )
            })
            .collect();
        let diversified = OryxTextChunker::deduplicate_and_diversify(
            scored_items,
            fetch_top_k,
            0.78,
            0.25,
            max_per_doc,
            |item| item.2,
            |item| item.3,
            |item| item.1,
        );

        let mut chunks: Vec<LocalRetrievedChunk> = diversified
            .into_iter()
            .map(|(idx, score, _, _)| {
                let (file, chunk) = candidates[idx];
                LocalRetrievedChunk {
                    source_file: file.source_file.clone(),
                    file_extension: file.file_extension.clone(),
                    page_number: chunk.page_number,
                    chunk_index: chunk.chunk_index,
                    score: (score * 10_000.0).round() / 10_000.0,
                    content: chunk.content.clone(),
                    section_title: chunk.section_title.clone(),
                    source_reliability: chunk.source_reliability,
                    verification_status: chunk.verification_status,
                }
            })
            .collect();

        if rerank_active && chunks.len() > 1 {
            let doc_refs: Vec<&str> = chunks.iter().map(|c| c.content.as_str()).collect();
            if let Some(reranked) = reranker.rerank(query_trimmed, &doc_refs) {
                let mut slots: Vec<Option<LocalRetrievedChunk>> =
                    chunks.into_iter().map(Some).collect();
                let mut reordered = Vec::with_capacity(slots.len());
                for rr in reranked {
                    if let Some(mut item) = slots.get_mut(rr.index).and_then(Option::take) {
                        let norm = sigmoid_logit(rr.score);
                        item.score = (norm * 10_000.0).round() / 10_000.0;
                        reordered.push(item);
                    }
                }
                for leftover in slots.into_iter().flatten() {
                    reordered.push(leftover);
                }
                chunks = reordered;
            }
        }
        chunks.truncate(top_k);

        // Stitch ±1 adjacent sibling chunk context within the same file & section for top 2 hits.
        for hit in chunks.iter_mut().take(2) {
            if let Some(file) = self.files.get(&hit.source_file) {
                let prev_sib = hit.chunk_index.checked_sub(1).and_then(|prev_idx| {
                    file.chunks
                        .iter()
                        .find(|c| c.chunk_index == prev_idx && c.section_title == hit.section_title)
                        .map(|c| c.content.as_str())
                });
                let next_sib = hit.chunk_index.checked_add(1).and_then(|next_idx| {
                    file.chunks
                        .iter()
                        .find(|c| c.chunk_index == next_idx && c.section_title == hit.section_title)
                        .map(|c| c.content.as_str())
                });
                if prev_sib.is_some() || next_sib.is_some() {
                    hit.content = OryxTextChunker::stitch_adjacent_context(
                        &hit.content,
                        prev_sib,
                        next_sib,
                        380,
                    );
                }
            }
        }

        Ok(LocalRetrieveResponse {
            status: "ok".to_string(),
            query: query_trimmed.to_string(),
            chunks,
            indexed_files: self.files.len(),
            latency_ms: start.elapsed().as_millis() as u64,
        })
    }
}

/// Scores all local candidate chunks using dense cosine + BM25 RRF for a single query string.
fn score_local_candidates(
    query: &str,
    candidates: &[(&IndexedLocalFile, &IndexedLocalChunk)],
    doc_tokens: &[Vec<String>],
    embeddings: EmbeddingEngine,
    dense_enabled: bool,
) -> Vec<(usize, f32)> {
    let query_terms = tokenize_terms(query);
    let bm25_scores = score_bm25(&query_terms, doc_tokens);

    let (vec_scores, vec_ranks): (Vec<f32>, Vec<Option<usize>>) = if dense_enabled {
        let query_vec = embeddings.embed_query(query);
        let scores: Vec<f32> = candidates
            .iter()
            .map(|(_, chunk)| cosine_similarity(&query_vec, &chunk.embedding))
            .collect();
        let mut vec_indices: Vec<usize> = (0..candidates.len()).collect();
        vec_indices.sort_by(|&a, &b| {
            scores[b]
                .total_cmp(&scores[a])
                .then_with(|| {
                    candidates[a]
                        .0
                        .source_file
                        .cmp(&candidates[b].0.source_file)
                })
                .then_with(|| {
                    candidates[a]
                        .1
                        .chunk_index
                        .cmp(&candidates[b].1.chunk_index)
                })
        });
        let mut ranks = vec![None; candidates.len()];
        for (rank_idx, &cand_idx) in vec_indices.iter().enumerate() {
            ranks[cand_idx] = Some(rank_idx + 1);
        }
        (scores, ranks)
    } else {
        (vec![0.0; candidates.len()], vec![None; candidates.len()])
    };

    let mut lex_indices: Vec<usize> = (0..candidates.len())
        .filter(|&i| bm25_scores[i] > 0.0)
        .collect();
    lex_indices.sort_by(|&a, &b| {
        bm25_scores[b]
            .total_cmp(&bm25_scores[a])
            .then_with(|| {
                candidates[a]
                    .0
                    .source_file
                    .cmp(&candidates[b].0.source_file)
            })
            .then_with(|| {
                candidates[a]
                    .1
                    .chunk_index
                    .cmp(&candidates[b].1.chunk_index)
            })
    });
    let mut lex_ranks = vec![None; candidates.len()];
    for (rank_idx, &cand_idx) in lex_indices.iter().enumerate() {
        lex_ranks[cand_idx] = Some(rank_idx + 1);
    }

    let mut scored: Vec<(usize, f32)> = Vec::new();
    for idx in 0..candidates.len() {
        if bm25_scores[idx] <= 0.0 && (!dense_enabled || vec_scores[idx] < 0.12) {
            continue;
        }
        let combined = OryxVectorMath::compute_normalized_rrf_score(
            vec_ranks[idx],
            lex_ranks[idx],
            OryxVectorMath::RRF_SMOOTHING_K,
        );
        scored.push((idx, combined));
    }

    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| {
                candidates[a.0]
                    .0
                    .source_file
                    .cmp(&candidates[b.0].0.source_file)
            })
            .then_with(|| {
                candidates[a.0]
                    .1
                    .chunk_index
                    .cmp(&candidates[b.0].1.chunk_index)
            })
    });
    scored
}

/// Computes SHA-256 hex digest for raw file bytes.
pub fn compute_sha256_hex(bytes: &[u8]) -> String {
    OryxHasher::compute_sha256_hex_digest(bytes)
}

/// Normalizes and validates requested file extensions (`.pdf`, `.docx`, `.txt`, `.md`).
fn normalize_extensions(exts: &[String]) -> Result<HashSet<String>, LocalRagError> {
    if exts.is_empty() {
        return Ok(default_extensions().into_iter().collect());
    }
    let mut out = HashSet::new();
    for raw in exts {
        let lower = raw.trim().to_ascii_lowercase();
        let normalized = if lower.starts_with('.') {
            lower
        } else {
            format!(".{lower}")
        };
        if DEFAULT_LOCAL_EXTENSIONS.contains(&normalized.as_str()) {
            out.insert(normalized);
        } else {
            return Err(LocalRagError::Validation(format!(
                "unsupported file extension '{normalized}'; allowed: .pdf, .docx, .txt, .md, .csv, .tsv, .xlsx, .pptx"
            )));
        }
    }
    Ok(out)
}

/// Recursively discovers `.pdf`, `.docx`, `.txt`, and `.md` files inside `root`, skipping hidden entries.
fn discover_supported_files(root: &Path) -> Result<Vec<(String, String, PathBuf)>, LocalRagError> {
    let mut results = Vec::new();
    let mut stack = vec![root.to_path_buf()];

    while let Some(dir) = stack.pop() {
        let entries = fs::read_dir(&dir)?;
        for entry_res in entries {
            let entry = entry_res?;
            let path = entry.path();
            let file_name = entry.file_name();
            let name_lossy = file_name.to_string_lossy();
            // Skip hidden files/folders (including `.rag_local_index.json` and temp files).
            if name_lossy.starts_with('.') {
                continue;
            }
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                stack.push(path);
                continue;
            }
            if !file_type.is_file() {
                continue;
            }
            let ext = match path.extension().and_then(|e| e.to_str()) {
                Some(e) => format!(".{}", e.to_ascii_lowercase()),
                None => continue,
            };
            if !DEFAULT_LOCAL_EXTENSIONS.contains(&ext.as_str()) {
                continue;
            }
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            results.push((rel, ext, path));
        }
    }

    results.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(results)
}

/// Extracts text pages from `.pdf`, `.docx`, `.txt`, `.md`, `.csv`, `.tsv`, `.xlsx`, or `.pptx`
/// bytes completely offline, enforcing [`MAX_LOCAL_FILE_BYTES`] (50 MiB) and
/// [`MAX_EXTRACTED_TEXT_BYTES`] (20 MiB).
///
/// # Errors
/// Returns `LocalRagError::Extraction` if parsing fails, the input is oversized, or UTF-8 decoding fails.
pub fn extract_document_pages(
    ext: &str,
    bytes: &[u8],
    display_path: &str,
) -> Result<Vec<String>, LocalRagError> {
    if bytes.len() as u64 > MAX_LOCAL_FILE_BYTES {
        return Err(LocalRagError::Extraction {
            path: display_path.to_string(),
            reason: format!(
                "file size ({} bytes) exceeds maximum allowed limit of {} bytes",
                bytes.len(),
                MAX_LOCAL_FILE_BYTES
            ),
        });
    }

    let map_extract_err = |err: extractors::ExtractError| LocalRagError::Extraction {
        path: display_path.to_string(),
        reason: err.to_string(),
    };

    let pages = match ext {
        ".pdf" => extract_pdf_pages(bytes, display_path)?,
        ".docx" => extract_docx_pages(bytes, display_path)?,
        ".csv" => extractors::extract_csv_or_tsv_pages(bytes, ',', display_path)
            .map_err(map_extract_err)?,
        ".tsv" => extractors::extract_csv_or_tsv_pages(bytes, '\t', display_path)
            .map_err(map_extract_err)?,
        ".xlsx" => extractors::extract_xlsx_pages(bytes, display_path).map_err(map_extract_err)?,
        ".pptx" => extractors::extract_pptx_pages(bytes, display_path).map_err(map_extract_err)?,
        ".txt" | ".md" => extract_plain_text_pages(bytes, display_path)?,
        other => {
            return Err(LocalRagError::Extraction {
                path: display_path.to_string(),
                reason: format!("unsupported extension '{other}'"),
            });
        }
    };

    let total_text_bytes: usize = pages
        .iter()
        .map(String::len)
        .fold(0usize, usize::saturating_add);
    if total_text_bytes > MAX_EXTRACTED_TEXT_BYTES {
        return Err(LocalRagError::Extraction {
            path: display_path.to_string(),
            reason: format!(
                "extracted text size ({total_text_bytes} bytes) exceeds maximum allowed limit of {MAX_EXTRACTED_TEXT_BYTES} bytes"
            ),
        });
    }

    Ok(pages)
}

/// Extracts normalized text from UTF-8 `.txt` or `.md` document bytes.
///
/// # Errors
/// Returns `LocalRagError::Extraction` if the file contains NUL bytes, exceeds
/// [`MAX_EXTRACTED_TEXT_BYTES`], or is not valid UTF-8.
fn extract_plain_text_pages(
    bytes: &[u8],
    display_path: &str,
) -> Result<Vec<String>, LocalRagError> {
    if bytes.len() > MAX_EXTRACTED_TEXT_BYTES {
        return Err(LocalRagError::Extraction {
            path: display_path.to_string(),
            reason: format!(
                "text file size ({} bytes) exceeds maximum allowed extracted text limit of {} bytes",
                bytes.len(),
                MAX_EXTRACTED_TEXT_BYTES
            ),
        });
    }
    if bytes.contains(&0) {
        return Err(LocalRagError::Extraction {
            path: display_path.to_string(),
            reason: "binary NUL byte detected in text document".to_string(),
        });
    }
    let raw_utf8 = std::str::from_utf8(bytes).map_err(|e| LocalRagError::Extraction {
        path: display_path.to_string(),
        reason: format!("invalid UTF-8 text: {e}"),
    })?;
    let without_bom = raw_utf8.trim_start_matches('\u{FEFF}');
    let normalized = normalize_page_preserving_lines(without_bom);
    if normalized.is_empty() {
        Ok(Vec::new())
    } else {
        Ok(vec![normalized])
    }
}

/// RAII drop guard for local temp files ensuring cleanup on return, error, or unwind.
struct LocalTempFileGuard {
    path: std::path::PathBuf,
}

impl Drop for LocalTempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Extracts per-page text from PDF bytes using `pdf_extract::extract_text_by_pages_from_mem`
/// (falling back to a workspace temp file if needed).
fn extract_pdf_pages(bytes: &[u8], display_path: &str) -> Result<Vec<String>, LocalRagError> {
    let tmp_name = format!(".rag_local_tmp_{}.pdf", uuid::Uuid::new_v4());
    let tmp_path = std::env::temp_dir().join(tmp_name);
    let _guard = LocalTempFileGuard {
        path: tmp_path.clone(),
    };
    fs::write(&tmp_path, bytes).map_err(|e| LocalRagError::Extraction {
        path: display_path.to_string(),
        reason: e.to_string(),
    })?;
    let extracted = pdf_extract::extract_text_by_pages(&tmp_path);
    drop(_guard);

    let pages = extracted.map_err(|e| LocalRagError::Extraction {
        path: display_path.to_string(),
        reason: format!("{e:?}"),
    })?;
    Ok(pages
        .into_iter()
        .map(|p| normalize_page_preserving_lines(&p))
        .filter(|p| !p.is_empty())
        .collect())
}

/// Extracts logical pages from a `.docx` ZIP archive by parsing `word/document.xml`.
///
/// Respects explicit `<w:br w:type="page"/>` breaks and paragraph `<w:p>` boundaries,
/// omits Word tracked-change deletions (`<w:delText>`), and delegates archive entry-count,
/// path-traversal, decompression-bomb, DTD/ENTITY/UTF-16, and extracted-byte caps to
/// `rag::extractors`.
///
/// # Errors
/// Returns `LocalRagError::Extraction` if the archive or XML is invalid, unsafe, or oversized.
///
/// # Panics
/// Never.
pub fn extract_docx_pages(bytes: &[u8], display_path: &str) -> Result<Vec<String>, LocalRagError> {
    let map_extract_err = |err: extractors::ExtractError| LocalRagError::Extraction {
        path: display_path.to_string(),
        reason: err.to_string(),
    };

    // FIX: G7 (H2) — enforce shared ZIP magic, archive entry-count, traversal, and XML caps on DOCX.
    if !extractors::has_zip_magic(bytes) {
        return Err(LocalRagError::Extraction {
            path: display_path.to_string(),
            reason: "invalid docx zip archive: missing PK ZIP signature".to_string(),
        });
    }
    let cursor = Cursor::new(bytes);
    let mut archive = ZipArchive::new(cursor).map_err(|e| LocalRagError::Extraction {
        path: display_path.to_string(),
        reason: format!("invalid docx zip archive: {e}"),
    })?;
    let entry_set =
        extractors::validate_zip_container(&archive, display_path).map_err(map_extract_err)?;
    if !entry_set.contains("word/document.xml") {
        return Err(LocalRagError::Extraction {
            path: display_path.to_string(),
            reason: "missing word/document.xml in docx archive".to_string(),
        });
    }

    let mut total_zip_xml_bytes = 0u64;
    let xml_bytes = extractors::read_zip_entry_bounded(
        &mut archive,
        "word/document.xml",
        MAX_DOCX_XML_BYTES,
        &mut total_zip_xml_bytes,
        display_path,
    )
    .map_err(map_extract_err)?;

    parse_docx_document_xml(&xml_bytes, display_path)
}

fn push_bounded_docx_page(
    pages: &mut Vec<String>,
    raw_page: &str,
    extracted_bytes: &mut usize,
    display_path: &str,
) -> Result<(), LocalRagError> {
    let trimmed = normalize_page_preserving_lines(raw_page);
    if !trimmed.is_empty() {
        *extracted_bytes = extracted_bytes.saturating_add(trimmed.len());
        if *extracted_bytes > MAX_EXTRACTED_TEXT_BYTES {
            return Err(LocalRagError::Extraction {
                path: display_path.to_string(),
                reason: format!(
                    "extracted text size exceeds maximum limit of {MAX_EXTRACTED_TEXT_BYTES} bytes"
                ),
            });
        }
        pages.push(trimmed);
    }
    Ok(())
}

fn parse_docx_document_xml(
    xml_bytes: &[u8],
    display_path: &str,
) -> Result<Vec<String>, LocalRagError> {
    let reader = EventReader::new(BufReader::new(Cursor::new(xml_bytes)));
    let mut pages: Vec<String> = Vec::new();
    let mut current_page = String::new();
    let mut in_text_elem = false;
    let mut extracted_bytes = 0usize;

    for event in reader {
        match event {
            Ok(XmlEvent::StartElement {
                name, attributes, ..
            }) => {
                let local = name.local_name.as_str();
                // Omit `<w:delText>` tracked-change deletions; extract only active `<w:t>` runs.
                if local == "t" {
                    in_text_elem = true;
                } else if local == "tab" {
                    current_page.push('\t');
                } else if local == "br" {
                    let is_page_break = attributes
                        .iter()
                        .any(|a| a.name.local_name == "type" && a.value == "page");
                    if is_page_break {
                        push_bounded_docx_page(
                            &mut pages,
                            &current_page,
                            &mut extracted_bytes,
                            display_path,
                        )?;
                        current_page.clear();
                    } else {
                        current_page.push('\n');
                    }
                }
            }
            Ok(XmlEvent::EndElement { name }) => {
                let local = name.local_name.as_str();
                if local == "t" {
                    in_text_elem = false;
                } else if local == "p" || local == "tr" {
                    current_page.push('\n');
                }
            }
            Ok(XmlEvent::Characters(text)) if in_text_elem => {
                if extracted_bytes
                    .saturating_add(current_page.len())
                    .saturating_add(text.len())
                    > MAX_EXTRACTED_TEXT_BYTES
                {
                    return Err(LocalRagError::Extraction {
                        path: display_path.to_string(),
                        reason: format!(
                            "extracted text size exceeds maximum limit of {MAX_EXTRACTED_TEXT_BYTES} bytes"
                        ),
                    });
                }
                current_page.push_str(&text);
            }
            Err(e) => {
                return Err(LocalRagError::Extraction {
                    path: display_path.to_string(),
                    reason: format!("XML parse error: {e}"),
                });
            }
            _ => {}
        }
    }

    push_bounded_docx_page(
        &mut pages,
        &current_page,
        &mut extracted_bytes,
        display_path,
    )?;
    Ok(pages)
}

/// Normalizes CRLF/NBSP and collapses horizontal space runs per line while preserving `\n`
/// paragraph/heading/table structure and `\t` column delimiters.
fn normalize_page_preserving_lines(raw: &str) -> String {
    let lf = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut out_lines: Vec<String> = Vec::new();
    let mut blank_run = 0usize;

    for line in lf.split('\n') {
        // Collapse consecutive spaces/NBSPs while preserving `\t` tabs for tabular extraction.
        let mut cleaned_line = String::with_capacity(line.len());
        let mut prev_space = false;
        for ch in line.trim().chars() {
            if ch == ' ' || ch == '\u{00A0}' {
                if !prev_space {
                    cleaned_line.push(' ');
                    prev_space = true;
                }
            } else {
                prev_space = false;
                cleaned_line.push(ch);
            }
        }
        let cleaned_line = cleaned_line.trim().to_string();
        if cleaned_line.is_empty() {
            blank_run += 1;
            if !out_lines.is_empty() && blank_run <= 2 {
                out_lines.push(String::new());
            }
        } else {
            blank_run = 0;
            out_lines.push(cleaned_line);
        }
    }

    while out_lines.last().is_some_and(String::is_empty) {
        out_lines.pop();
    }
    out_lines.join("\n")
}

fn tokenize_terms(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| s.len() >= 2)
        .map(|s| s.to_ascii_lowercase())
        .collect()
}

/// Returns `true` if `term` is a common English stopword that should not drive BM25 matches.
fn is_bm25_stopword(term: &str) -> bool {
    matches!(
        term,
        "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "from"
            | "what"
            | "which"
            | "when"
            | "where"
            | "how"
            | "who"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "to"
            | "of"
            | "in"
            | "on"
            | "at"
            | "by"
            | "as"
            | "or"
            | "an"
            | "it"
            | "its"
            | "can"
            | "will"
            | "has"
            | "have"
            | "do"
            | "does"
            | "did"
            | "about"
            | "into"
            | "over"
            | "after"
            | "also"
            | "would"
            | "could"
            | "should"
    )
}

/// Computes BM25 lexical relevance scores for each tokenized candidate document.
fn score_bm25(query_terms: &[String], docs: &[Vec<String>]) -> Vec<f32> {
    let n = docs.len();
    if n == 0 || query_terms.is_empty() {
        return vec![0.0; n];
    }

    let avg_dl = docs.iter().map(|d| d.len() as f32).sum::<f32>() / (n as f32);
    let avg_dl = avg_dl.max(1.0);
    let k1: f32 = 1.5;
    let b: f32 = 0.75;

    // FIX: High #1 — Strip common English stopwords from BM25 query terms (falling back to
    // unfiltered terms only if all query tokens were stopwords) so negative queries score 0.0.
    let non_stop_query: Vec<&str> = query_terms
        .iter()
        .map(String::as_str)
        .filter(|t| !is_bm25_stopword(t))
        .collect();
    let mut unique_query: Vec<&str> = if non_stop_query.is_empty() {
        query_terms.iter().map(String::as_str).collect()
    } else {
        non_stop_query
    };
    unique_query.sort_unstable();
    unique_query.dedup();

    // Document frequency per unique query term.
    let mut df: HashMap<&str, usize> = HashMap::new();
    for &qt in &unique_query {
        let count = docs
            .iter()
            .filter(|doc| doc.iter().any(|t| t == qt))
            .count();
        df.insert(qt, count);
    }

    let mut scores = vec![0.0f32; n];
    for (idx, doc) in docs.iter().enumerate() {
        if doc.is_empty() {
            continue;
        }
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for t in doc {
            *tf.entry(t.as_str()).or_default() += 1;
        }
        let dl = doc.len() as f32;
        let mut score = 0.0f32;
        for &qt in &unique_query {
            let term_freq = *tf.get(qt).unwrap_or(&0) as f32;
            if term_freq <= 0.0 {
                continue;
            }
            let doc_freq = *df.get(qt).unwrap_or(&0) as f32;
            let idf = (((n as f32) - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();
            let norm_tf =
                (term_freq * (k1 + 1.0)) / (term_freq + k1 * (1.0 - b + b * (dl / avg_dl)));
            score += idf * norm_tf;
        }
        scores[idx] = score;
    }

    scores
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use zip::write::SimpleFileOptions;
    use zip::{CompressionMethod, ZipWriter};

    fn build_test_docx(paragraphs: &[&str]) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        {
            let mut writer = ZipWriter::new(&mut buf);
            let options =
                SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
            writer
                .start_file("word/document.xml", options)
                .expect("start_file must succeed");
            let mut xml = String::from(
                r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>"#,
            );
            for (idx, para) in paragraphs.iter().enumerate() {
                if idx > 0 {
                    xml.push_str(r#"<w:p><w:r><w:br w:type="page"/></w:r></w:p>"#);
                }
                xml.push_str("<w:p><w:r><w:t>");
                xml.push_str(para);
                xml.push_str("</w:t></w:r></w:p>");
            }
            xml.push_str("</w:body></w:document>");
            writer
                .write_all(xml.as_bytes())
                .expect("write_all must succeed");
            writer.finish().expect("finish must succeed");
        }
        buf.into_inner()
    }

    #[test]
    fn docx_extraction_splits_pages_and_reads_text() {
        let bytes = build_test_docx(&[
            "Indemnification cap is limited to twelve months of fees.",
            "Termination requires thirty days prior written notice.",
        ]);
        let pages = extract_docx_pages(&bytes, "contract.docx").expect("docx extract succeeds");
        assert_eq!(pages.len(), 2);
        assert!(pages[0].contains("Indemnification cap"));
        assert!(pages[1].contains("Termination requires thirty days"));
    }

    #[test]
    fn extract_docx_pages_rejects_oversized_xml_zip_bomb() {
        let mut buf = Cursor::new(Vec::new());
        {
            let mut writer = ZipWriter::new(&mut buf);
            let options =
                SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            writer
                .start_file("word/document.xml", options)
                .expect("start_file succeeds");
            let chunk = vec![b'x'; 1024 * 1024]; // 1 MiB chunk of compressible data
                                                 // Write 17 MiB, exceeding MAX_DOCX_XML_BYTES (16 MiB)
            for _ in 0..17 {
                writer.write_all(&chunk).expect("write_all succeeds");
            }
            writer.finish().expect("finish succeeds");
        }
        let bytes = buf.into_inner();
        let res = extract_docx_pages(&bytes, "zip_bomb.docx");
        assert!(res.is_err(), "Oversized docx xml must be rejected");
        match res {
            Err(LocalRagError::Extraction { reason, .. }) => {
                assert!(
                    reason.contains("potential zip bomb")
                        || reason.contains("exceeds maximum allowed size"),
                    "Error reason must flag zip bomb: {reason}"
                );
            }
            _ => panic!("Expected LocalRagError::Extraction"),
        }
    }

    #[test]
    fn incremental_sync_skips_unchanged_sha256_and_prunes_deleted() {
        let temp_dir =
            std::env::temp_dir().join(format!("local_rag_test_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&temp_dir).expect("create temp_dir");
        let index_path = temp_dir.join(DEFAULT_INDEX_FILENAME);
        let docx_path = temp_dir.join("policy.docx");
        let docx_bytes = build_test_docx(&[
            "Employee travel reimbursement cap is 180 USD per day for hotel lodging.",
        ]);
        fs::write(&docx_path, &docx_bytes).expect("write docx");

        let engine = EmbeddingEngine::new();
        let mut store = LocalIndexStore::load_or_empty(&index_path).expect("load empty");

        let s1 = store
            .sync_folder(&temp_dir, &index_path, &engine)
            .expect("initial sync");
        assert_eq!(s1.indexed, 1);
        assert_eq!(s1.skipped_unchanged, 0);
        assert!(index_path.exists());

        // Second sync with unchanged file must skip parsing & embedding.
        let s2 = store
            .sync_folder(&temp_dir, &index_path, &engine)
            .expect("second sync");
        assert_eq!(s2.indexed, 0);
        assert_eq!(s2.skipped_unchanged, 1);

        // Retrieval matches local docx chunk and enforces strict schema fields.
        let req = LocalRetrieveRequest {
            query: "hotel travel reimbursement cap".to_string(),
            top_k: 5,
            file_extensions: vec![".pdf".to_string(), ".docx".to_string()],
        };
        let resp = store.retrieve(&req, &engine).expect("retrieve succeeds");
        assert_eq!(resp.status, "ok");
        assert_eq!(resp.indexed_files, 1);
        assert_eq!(resp.chunks.len(), 1);
        assert_eq!(resp.chunks[0].source_file, "policy.docx");
        assert_eq!(resp.chunks[0].file_extension, ".docx");
        assert_eq!(resp.chunks[0].page_number, 1);

        // Extension filter excludes .docx when only .pdf is requested.
        let pdf_only_req = LocalRetrieveRequest {
            query: "hotel travel reimbursement cap".to_string(),
            top_k: 5,
            file_extensions: vec![".pdf".to_string()],
        };
        let pdf_only_resp = store
            .retrieve(&pdf_only_req, &engine)
            .expect("pdf-only retrieve succeeds");
        assert!(pdf_only_resp.chunks.is_empty());

        // Delete file and confirm pruning.
        fs::remove_file(&docx_path).expect("remove docx");
        let s3 = store
            .sync_folder(&temp_dir, &index_path, &engine)
            .expect("prune sync");
        assert_eq!(s3.removed, 1);
        assert_eq!(store.files.len(), 0);

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn strict_request_schema_rejects_unknown_fields_and_bad_extensions() {
        let bad_json = r#"{"query":"hi","top_k":3,"unknown_field":1}"#;
        assert!(serde_json::from_str::<LocalRetrieveRequest>(bad_json).is_err());

        let engine = EmbeddingEngine::new();
        let store = LocalIndexStore::default();
        let bad_ext_req = LocalRetrieveRequest {
            query: "test".to_string(),
            top_k: 5,
            file_extensions: vec![".exe".to_string()],
        };
        assert!(store.retrieve(&bad_ext_req, &engine).is_err());
    }

    #[test]
    fn local_retrieve_comparison_subqueries_and_adjacent_stitching() {
        let engine = EmbeddingEngine::new();
        let mut store = LocalIndexStore::default();

        let alpha_c0 = "Section 1: Alpha Plan\nAlpha tier costs $100 per month.";
        let alpha_c1 = "Alpha tier includes 99.95% uptime SLA and 24/7 support.";
        let beta_c0 =
            "Section 2: Beta Plan\nBeta tier costs $250 per month with dedicated cluster.";

        store.files.insert(
            "alpha_contract.pdf".to_string(),
            IndexedLocalFile {
                source_file: "alpha_contract.pdf".to_string(),
                file_extension: ".pdf".to_string(),
                sha256: "h_alpha".to_string(),
                mtime_secs: None,
                file_size: None,
                chunks: vec![
                    IndexedLocalChunk {
                        chunk_index: 0,
                        page_number: 1,
                        content: alpha_c0.to_string(),
                        embedding: engine.embed(alpha_c0),
                        section_title: Some("Alpha Plan".to_string()),
                        source_reliability: Some(SourceReliability::Primary),
                        verification_status: Some(VerificationStatus::Verified),
                    },
                    IndexedLocalChunk {
                        chunk_index: 1,
                        page_number: 1,
                        content: alpha_c1.to_string(),
                        embedding: engine.embed(alpha_c1),
                        section_title: Some("Alpha Plan".to_string()),
                        source_reliability: Some(SourceReliability::Primary),
                        verification_status: Some(VerificationStatus::Verified),
                    },
                ],
            },
        );
        store.files.insert(
            "beta_summary.docx".to_string(),
            IndexedLocalFile {
                source_file: "beta_summary.docx".to_string(),
                file_extension: ".docx".to_string(),
                sha256: "h_beta".to_string(),
                mtime_secs: None,
                file_size: None,
                chunks: vec![IndexedLocalChunk {
                    chunk_index: 0,
                    page_number: 1,
                    content: beta_c0.to_string(),
                    embedding: engine.embed(beta_c0),
                    section_title: Some("Beta Plan".to_string()),
                    source_reliability: Some(SourceReliability::Secondary),
                    verification_status: Some(VerificationStatus::Unverified),
                }],
            },
        );

        let resp = store
            .retrieve(
                &LocalRetrieveRequest {
                    query: "Compare Alpha Plan and Beta Plan".to_string(),
                    top_k: 4,
                    file_extensions: vec![".pdf".to_string(), ".docx".to_string()],
                },
                &engine,
            )
            .expect("comparison retrieve succeeds");
        let files: HashSet<&str> = resp.chunks.iter().map(|c| c.source_file.as_str()).collect();
        assert!(files.contains("alpha_contract.pdf"));
        assert!(files.contains("beta_summary.docx"));
        // Adjacent chunk 1 of same section should stitch into alpha_contract.pdf chunk 0.
        let alpha_hit = resp
            .chunks
            .iter()
            .find(|c| c.source_file == "alpha_contract.pdf")
            .expect("alpha hit present");
        assert!(
            alpha_hit.content.contains("99.95% uptime SLA")
                && alpha_hit.content.contains("$100 per month"),
            "adjacent sibling context must stitch seamlessly: {}",
            alpha_hit.content
        );
        assert_eq!(
            alpha_hit.source_reliability,
            Some(SourceReliability::Primary)
        );
        assert_eq!(
            alpha_hit.verification_status,
            Some(VerificationStatus::Verified)
        );
    }

    #[test]
    fn legacy_local_index_json_without_provenance_deserializes() {
        let legacy_json = serde_json::json!({
            "schema_version": 1,
            "embedding_model": DEFAULT_EMBEDDING_MODEL,
            "embedding_dim": EMBEDDING_DIM,
            "files": {
                "doc.pdf": {
                    "source_file": "doc.pdf",
                    "file_extension": ".pdf",
                    "sha256": "abc",
                    "chunks": [{
                        "chunk_index": 0,
                        "page_number": 1,
                        "content": "Legacy chunk text",
                        "embedding": vec![0.0_f32; EMBEDDING_DIM]
                    }]
                }
            }
        });
        let parsed: LocalIndexStore =
            serde_json::from_value(legacy_json).expect("legacy index must deserialize");
        let chunk = &parsed.files["doc.pdf"].chunks[0];
        assert_eq!(chunk.section_title, None);
        assert_eq!(chunk.source_reliability, None);
        assert_eq!(chunk.verification_status, None);
        assert_eq!(parsed.files["doc.pdf"].mtime_secs, None);
        assert_eq!(parsed.files["doc.pdf"].file_size, None);
    }

    #[test]
    fn txt_and_md_indexing_and_mtime_size_fast_path_skip() {
        let temp_dir =
            std::env::temp_dir().join(format!("local_rag_txt_md_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&temp_dir).expect("create temp_dir");
        let index_path = temp_dir.join(DEFAULT_INDEX_FILENAME);
        let md_path = temp_dir.join("deal_memo.md");
        let txt_path = temp_dir.join("covenants.txt");

        fs::write(
            &md_path,
            "# Deal Valuation\nSeries B pre-money valuation is $120M with a 15% option pool.",
        )
        .expect("write md");
        fs::write(
            &txt_path,
            "Debt service coverage ratio covenant requires at least 1.35x quarterly.",
        )
        .expect("write txt");

        let engine = EmbeddingEngine::new();
        let mut store = LocalIndexStore::load_or_empty(&index_path).expect("load empty");
        let s1 = store
            .sync_folder(&temp_dir, &index_path, &engine)
            .expect("initial sync");
        assert_eq!(s1.indexed, 2);
        assert_eq!(s1.skipped_unchanged, 0);

        let md_entry = store.files.get("deal_memo.md").expect("md indexed");
        assert_eq!(md_entry.file_extension, ".md");
        assert!(md_entry.mtime_secs.is_some());
        assert!(md_entry.file_size.is_some());

        let txt_entry = store.files.get("covenants.txt").expect("txt indexed");
        assert_eq!(txt_entry.file_extension, ".txt");
        assert!(txt_entry.mtime_secs.is_some());
        assert!(txt_entry.file_size.is_some());

        // Sentinel test: mutate stored sha256 without changing disk mtime/file_size.
        // Because the fast-path checks (mtime_secs, file_size) before reading/hashing,
        // sync_folder must skip reading & hashing and leave the sentinel sha256 intact.
        store
            .files
            .get_mut("covenants.txt")
            .expect("txt entry")
            .sha256 = "sentinel_unhashed".to_string();

        let s2 = store
            .sync_folder(&temp_dir, &index_path, &engine)
            .expect("fast-path sync");
        assert_eq!(s2.indexed, 0);
        assert_eq!(s2.skipped_unchanged, 2);
        assert_eq!(store.files["covenants.txt"].sha256, "sentinel_unhashed");

        // Retrieval across .md and .txt works and respects extension filters.
        let md_only = store
            .retrieve(
                &LocalRetrieveRequest {
                    query: "Series B pre-money valuation".to_string(),
                    top_k: 5,
                    file_extensions: vec![".md".to_string()],
                },
                &engine,
            )
            .expect("md retrieve");
        assert_eq!(md_only.chunks.len(), 1);
        assert_eq!(md_only.chunks[0].source_file, "deal_memo.md");
        assert_eq!(
            md_only.chunks[0].section_title.as_deref(),
            Some("Deal Valuation")
        );

        // Modifying file_size triggers re-reading, re-hashing, and re-indexing.
        fs::write(
            &txt_path,
            "Debt service coverage ratio covenant requires at least 1.50x quarterly per amendment.",
        )
        .expect("update txt");
        let s3 = store
            .sync_folder(&temp_dir, &index_path, &engine)
            .expect("updated sync");
        assert_eq!(s3.indexed, 1);
        assert_eq!(s3.skipped_unchanged, 1);
        assert_ne!(store.files["covenants.txt"].sha256, "sentinel_unhashed");

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn extract_document_pages_rejects_oversized_text_and_binary_nul() {
        let binary_res = extract_document_pages(".txt", b"hello\0world", "bad.txt");
        assert!(matches!(binary_res, Err(LocalRagError::Extraction { .. })));

        let oversized = vec![b'a'; MAX_EXTRACTED_TEXT_BYTES + 1];
        let over_res = extract_document_pages(".md", &oversized, "huge.md");
        assert!(matches!(over_res, Err(LocalRagError::Extraction { .. })));
    }

    #[test]
    fn load_or_empty_preserves_neural_index_when_fallback_hash_expected() {
        let temp_dir =
            std::env::temp_dir().join(format!("local_preserve_neural_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&temp_dir).expect("create temp dir");
        let index_path = temp_dir.join(DEFAULT_INDEX_FILENAME);

        let mut neural_store = LocalIndexStore {
            embedding_model: DEFAULT_EMBEDDING_MODEL.to_string(),
            embedding_dim: EMBEDDING_DIM,
            ..LocalIndexStore::default()
        };
        neural_store.files.insert(
            "brief.md".to_string(),
            IndexedLocalFile {
                source_file: "brief.md".to_string(),
                file_extension: ".md".to_string(),
                sha256: "abc".to_string(),
                mtime_secs: Some(1),
                file_size: Some(42),
                chunks: vec![IndexedLocalChunk {
                    chunk_index: 0,
                    page_number: 1,
                    content: "Preserved neural chunk".to_string(),
                    embedding: vec![0.1; EMBEDDING_DIM],
                    section_title: None,
                    source_reliability: None,
                    verification_status: None,
                }],
            },
        );
        neural_store.save_atomic(&index_path).expect("save neural");

        let loaded =
            LocalIndexStore::load_or_empty_for_model(&index_path, HASH_FALLBACK_EMBEDDING_MODEL)
                .expect("load preserving neural");
        assert_eq!(loaded.embedding_model, DEFAULT_EMBEDDING_MODEL);
        assert_eq!(loaded.files.len(), 1);
        assert!(loaded.files.contains_key("brief.md"));

        // BGE neural index must equally be preserved when fallback hash is expected.
        neural_store.embedding_model = BGE_SMALL_EMBEDDING_MODEL.to_string();
        neural_store.save_atomic(&index_path).expect("save bge");
        let loaded_bge =
            LocalIndexStore::load_or_empty_for_model(&index_path, HASH_FALLBACK_EMBEDDING_MODEL)
                .expect("load preserving bge");
        assert_eq!(loaded_bge.embedding_model, BGE_SMALL_EMBEDDING_MODEL);
        assert_eq!(loaded_bge.files.len(), 1);
        assert!(loaded_bge.files.contains_key("brief.md"));

        assert_eq!(
            chunking_options_for_model(BGE_SMALL_EMBEDDING_MODEL).target_words,
            320
        );
        assert_eq!(
            chunking_options_for_model(DEFAULT_EMBEDDING_MODEL).target_words,
            140
        );

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn score_bm25_filters_stopwords_and_scores_zero_on_off_topic_query() {
        let query_terms = tokenize_terms("What is the recipe for chicken biryani?");
        let docs = vec![tokenize_terms(
            "What is the company financial report for Q4 revenue and EBITDA margin?",
        )];
        let scores = score_bm25(&query_terms, &docs);
        assert_eq!(scores.len(), 1);
        assert!(
            scores[0].abs() < f32::EPSILON,
            "Off-topic query sharing only stopwords ('what', 'is', 'the', 'for') must score BM25 0.0, got {}",
            scores[0]
        );
    }

    #[test]
    fn default_local_extensions_and_tabular_presentation_extraction(
    ) -> Result<(), Box<dyn std::error::Error>> {
        for ext in [
            ".pdf", ".docx", ".txt", ".md", ".csv", ".tsv", ".xlsx", ".pptx",
        ] {
            assert!(
                DEFAULT_LOCAL_EXTENSIONS.contains(&ext),
                "missing local extension {ext}"
            );
        }

        let csv_pages =
            extract_document_pages(".csv", b"Metric,Q3\nARR,$4.2M\nBurn,$180K\n", "kpis.csv")?;
        assert_eq!(csv_pages.len(), 1);
        assert!(csv_pages[0].contains("| ARR | $4.2M |"));

        let tsv_pages =
            extract_document_pages(".tsv", b"Term\tValue\nSAFE Cap\t$15M\n", "safe.tsv")?;
        assert_eq!(tsv_pages.len(), 1);
        assert!(tsv_pages[0].contains("| SAFE Cap | $15M |"));

        let mut xlsx_buf = Cursor::new(Vec::new());
        {
            let mut w = ZipWriter::new(&mut xlsx_buf);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
            w.start_file("xl/worksheets/sheet1.xml", opts)?;
            w.write_all(
                br#"<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>ARR</t></is></c><c r="B1"><v>4200000</v></c></row></sheetData></worksheet>"#,
            )?;
            w.finish()?;
        }
        let xlsx_pages = extract_document_pages(".xlsx", &xlsx_buf.into_inner(), "model.xlsx")?;
        assert_eq!(xlsx_pages.len(), 1);
        assert!(xlsx_pages[0].contains("| ARR | 4200000 |"));

        let mut pptx_buf = Cursor::new(Vec::new());
        {
            let mut w = ZipWriter::new(&mut pptx_buf);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
            w.start_file("ppt/slides/slide1.xml", opts)?;
            w.write_all(
                br#"<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Q3 ARR $4.2M</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#,
            )?;
            w.finish()?;
        }
        let pptx_pages = extract_document_pages(".pptx", &pptx_buf.into_inner(), "deck.pptx")?;
        assert_eq!(pptx_pages.len(), 1);
        assert!(pptx_pages[0].contains("Q3 ARR $4.2M"));
        Ok(())
    }

    #[test]
    fn docx_hardening_rejects_traversal_dtd_utf16_entry_limit_and_omits_del_text(
    ) -> Result<(), Box<dyn std::error::Error>> {
        use std::io::Write;
        use zip::write::SimpleFileOptions;
        use zip::{CompressionMethod, ZipWriter};

        let make_docx = |extra_entry: Option<(&str, &[u8])>, xml: &[u8]| -> Vec<u8> {
            let mut buf = Cursor::new(Vec::new());
            {
                let mut w = ZipWriter::new(&mut buf);
                let opts =
                    SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
                if let Some((name, payload)) = extra_entry {
                    let _ = w.start_file(name, opts);
                    let _ = w.write_all(payload);
                }
                let _ = w.start_file("word/document.xml", opts);
                let _ = w.write_all(xml);
                let _ = w.finish();
            }
            buf.into_inner()
        };

        let safe_xml = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Active ARR $4.2M</w:t></w:r><w:del><w:r><w:delText>Deleted ARR $9.9M</w:delText></w:r></w:del></w:p></w:body></w:document>"#;
        let clean_bytes = make_docx(None, safe_xml);
        let pages = extract_docx_pages(&clean_bytes, "memo.docx")?;
        assert_eq!(pages.len(), 1);
        assert!(pages[0].contains("Active ARR $4.2M"));
        assert!(!pages[0].contains("Deleted ARR"));

        // Reject path traversal entry inside DOCX archive
        let traversal = make_docx(Some(("../evil.xml", b"<x/>")), safe_xml);
        assert!(extract_docx_pages(&traversal, "traversal.docx").is_err());

        // Reject <!ENTITY / <!DOCTYPE declarations
        let entity_xml = br#"<!DOCTYPE w:document [<!ENTITY boom "x">]><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>&boom;</w:t></w:r></w:p></w:body></w:document>"#;
        let entity_docx = make_docx(None, entity_xml);
        assert!(extract_docx_pages(&entity_docx, "entity.docx").is_err());

        // Reject UTF-16 BOM
        let mut utf16_xml = vec![0xFFu8, 0xFE];
        utf16_xml.extend_from_slice(safe_xml);
        let utf16_docx = make_docx(None, &utf16_xml);
        assert!(extract_docx_pages(&utf16_docx, "utf16.docx").is_err());

        // Reject archives exceeding MAX_ARCHIVE_ENTRIES
        let mut many_buf = Cursor::new(Vec::new());
        {
            let mut w = ZipWriter::new(&mut many_buf);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
            for idx in 0..=extractors::MAX_ARCHIVE_ENTRIES {
                w.start_file(format!("word/extra_{idx}.xml"), opts)?;
                w.write_all(b"<x/>")?;
            }
            w.start_file("word/document.xml", opts)?;
            w.write_all(safe_xml)?;
            w.finish()?;
        }
        assert!(extract_docx_pages(&many_buf.into_inner(), "many.docx").is_err());
        Ok(())
    }
}
