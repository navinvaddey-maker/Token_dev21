//! Core storage, embedding, ingestion, and provenance data contracts for cloud/local RAG.
//!
//! // ARCH: ARCHITECTURE.md §3.1, §3.2 — Canonical `RagDocument`, `RagChunk`, `ChunkMetadata`,
//! // `SourceReliability`, and `VerificationStatus` contracts.

use serde::{Deserialize, Serialize};
use std::fmt;

// ── Document & Collection ──────────────────────────────────────────────────

/// Represents a user-scoped RAG document collection/data-room within a tenant.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RagCollection {
    /// Unique collection identifier (UUID).
    pub id: String,
    /// Owning tenant identifier.
    pub tenant_id: String,
    /// Owning user identifier.
    pub user_id: String,
    /// Human-readable collection name (unique per `(tenant_id, user_id)`).
    pub name: String,
    /// Optional default scenario domain key associated with this collection.
    pub default_domain: Option<String>,
    /// Creation timestamp (UTC).
    pub created_at: chrono::DateTime<chrono::Utc>,
}

/// Represents an uploaded PDF document in the RAG system.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagDocument {
    pub id: String,
    pub user_id: String,
    pub filename: String,
    pub domain: Option<String>,
    pub content_hash: String,
    pub page_count: Option<i64>,
    pub chunk_count: Option<i64>,
    pub status: DocumentStatus,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub updated_at: chrono::DateTime<chrono::Utc>,
    /// Optional collection identifier grouping this document into a user collection.
    #[serde(default)]
    pub collection_id: Option<String>,
    /// Optional bitemporal effective date (`YYYY-MM-DD`).
    #[serde(default)]
    pub effective_date: Option<String>,
    /// Optional human-readable version label (e.g. `"v1.2"`, `"Amended 2026"`).
    #[serde(default)]
    pub version_label: Option<String>,
    /// Optional identifier of an older document superseded by this version.
    #[serde(default)]
    pub supersedes_document_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum DocumentStatus {
    Processing,
    Ready,
    Failed,
}

impl DocumentStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Processing => "processing",
            Self::Ready => "ready",
            Self::Failed => "failed",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s {
            "ready" => Self::Ready,
            "failed" => Self::Failed,
            _ => Self::Processing,
        }
    }
}

// ── Chunk ──────────────────────────────────────────────────────────────────

/// A chunk of text extracted from a document, with its embedding vector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagChunk {
    pub id: String,
    pub document_id: String,
    pub chunk_index: i64,
    pub content: String,
    pub embedding: Option<Vec<f32>>,
    pub metadata: Option<ChunkMetadata>,
    pub token_count: Option<i64>,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub embedding_model: String,
    pub model_version: String,
}

/// Source authority classification inferred from document filename and content provenance cues.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum SourceReliability {
    /// Authoritative primary source (e.g. statute, executed contract, audited filing, RFC/spec).
    Primary,
    /// Derivative or commentary source (e.g. summary, notes, memo, slide deck, review).
    Secondary,
    /// Source reliability could not be determined automatically.
    #[default]
    Unverified,
}

impl SourceReliability {
    /// Returns the canonical `snake_case` string label for this reliability classification.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Primary => "primary",
            Self::Secondary => "secondary",
            Self::Unverified => "unverified",
        }
    }
}

impl fmt::Display for SourceReliability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Verification status of a retrieved chunk's claims or text.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum VerificationStatus {
    /// Derived from an authoritative primary source with no pending-verification markers.
    Verified,
    /// Explicitly flagged in source text as draft, under appeal, TBD, or pending verification.
    PendingVerification,
    /// Not yet verified against an authoritative primary record.
    #[default]
    Unverified,
}

impl VerificationStatus {
    /// Returns the canonical `snake_case` string label for this verification status.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::PendingVerification => "pending_verification",
            Self::Unverified => "unverified",
        }
    }
}

impl fmt::Display for VerificationStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Metadata attached to each chunk for provenance tracking.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ChunkMetadata {
    /// 1-based page number inside the source document.
    pub page_number: Option<i64>,
    /// Active section heading detected during boundary-aware chunking.
    pub section_title: Option<String>,
    /// Inclusive UTF-8 byte offset start within the source page text.
    pub char_offset_start: Option<usize>,
    /// Exclusive UTF-8 byte offset end within the source page text.
    pub char_offset_end: Option<usize>,
    /// Source authority classification inferred for this chunk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_reliability: Option<SourceReliability>,
    /// Verification status inferred for this chunk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification_status: Option<VerificationStatus>,
}

// ── Embedding ──────────────────────────────────────────────────────────────

/// Canonical model name in use for neural vector embeddings.
pub const DEFAULT_EMBEDDING_MODEL: &str = "all-MiniLM-L6-v2";

/// Canonical model name stamped when `EmbeddingEngine` falls back to FNV-1a feature hashing.
pub const HASH_FALLBACK_EMBEDDING_MODEL: &str = "fnv1a-hash-384";

/// Canonical version string for the active embedding model.
pub const DEFAULT_MODEL_VERSION: &str = "1.0";

/// The dimensionality of embeddings produced by the local model.
/// Using 384 for MiniLM-L6-v2 compatibility.
pub const EMBEDDING_DIM: usize = 384;

/// Serializes a Vec<f32> embedding to bytes for SQLite BLOB storage.
pub fn embedding_to_bytes(embedding: &[f32]) -> Vec<u8> {
    embedding.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Deserializes bytes from SQLite BLOB back to `Vec<f32>`.
///
/// # Panics
/// Never.
#[must_use]
pub fn bytes_to_embedding(bytes: &[u8]) -> Vec<f32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().copied().map(f32::from_le_bytes).collect()
}

// ── Search ─────────────────────────────────────────────────────────────────

/// Result of a RAG retrieval query — a chunk with its similarity score.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub chunk: RagChunk,
    pub similarity_score: f32,
    pub document_filename: String,
    pub document_domain: Option<String>,
}

/// Detailed RAG search result preserving raw dense cosine (`semantic_score`) and
/// channel provenance (`in_dense`, `in_sparse`) alongside the calibrated [`SearchResult`].
///
/// // ARCH: ARCHITECTURE.md §3.2 — Keeps raw neural cosine separate from RRF-calibrated
/// // `SearchResult.similarity_score` so semantic floor gates never trigger on synthetic FTS5 scores.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetailedSearchResult {
    /// Canonical search result with calibrated `similarity_score`.
    pub result: SearchResult,
    /// Raw dense cosine similarity when retrieved via the dense vector channel.
    pub semantic_score: Option<f32>,
    /// `true` when retrieved via the dense vector channel.
    pub in_dense: bool,
    /// `true` when retrieved via the sparse FTS5 BM25 channel.
    pub in_sparse: bool,
}

/// Parameters for a RAG retrieval query.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalQuery {
    pub query_text: String,
    pub user_id: String,
    pub document_ids: Option<Vec<String>>,
    pub top_k: usize,
    pub min_similarity: f32,
    /// When `true`, includes superseded document versions alongside active ones (for version-diff queries).
    #[serde(default)]
    pub include_superseded: bool,
}

impl Default for RetrievalQuery {
    fn default() -> Self {
        Self {
            query_text: String::new(),
            user_id: String::new(),
            document_ids: None,
            top_k: 5,
            min_similarity: 0.3,
            include_superseded: false,
        }
    }
}

// ── Ingestion ──────────────────────────────────────────────────────────────

/// Configuration for the PDF chunking strategy.
///
/// // ARCH: ARCHITECTURE.md §3.1 — Calibrated for `all-MiniLM-L6-v2` safe token window:
/// - 140 words (~185-210 word-pieces with contextual metadata headers) fits comfortably inside the
///   256 WordPiece limit without silent tail truncation.
/// - 28 words overlap ensures semantic continuity across chunk boundaries.
#[derive(Debug, Clone)]
pub struct ChunkingConfig {
    pub chunk_size_tokens: usize,
    pub overlap_tokens: usize,
    pub max_pages: usize,
    pub max_file_size_bytes: usize,
}

impl Default for ChunkingConfig {
    fn default() -> Self {
        Self {
            chunk_size_tokens: 140,
            overlap_tokens: 28,
            max_pages: 500,
            max_file_size_bytes: 50 * 1024 * 1024, // 50 MB
        }
    }
}

/// Result of the ingestion pipeline for a single document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestionResult {
    pub document_id: String,
    pub chunks_created: usize,
    pub detected_domain: Option<String>,
    pub page_count: usize,
    pub status: DocumentStatus,
    pub error: Option<String>,
}

// ── API Request/Response types ─────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct RagSearchQuery {
    pub query: String,
    pub top_k: Option<usize>,
    pub document_ids: Option<String>, // comma-separated
}

#[derive(Debug, Serialize)]
pub struct RagUploadResponse {
    pub document_id: String,
    pub filename: String,
    pub status: String,
    pub message: String,
}

#[derive(Debug, Serialize)]
pub struct RagDocumentDetail {
    pub document: RagDocument,
    pub chunk_count: i64,
}
