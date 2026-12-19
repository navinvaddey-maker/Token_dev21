//! Document ingestion pipeline for token_compress_engine RAG.
//!
//! Implements multi-format document processing (`.pdf`, `.docx`, `.csv`, `.tsv`, `.xlsx`,
//! `.pptx`, `.txt`, `.md`), text extraction, chunking, and embedding storage in accordance
//! with `ARCHITECTURE.md §3.1`.

use sqlx::SqlitePool;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use tracing::{error, info};
use uuid::Uuid;

use super::embed_cache::EmbeddingWindowBudget;
use super::embeddings::EmbeddingEngine;
use super::extractors;
use super::local;
use super::store::RagStore;
use super::types::{
    ChunkMetadata, ChunkingConfig, DocumentStatus, IngestionResult, RagChunk, RagDocument,
};
use crate::npae::aggressive::config::{ConfigHandle, UnifiedConfig};
use crate::utils::chunker::{ChunkingOptions, OryxTextChunker};
use crate::utils::text::OryxTextMatcher;

/// Supported Cloud RAG upload file extensions (`.pdf`, Office XML, delimited tables, and plain text).
pub const ALLOWED_CLOUD_EXTENSIONS: &[&str] = &[
    ".pdf", ".docx", ".csv", ".tsv", ".xlsx", ".pptx", ".txt", ".md",
];

/// Maximum extracted text size allowed before chunking & embedding (20 MiB).
const MAX_EXTRACTED_TEXT_BYTES: usize = 20 * 1024 * 1024;

/// RAII drop guard guaranteeing that a temporary file is deleted on exit, return, or panic.
struct TempFileGuard {
    path: std::path::PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Sanitizes an uploaded document filename to prevent path traversal and script injection.
///
/// Extracts the basename via `Path::file_name`, strips non-whitelisted characters
/// (keeping only `[A-Za-z0-9._-]`), caps the result at 128 characters (preserving any allowed
/// extension in [`ALLOWED_CLOUD_EXTENSIONS`] if present), and falls back to `"document.pdf"` if empty.
///
/// # Panics
/// Never panics.
pub fn sanitize_upload_filename(raw: &str) -> String {
    let basename = Path::new(raw)
        .file_name()
        .and_then(|os| os.to_str())
        .unwrap_or(raw);
    let filtered: String = basename
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '.' || *c == '_' || *c == '-')
        .collect();
    let trimmed = filtered.trim_matches(|c| c == ' ');
    let capped = if trimmed.len() > 128 {
        let lower = trimmed.to_ascii_lowercase();
        if let Some(ext) = ALLOWED_CLOUD_EXTENSIONS
            .iter()
            .find(|ext| lower.ends_with(*ext))
        {
            let prefix_len = 128usize.saturating_sub(ext.len());
            let prefix = &trimmed[..prefix_len];
            let actual_ext = &trimmed[trimmed.len() - ext.len()..];
            format!("{prefix}{actual_ext}")
        } else {
            trimmed[..128].to_string()
        }
    } else {
        trimmed.to_string()
    };
    if capped.is_empty() || capped == "." || capped == ".." {
        "document.pdf".to_string()
    } else {
        capped
    }
}

fn find_allowed_extension(filename: &str) -> Option<&'static str> {
    let lower = filename.to_ascii_lowercase();
    ALLOWED_CLOUD_EXTENSIONS
        .iter()
        .copied()
        .find(|ext| lower.ends_with(*ext))
}

fn is_mime_allowed_for_extension(ct_clean: &str, ext: &str) -> bool {
    if ct_clean.is_empty() || ct_clean == "application/octet-stream" {
        return true;
    }
    match ext {
        ".pdf" => ct_clean == "application/pdf",
        ".docx" => {
            ct_clean == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        }
        ".xlsx" => ct_clean == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".pptx" => {
            ct_clean == "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        }
        ".csv" => {
            matches!(
                ct_clean,
                "text/csv" | "text/plain" | "application/csv" | "application/vnd.ms-excel"
            )
        }
        ".tsv" => matches!(
            ct_clean,
            "text/tab-separated-values" | "text/plain" | "text/tsv"
        ),
        ".txt" => ct_clean == "text/plain",
        ".md" => matches!(ct_clean, "text/markdown" | "text/x-markdown" | "text/plain"),
        _ => false,
    }
}

fn validate_payload_signature(ext: &str, bytes: &[u8]) -> Result<(), String> {
    match ext {
        ".pdf" => {
            if !bytes.starts_with(b"%PDF-") {
                return Err("Invalid PDF magic bytes: file must begin with '%PDF-'".to_string());
            }
        }
        ".docx" | ".xlsx" | ".pptx" => {
            // FIX: G7 (M5) — require local file header `PK\x03\x04`; reject empty EOCD-only `PK\x05\x06`.
            if !bytes.starts_with(b"PK\x03\x04") {
                return Err(format!(
                    "Invalid {ext} magic bytes: Office Open XML files must begin with PK\\x03\\x04 ZIP header"
                ));
            }
        }
        ".csv" | ".tsv" | ".txt" | ".md" => {
            if bytes.contains(&0) {
                return Err(format!(
                    "Invalid {ext} payload: binary NUL bytes are not permitted"
                ));
            }
            if std::str::from_utf8(bytes).is_err() {
                return Err(format!("Invalid {ext} encoding: file must be valid UTF-8"));
            }
        }
        _ => {
            return Err(format!("Unsupported file extension '{ext}'"));
        }
    }
    Ok(())
}

/// Validates an uploaded multi-format Cloud RAG payload (`.pdf`, `.docx`, `.csv`, `.tsv`,
/// `.xlsx`, `.pptx`, `.txt`, `.md`) against size, filename, MIME type, and file-signature contracts.
///
/// # Arguments
/// - `content_type`: Optional HTTP `Content-Type` header.
/// - `filename`: Client-supplied filename to sanitize and validate against [`ALLOWED_CLOUD_EXTENSIONS`].
/// - `bytes`: Raw file bytes.
/// - `max_bytes`: Maximum allowed payload size in bytes.
///
/// # Errors
/// Returns `Err` with human-readable diagnostic if validation fails.
///
/// # Panics
/// Never.
pub fn validate_document_upload(
    content_type: Option<&str>,
    filename: &str,
    bytes: &[u8],
    max_bytes: usize,
) -> Result<String, String> {
    if bytes.is_empty() {
        return Err("Uploaded document byte buffer must not be empty".to_string());
    }
    if bytes.len() > max_bytes {
        return Err(format!(
            "File size ({} bytes) exceeds maximum allowed size ({} bytes)",
            bytes.len(),
            max_bytes
        ));
    }
    let sanitized = sanitize_upload_filename(filename);
    let ext = find_allowed_extension(&sanitized).ok_or_else(|| {
        format!(
            "Filename '{sanitized}' must end with an allowed extension ({})",
            ALLOWED_CLOUD_EXTENSIONS.join(", ")
        )
    })?;
    if let Some(ct) = content_type {
        let ct_clean = ct
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if !is_mime_allowed_for_extension(&ct_clean, ext) {
            return Err(format!("Invalid Content-Type '{ct}' for '{ext}' upload"));
        }
    }
    validate_payload_signature(ext, bytes)?;
    Ok(sanitized)
}

/// Validates an uploaded PDF payload against size, name, MIME type, and magic bytes contracts.
///
/// # Arguments
/// - `content_type`: Optional HTTP `Content-Type` header (must be `application/pdf` or `application/octet-stream` if provided).
/// - `filename`: Client-supplied filename to sanitize and check for `.pdf` extension.
/// - `bytes`: Raw file bytes.
/// - `max_bytes`: Maximum allowed payload size in bytes.
///
/// # Errors
/// Returns `Err` with human-readable diagnostic if validation fails.
///
/// # Panics
/// Never panics.
pub fn validate_pdf_upload(
    content_type: Option<&str>,
    filename: &str,
    bytes: &[u8],
    max_bytes: usize,
) -> Result<String, String> {
    if bytes.is_empty() {
        return Err("Uploaded PDF byte buffer must not be empty".to_string());
    }
    if bytes.len() > max_bytes {
        return Err(format!(
            "File size ({} bytes) exceeds maximum allowed size ({} bytes)",
            bytes.len(),
            max_bytes
        ));
    }
    let sanitized = sanitize_upload_filename(filename);
    if !sanitized.to_ascii_lowercase().ends_with(".pdf") {
        return Err(format!(
            "Filename must end with .pdf extension (got '{}')",
            sanitized
        ));
    }
    if let Some(ct) = content_type {
        let ct_clean = ct
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if !ct_clean.is_empty()
            && ct_clean != "application/pdf"
            && ct_clean != "application/octet-stream"
        {
            return Err(format!(
                "Invalid Content-Type '{}'; only application/pdf or application/octet-stream are allowed",
                ct
            ));
        }
    }
    if !bytes.starts_with(b"%PDF-") {
        return Err("Invalid PDF magic bytes: file must begin with '%PDF-'".to_string());
    }
    Ok(sanitized)
}

struct ScopedUploadTarget<'a> {
    tenant_id: &'a str,
    user_id: &'a str,
    filename: &'a str,
    ext: &'a str,
}

type BlockingIngestOutput = Result<(usize, Vec<RagChunk>, Option<String>), String>;

struct BlockingIngestJob<'a> {
    ext: &'a str,
    bytes: &'a [u8],
    filename: &'a str,
    doc_id: &'a str,
    config: &'a ChunkingConfig,
    embeddings_engine: EmbeddingEngine,
    unified_cfg: Option<&'a UnifiedConfig>,
    effective_date: Option<&'a str>,
    cancelled: &'a std::sync::atomic::AtomicBool,
}

/// Multi-Format Document Ingestion Pipeline.
pub struct DocumentIngester {
    store: RagStore,
    embeddings: EmbeddingEngine,
    config_handle: Option<Arc<ConfigHandle>>,
}

impl DocumentIngester {
    pub fn new(pool: SqlitePool) -> Self {
        Self {
            store: RagStore::new(pool),
            embeddings: EmbeddingEngine::new(),
            config_handle: None,
        }
    }

    pub fn with_config(pool: SqlitePool, config_handle: Arc<ConfigHandle>) -> Self {
        Self {
            store: RagStore::new(pool),
            embeddings: EmbeddingEngine::new(),
            config_handle: Some(config_handle),
        }
    }

    /// Ingest a PDF document from bytes defaulting to `'default'` tenant.
    ///
    /// # Errors
    /// Returns `Err` if file constraints fail or database writes fail.
    pub async fn ingest_pdf(
        &self,
        user_id: &str,
        filename: &str,
        bytes: &[u8],
        config: &ChunkingConfig,
    ) -> Result<IngestionResult, String> {
        self.ingest_pdf_scoped("default", user_id, filename, bytes, config)
            .await
    }

    /// Ingest a PDF document from bytes scoped to `tenant_id` and `user_id`.
    ///
    /// 1. Verifies file constraints (size, magic bytes, page count)
    /// 2. Extracts text page-by-page (via OS temp file with RAII cleanup)
    /// 3. Computes content hash to deduplicate within `(tenant_id, user_id)`
    /// 4. Auto-detects domain taxonomy from in-memory `ConfigHandle`
    /// 5. Chunks text with overlap
    /// 6. Generates local embeddings
    /// 7. Persists document + chunks to the DB transactionally
    ///
    /// # Errors
    /// Returns `Err` if validation, extraction, or DB persistence fails.
    pub async fn ingest_pdf_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        filename: &str,
        bytes: &[u8],
        config: &ChunkingConfig,
    ) -> Result<IngestionResult, String> {
        if bytes.len() > config.max_file_size_bytes {
            return Err(format!(
                "File size {} exceeds limit of {} bytes",
                bytes.len(),
                config.max_file_size_bytes
            ));
        }
        if bytes.is_empty() {
            return Err("Uploaded PDF byte buffer must not be empty".to_string());
        }
        if !bytes.starts_with(b"%PDF-") {
            return Err("Invalid PDF magic bytes: file must begin with '%PDF-'".to_string());
        }
        let target = ScopedUploadTarget {
            tenant_id,
            user_id,
            filename,
            ext: ".pdf",
        };
        self.ingest_document_with_ext(&target, bytes, config).await
    }

    /// Ingest a multi-format document (`.pdf`, `.docx`, `.csv`, `.tsv`, `.xlsx`, `.pptx`,
    /// `.txt`, `.md`) from bytes scoped to `tenant_id` and `user_id`.
    ///
    /// # Errors
    /// Returns `Err` if validation, extraction, or DB persistence fails.
    pub async fn ingest_document_scoped(
        &self,
        tenant_id: &str,
        user_id: &str,
        filename: &str,
        bytes: &[u8],
        config: &ChunkingConfig,
    ) -> Result<IngestionResult, String> {
        let sanitized =
            validate_document_upload(None, filename, bytes, config.max_file_size_bytes)?;
        let ext = find_allowed_extension(&sanitized)
            .ok_or_else(|| format!("Unsupported file extension for '{sanitized}'"))?;
        let target = ScopedUploadTarget {
            tenant_id,
            user_id,
            filename: &sanitized,
            ext,
        };
        self.ingest_document_with_ext(&target, bytes, config).await
    }

    async fn prepare_or_dedup_document(
        &self,
        target: &ScopedUploadTarget<'_>,
        sanitized_filename: &str,
        content_hash: &str,
    ) -> Result<Result<String, IngestionResult>, String> {
        if let Ok(Some(existing_doc)) = self
            .store
            .find_by_content_hash_scoped(target.tenant_id, target.user_id, content_hash)
            .await
        {
            if existing_doc.status != DocumentStatus::Failed {
                info!(
                    "Document already exists with hash {}, skipping ingestion",
                    content_hash
                );
                return Ok(Err(IngestionResult {
                    document_id: existing_doc.id,
                    chunks_created: usize::try_from(existing_doc.chunk_count.unwrap_or(0))
                        .unwrap_or(0),
                    detected_domain: existing_doc.domain,
                    page_count: usize::try_from(existing_doc.page_count.unwrap_or(0)).unwrap_or(0),
                    status: existing_doc.status,
                    error: None,
                }));
            }

            info!(
                "Document with hash {content_hash} was previously failed; cleaning up failed record"
            );
            if let Err(err) = self
                .store
                .delete_document_scoped(target.tenant_id, target.user_id, &existing_doc.id)
                .await
            {
                tracing::warn!(
                    tenant_id = %target.tenant_id,
                    user_id = %target.user_id,
                    doc_id = %existing_doc.id,
                    error = %err,
                    "Failed to delete previous failed document before re-ingestion"
                );
            }
        }

        let doc_id = Uuid::new_v4().to_string();
        let initial_doc = RagDocument {
            id: doc_id.clone(),
            user_id: target.user_id.to_string(),
            filename: sanitized_filename.to_string(),
            domain: None,
            content_hash: content_hash.to_string(),
            page_count: None,
            chunk_count: None,
            status: DocumentStatus::Processing,
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            collection_id: None,
            effective_date: None,
            version_label: None,
            supersedes_document_id: None,
        };

        // FIX: C2 / H2 — handle unique-index dedup race cleanly via active-hash lookup.
        if let Err(e) = self
            .store
            .insert_document_with_tenant(&initial_doc, target.tenant_id)
            .await
        {
            match self
                .store
                .find_active_by_content_hash_scoped(target.tenant_id, target.user_id, content_hash)
                .await
            {
                Ok(Some(existing_doc)) => {
                    info!(
                        "Concurrent upload resolved via unique content hash {} (doc_id={})",
                        content_hash, existing_doc.id
                    );
                    return Ok(Err(IngestionResult {
                        document_id: existing_doc.id,
                        chunks_created: usize::try_from(existing_doc.chunk_count.unwrap_or(0))
                            .unwrap_or(0),
                        detected_domain: existing_doc.domain,
                        page_count: usize::try_from(existing_doc.page_count.unwrap_or(0))
                            .unwrap_or(0),
                        status: existing_doc.status,
                        error: None,
                    }));
                }
                Ok(None) => {}
                Err(lookup_err) => {
                    tracing::warn!(
                        tenant_id = %target.tenant_id,
                        user_id = %target.user_id,
                        error = %lookup_err,
                        "Active content-hash lookup failed during concurrent insert recovery"
                    );
                }
            }
            return Err(format!("Failed to insert document metadata: {e}"));
        }

        Ok(Ok(doc_id))
    }

    async fn ingest_document_with_ext(
        &self,
        target: &ScopedUploadTarget<'_>,
        bytes: &[u8],
        config: &ChunkingConfig,
    ) -> Result<IngestionResult, String> {
        let sanitized_filename = sanitize_upload_filename(target.filename);
        let content_hash = crate::utils::hash::OryxHasher::compute_sha256_hex_digest(bytes);
        let doc_id = match self
            .prepare_or_dedup_document(target, &sanitized_filename, &content_hash)
            .await?
        {
            Ok(id) => id,
            Err(existing) => return Ok(existing),
        };

        let doc_id_clone = doc_id.clone();
        let filename_for_chunking = sanitized_filename;
        let ext_owned = target.ext.to_string();
        let bytes_vec = bytes.to_vec();
        let config_clone = config.clone();
        let embeddings_engine = self.embeddings;
        let unified_cfg_opt = self.config_handle.as_ref().map(|h| h.read_arc());
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancelled_worker = Arc::clone(&cancelled);

        let timeout_result = tokio::time::timeout(
            std::time::Duration::from_secs(55),
            tokio::task::spawn_blocking(move || {
                process_document_blocking(&BlockingIngestJob {
                    ext: &ext_owned,
                    bytes: &bytes_vec,
                    filename: &filename_for_chunking,
                    doc_id: &doc_id_clone,
                    config: &config_clone,
                    embeddings_engine,
                    unified_cfg: unified_cfg_opt.as_deref(),
                    effective_date: None,
                    cancelled: &cancelled_worker,
                })
            }),
        )
        .await;

        let Ok(result) = timeout_result else {
            cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
            if let Err(status_err) = self
                .store
                .update_document_status(&doc_id, DocumentStatus::Failed, 0, 0, None)
                .await
            {
                tracing::warn!(doc_id = %doc_id, error = %status_err, "Failed to update timed-out document status");
            }
            return Err("Document extraction timed out".to_string());
        };

        self.finalize_ingestion_result(&doc_id, result).await
    }

    async fn finalize_ingestion_result(
        &self,
        doc_id: &str,
        result: Result<BlockingIngestOutput, tokio::task::JoinError>,
    ) -> Result<IngestionResult, String> {
        match result {
            Ok(Ok((page_count, chunks, detected_domain))) => {
                let chunk_count = chunks.len();
                // ARCH: ARCHITECTURE.md §3.1 — Atomically commit chunks and Ready status in one tx.
                if let Err(e) = self
                    .store
                    .commit_ingested_document_chunks(
                        doc_id,
                        &chunks,
                        i64::try_from(page_count).unwrap_or(i64::MAX),
                        detected_domain.as_deref(),
                    )
                    .await
                {
                    error!(
                        "Failed to atomically commit chunks for document {}: {}",
                        doc_id, e
                    );
                    if let Err(status_err) = self
                        .store
                        .update_document_status(doc_id, DocumentStatus::Failed, 0, 0, None)
                        .await
                    {
                        tracing::warn!(doc_id = %doc_id, error = %status_err, "Failed to update failed document status after atomic commit error");
                    }
                    return Err(format!("Database error committing chunks: {}", e));
                }

                Ok(IngestionResult {
                    document_id: doc_id.to_string(),
                    chunks_created: chunk_count,
                    detected_domain,
                    page_count,
                    status: DocumentStatus::Ready,
                    error: None,
                })
            }
            Ok(Err(err_msg)) => {
                error!("Ingestion process failed for {}: {}", doc_id, err_msg);
                if let Err(status_err) = self
                    .store
                    .update_document_status(doc_id, DocumentStatus::Failed, 0, 0, None)
                    .await
                {
                    tracing::warn!(doc_id = %doc_id, error = %status_err, "Failed to update failed document status");
                }
                Ok(IngestionResult {
                    document_id: doc_id.to_string(),
                    chunks_created: 0,
                    detected_domain: None,
                    page_count: 0,
                    status: DocumentStatus::Failed,
                    error: Some(err_msg),
                })
            }
            Err(join_err) => {
                error!("Ingestion task panicked for {}: {:?}", doc_id, join_err);
                if let Err(status_err) = self
                    .store
                    .update_document_status(doc_id, DocumentStatus::Failed, 0, 0, None)
                    .await
                {
                    tracing::warn!(doc_id = %doc_id, error = %status_err, "Failed to update panicked document status");
                }
                Ok(IngestionResult {
                    document_id: doc_id.to_string(),
                    chunks_created: 0,
                    detected_domain: None,
                    page_count: 0,
                    status: DocumentStatus::Failed,
                    error: Some("Internal task join error".to_string()),
                })
            }
        }
    }
}

fn extract_pages_for_extension(
    ext: &str,
    bytes: &[u8],
    display_name: &str,
) -> Result<Vec<String>, String> {
    match ext {
        ".pdf" => {
            let temp_path = std::env::temp_dir().join(format!("tce_upload_{}.pdf", Uuid::new_v4()));
            let _guard = TempFileGuard {
                path: temp_path.clone(),
            };
            let mut file = File::create(&temp_path)
                .map_err(|e| format!("Failed to create temp PDF file: {e}"))?;
            file.write_all(bytes)
                .map_err(|e| format!("Failed to write to temp PDF file: {e}"))?;
            pdf_extract::extract_text_by_pages(&temp_path)
                .map_err(|e| format!("Failed to extract text from PDF: {e:?}"))
        }
        ".docx" => local::extract_docx_pages(bytes, display_name).map_err(|e| e.to_string()),
        ".csv" => extractors::extract_csv_or_tsv_pages(bytes, ',', display_name)
            .map_err(|e| e.to_string()),
        ".tsv" => extractors::extract_csv_or_tsv_pages(bytes, '\t', display_name)
            .map_err(|e| e.to_string()),
        ".xlsx" => extractors::extract_xlsx_pages(bytes, display_name).map_err(|e| e.to_string()),
        ".pptx" => extractors::extract_pptx_pages(bytes, display_name).map_err(|e| e.to_string()),
        ".txt" | ".md" => {
            local::extract_document_pages(ext, bytes, display_name).map_err(|e| e.to_string())
        }
        other => Err(format!("Unsupported extension '{other}'")),
    }
}

fn process_document_blocking(job: &BlockingIngestJob<'_>) -> BlockingIngestOutput {
    let pages = extract_pages_for_extension(job.ext, job.bytes, job.filename)?;
    if pages.is_empty() {
        return Err("Document contains no extractable text".to_string());
    }
    let total_text_bytes: usize = pages.iter().map(String::len).sum();
    if total_text_bytes > MAX_EXTRACTED_TEXT_BYTES {
        return Err(format!(
            "Extracted text size ({total_text_bytes} bytes) exceeds maximum allowed limit of {MAX_EXTRACTED_TEXT_BYTES} bytes"
        ));
    }
    if pages.len() > job.config.max_pages {
        return Err(format!(
            "Document page count {} exceeds maximum allowed page count {}",
            pages.len(),
            job.config.max_pages
        ));
    }

    let domain_sample_text = pages.iter().take(5).cloned().collect::<Vec<_>>().join("\n");
    let detected_domain = detect_domain(&domain_sample_text, job.unified_cfg);

    // FIX: C2 / M3 — stamp the actual embedding model & version used for each batch
    // so runtime ONNX fallback never labels hash vectors as neural ONNX embeddings.
    let active_model = job.embeddings_engine.active_model_name();
    let active_version = job.embeddings_engine.active_model_version();
    let mut chunks = chunk_text(
        &pages,
        job.filename,
        job.config,
        active_model,
        active_version,
    );
    const EMBED_BATCH_SIZE: usize = 32;
    for batch in chunks.chunks_mut(EMBED_BATCH_SIZE) {
        if job.cancelled.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("Document ingestion cancelled due to timeout".to_string());
        }
        let contextual_texts: Vec<String> = batch
            .iter()
            .map(|c| {
                let meta = c.metadata.as_ref();
                OryxTextChunker::format_contextual_embedding_text(
                    job.filename,
                    meta.and_then(|m| m.section_title.as_deref()),
                    meta.and_then(|m| m.page_number),
                    job.effective_date,
                    &c.content,
                )
            })
            .collect();
        let text_refs: Vec<&str> = contextual_texts.iter().map(String::as_str).collect();
        let (vectors, batch_model, batch_version) =
            job.embeddings_engine.embed_batch_with_model(&text_refs);
        for (chunk, vector) in batch.iter_mut().zip(vectors.into_iter()) {
            chunk.document_id = job.doc_id.to_string();
            chunk.embedding = Some(vector);
            chunk.embedding_model = batch_model.to_string();
            chunk.model_version = batch_version.to_string();
        }
    }

    Ok((pages.len(), chunks, detected_domain))
}

/// Auto-detects domain from text against unified domain taxonomy using whole-word/phrase
/// boundary matching.
///
/// Uses in-memory `config` if provided without reading from disk (GAP-37);
/// falls back to loading `config/unified.json` from disk if `config` is `None`.
///
/// # Panics
/// Never panics.
pub fn detect_domain(text: &str, config: Option<&UnifiedConfig>) -> Option<String> {
    let text_lower = text.to_lowercase();

    if let Some(cfg) = config {
        return score_domain_taxonomy(
            &text_lower,
            cfg.domain_taxonomy
                .iter()
                .map(|dt| (dt.domain.as_str(), dt.keywords.as_slice())),
        );
    }

    let config_path = "config/unified.json";
    let config_data = match std::fs::read_to_string(config_path) {
        Ok(data) => data,
        Err(_) => return None,
    };

    #[derive(serde::Deserialize)]
    struct MiniTaxonomy {
        domain_taxonomy: Vec<MiniDomainTaxonomy>,
    }
    #[derive(serde::Deserialize)]
    struct MiniDomainTaxonomy {
        domain: String,
        keywords: Vec<String>,
    }

    let taxonomy: MiniTaxonomy = match serde_json::from_str(&config_data) {
        Ok(t) => t,
        Err(_) => return None,
    };

    score_domain_taxonomy(
        &text_lower,
        taxonomy
            .domain_taxonomy
            .iter()
            .map(|dt| (dt.domain.as_str(), dt.keywords.as_slice())),
    )
}

/// Scores domain taxonomy entries against `text_lower` using word/phrase boundary checks.
fn score_domain_taxonomy<'a>(
    text_lower: &str,
    entries: impl Iterator<Item = (&'a str, &'a [String])>,
) -> Option<String> {
    let mut best_domain: Option<String> = None;
    let mut max_matches = 0usize;

    for (domain, keywords) in entries {
        let mut matches = 0usize;
        for kw in keywords {
            let kw_lower = kw.to_lowercase();
            if OryxTextMatcher::contains_whole_word_or_phrase(text_lower, &kw_lower) {
                matches += 1;
            }
        }
        if matches > max_matches && matches > 0 {
            max_matches = matches;
            best_domain = Some(domain.to_string());
        }
    }

    best_domain
}

/// Boundary-aware chunking backed by [`OryxTextChunker::chunk_pages`], bounded by the active
/// embedding model's safe token window via [`EmbeddingWindowBudget`].
///
/// Preserves sentence, citation, paragraph, and table boundaries while attaching active
/// `section_title`, UTF-8 byte offsets, `source_reliability`, and `verification_status`.
///
/// # Panics
/// Never.
fn chunk_text(
    pages: &[String],
    source_file: &str,
    config: &ChunkingConfig,
    embedding_model: &str,
    model_version: &str,
) -> Vec<RagChunk> {
    // ARCH: ARCHITECTURE.md §3.1 — When using the default chunk size, adopt the active model's
    // safe word window (320 words for BGE vs 140 words for MiniLM); otherwise cap caller budgets
    // to the active model's window.
    let model_word_cap = EmbeddingWindowBudget::max_chunk_words_for_model(embedding_model).max(1);
    let target_words = if config.chunk_size_tokens == ChunkingConfig::default().chunk_size_tokens {
        model_word_cap
    } else {
        config.chunk_size_tokens.max(1).min(model_word_cap)
    };
    let max_words = target_words
        .saturating_add((target_words * 3) / 10)
        .max(target_words)
        .min(model_word_cap.saturating_add(model_word_cap / 5));
    let overlap_words = config.overlap_tokens.min(target_words / 2);
    let opts = ChunkingOptions {
        target_words,
        max_words,
        overlap_words,
        min_chunk_words: 12,
    };

    OryxTextChunker::chunk_pages(pages, source_file, &opts)
        .into_iter()
        .map(|draft| {
            let metadata = ChunkMetadata {
                page_number: Some(i64::from(draft.page_number)),
                section_title: draft.section_title,
                char_offset_start: Some(draft.char_offset_start),
                char_offset_end: Some(draft.char_offset_end),
                source_reliability: Some(draft.source_reliability),
                verification_status: Some(draft.verification_status),
            };
            RagChunk {
                id: Uuid::new_v4().to_string(),
                document_id: String::new(), // Filled by caller
                chunk_index: i64::try_from(draft.chunk_index).unwrap_or(i64::MAX),
                content: draft.content,
                embedding: None, // Filled by caller
                metadata: Some(metadata),
                token_count: Some(i64::try_from(draft.word_count).unwrap_or(i64::MAX)),
                created_at: chrono::Utc::now(),
                embedding_model: embedding_model.to_string(),
                model_version: model_version.to_string(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npae::aggressive::config::DomainTaxonomy;

    #[test]
    fn test_sanitize_upload_filename() {
        assert_eq!(
            sanitize_upload_filename("../../etc/passwd.pdf"),
            "passwd.pdf"
        );
        assert_eq!(
            sanitize_upload_filename("upload<script>alert(1)</script>.pdf"),
            "script.pdf"
        );
        assert_eq!(
            sanitize_upload_filename("upload<script>.pdf"),
            "uploadscript.pdf"
        );
        assert_eq!(sanitize_upload_filename(""), "document.pdf");
        assert_eq!(sanitize_upload_filename(".."), "document.pdf");
        let long_name = format!("{}.pdf", "a".repeat(200));
        let sanitized = sanitize_upload_filename(&long_name);
        assert!(sanitized.len() <= 128);
        assert!(sanitized.ends_with(".pdf"));
    }

    #[test]
    fn test_validate_pdf_upload() {
        let valid_bytes = b"%PDF-1.7 valid content";
        let res = validate_pdf_upload(
            Some("application/pdf"),
            "test_document.pdf",
            valid_bytes,
            1024 * 1024,
        );
        assert!(res.is_ok());
        assert_eq!(res.unwrap(), "test_document.pdf");

        // Reject empty
        assert!(validate_pdf_upload(None, "doc.pdf", b"", 1024).is_err());

        // Reject non-PDF magic bytes
        assert!(validate_pdf_upload(None, "doc.pdf", b"NOT_PDF", 1024).is_err());

        // Reject non-PDF extension
        assert!(validate_pdf_upload(None, "doc.exe", valid_bytes, 1024).is_err());

        // Reject invalid MIME type
        assert!(validate_pdf_upload(Some("text/html"), "doc.pdf", valid_bytes, 1024).is_err());
        assert!(validate_pdf_upload(Some("image/png"), "doc.pdf", valid_bytes, 1024).is_err());

        // Allow application/octet-stream
        assert!(validate_pdf_upload(
            Some("application/octet-stream"),
            "doc.pdf",
            valid_bytes,
            1024
        )
        .is_ok());
    }

    #[test]
    fn test_detect_domain_in_memory() {
        let taxonomy = vec![DomainTaxonomy {
            domain: "pharma".to_string(),
            keywords: vec!["clinical trial".to_string(), "fda approval".to_string()],
            ..Default::default()
        }];
        let config = UnifiedConfig {
            domain_taxonomy: taxonomy,
            roles: vec![],
            constraints: vec![],
        };
        let domain = detect_domain(
            "This protocol outlines a clinical trial for Phase II.",
            Some(&config),
        );
        assert_eq!(domain.as_deref(), Some("pharma"));
    }

    #[test]
    fn test_detect_domain_respects_whole_word_boundaries() {
        let taxonomy = vec![
            DomainTaxonomy {
                domain: "software".to_string(),
                keywords: vec!["app".to_string()],
                ..Default::default()
            },
            DomainTaxonomy {
                domain: "finance".to_string(),
                keywords: vec!["earn".to_string()],
                ..Default::default()
            },
        ];
        let config = UnifiedConfig {
            domain_taxonomy: taxonomy,
            roles: vec![],
            constraints: vec![],
        };
        // Substrings inside "appraisal" and "learn" must NOT match "app" or "earn".
        assert_eq!(
            detect_domain(
                "Please learn how home appraisal values appreciate over time.",
                Some(&config)
            ),
            None
        );
        assert_eq!(
            detect_domain(
                "We built a new app for enterprise customers.",
                Some(&config)
            )
            .as_deref(),
            Some("software")
        );
    }

    #[test]
    fn test_chunk_text_caps_word_budget_by_active_model_window() {
        let long_page = (0..450)
            .map(|i| format!("Sentence {i} verifies bounded embedding window chunking."))
            .collect::<Vec<_>>()
            .join(" ");
        let oversized_cfg = ChunkingConfig {
            chunk_size_tokens: 400,
            overlap_tokens: 40,
            ..Default::default()
        };

        let minilm_chunks = chunk_text(
            std::slice::from_ref(&long_page),
            "spec.pdf",
            &oversized_cfg,
            crate::rag::types::DEFAULT_EMBEDDING_MODEL,
            "1.0",
        );
        assert!(minilm_chunks.len() > 1);
        for c in &minilm_chunks {
            let wc = c.content.split_whitespace().count();
            assert!(
                wc <= 168,
                "MiniLM chunk exceeded capped max_words (got {wc})"
            );
        }

        let bge_chunks = chunk_text(
            std::slice::from_ref(&long_page),
            "spec.pdf",
            &oversized_cfg,
            "BAAI/bge-small-en-v1.5",
            "1.0",
        );
        assert!(bge_chunks.len() < minilm_chunks.len());

        // With ChunkingConfig::default(), BGE expands to its 320-word window while MiniLM stays at 140.
        let default_cfg = ChunkingConfig::default();
        let default_minilm = chunk_text(
            std::slice::from_ref(&long_page),
            "spec.pdf",
            &default_cfg,
            crate::rag::types::DEFAULT_EMBEDDING_MODEL,
            "1.0",
        );
        let default_bge = chunk_text(
            &[long_page],
            "spec.pdf",
            &default_cfg,
            "bge-small-en-v1.5",
            "1.0",
        );
        assert!(default_bge.len() < default_minilm.len());
    }

    #[test]
    fn test_validate_document_upload_all_formats_and_security_guards() {
        let pk_zip = b"PK\x03\x04dummy-zip-payload";
        assert_eq!(
            validate_document_upload(
                Some("application/pdf"),
                "deck.pdf",
                b"%PDF-1.7\ncontent",
                4096
            ),
            Ok("deck.pdf".to_string())
        );
        assert_eq!(
            validate_document_upload(
                Some("application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
                "memo.docx",
                pk_zip,
                4096
            ),
            Ok("memo.docx".to_string())
        );
        assert_eq!(
            validate_document_upload(
                Some("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
                "financials.xlsx",
                pk_zip,
                4096
            ),
            Ok("financials.xlsx".to_string())
        );
        assert_eq!(
            validate_document_upload(
                Some("application/vnd.openxmlformats-officedocument.presentationml.presentation"),
                "pitch.pptx",
                pk_zip,
                4096
            ),
            Ok("pitch.pptx".to_string())
        );
        assert_eq!(
            validate_document_upload(Some("text/csv"), "kpis.csv", b"ARR,Burn\n4.2M,180K", 4096),
            Ok("kpis.csv".to_string())
        );
        assert_eq!(
            validate_document_upload(
                Some("text/tab-separated-values"),
                "kpis.tsv",
                b"ARR\tBurn\n4.2M\t180K",
                4096
            ),
            Ok("kpis.tsv".to_string())
        );
        assert_eq!(
            validate_document_upload(Some("text/plain"), "notes.txt", b"Runway 18m", 4096),
            Ok("notes.txt".to_string())
        );
        assert_eq!(
            validate_document_upload(
                Some("text/markdown"),
                "readme.md",
                b"# KPIs\nARR $4.2M",
                4096
            ),
            Ok("readme.md".to_string())
        );

        // Long filenames preserve .xlsx / .pptx extensions cleanly when capped at 128 chars
        let long_xlsx = format!("{}.xlsx", "x".repeat(200));
        let capped_xlsx = sanitize_upload_filename(&long_xlsx);
        assert!(
            capped_xlsx.len() <= 128
                && Path::new(&capped_xlsx)
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("xlsx"))
        );

        // Reject wrong magic bytes, NUL bytes in CSV, wrong MIME types, and disallowed extensions
        assert!(validate_document_upload(None, "fake.xlsx", b"NOT_A_ZIP", 4096).is_err());
        assert!(validate_document_upload(None, "fake.pptx", b"NOT_A_ZIP", 4096).is_err());
        assert!(validate_document_upload(None, "fake.pdf", pk_zip, 4096).is_err());
        assert!(validate_document_upload(None, "bad.csv", b"ARR,\x00Burn", 4096).is_err());
        assert!(validate_document_upload(None, "bad.csv", &[0xFF, 0xFE, 0xFD], 4096).is_err());
        assert!(validate_document_upload(None, "malware.exe", b"MZ...", 4096).is_err());
        assert!(validate_document_upload(None, "page.html", b"<html>hi</html>", 4096).is_err());
        assert!(
            validate_document_upload(Some("text/html"), "kpis.csv", b"a,b\n1,2", 4096).is_err()
        );
        assert!(
            validate_document_upload(Some("application/pdf"), "model.xlsx", pk_zip, 4096).is_err()
        );

        // Reject empty-archive EOCD-only PK\x05\x06 signature for OOXML formats
        let empty_zip =
            b"PK\x05\x06\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00";
        assert!(validate_document_upload(None, "empty.docx", empty_zip, 4096).is_err());
        assert!(validate_document_upload(None, "empty.xlsx", empty_zip, 4096).is_err());
        assert!(validate_document_upload(None, "empty.pptx", empty_zip, 4096).is_err());

        // Non-ASCII >128-byte filename must never panic on byte-slicing and preserves allowed ext
        let non_ascii_name = format!("{}pitch_deck.xlsx", "🚀".repeat(50));
        let non_ascii_sanitized = sanitize_upload_filename(&non_ascii_name);
        assert!(
            non_ascii_sanitized.len() <= 128
                && Path::new(&non_ascii_sanitized)
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("xlsx"))
        );
    }
}
