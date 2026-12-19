//! Cloud RAG document ingestion, search, deletion, and health HTTP handlers.
//!
//! // ARCH: ARCHITECTURE.md §2 Full Component Map, §9 RAG Rules — Tenant-isolated RAG API surface.

use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::IntoResponse,
    Extension, Json,
};
use serde::Deserialize;

use super::middleware::{
    validate_prompt_byte_and_word_bounds, PaginationParams, MAX_PDF_UPLOAD_BYTES,
    REQUEST_TIMEOUT_SECS,
};
use crate::{data::Repository, domain::AuthContext, errors::AppError, AppState};

/// Streams and validates a bounded `multipart/form-data` document upload up to [`MAX_PDF_UPLOAD_BYTES`].
async fn read_bounded_document_upload(
    multipart: &mut axum::extract::Multipart,
) -> Result<(String, String, Vec<u8>), AppError> {
    let mut raw_filename = String::new();
    let mut content_type: Option<String> = None;
    let mut file_bytes: Vec<u8> = Vec::new();
    let mut found_file = false;

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|e| AppError::Validation(e.to_string()))?
    {
        if field.name() == Some("file") {
            found_file = true;
            raw_filename = field.file_name().unwrap_or("document.pdf").to_string();
            content_type = field.content_type().map(str::to_string);

            // Stream chunks with incremental cap so oversized payloads abort before exhausting RAM.
            while let Some(chunk) = field
                .chunk()
                .await
                .map_err(|e| AppError::Validation(e.to_string()))?
            {
                if file_bytes.len().saturating_add(chunk.len()) > MAX_PDF_UPLOAD_BYTES {
                    return Err(AppError::Validation(format!(
                        "File exceeds maximum allowed size of {MAX_PDF_UPLOAD_BYTES} bytes"
                    )));
                }
                file_bytes.extend_from_slice(&chunk);
            }
            break;
        }
    }

    if !found_file || file_bytes.is_empty() {
        return Err(AppError::Validation(
            "No file uploaded or file is empty".into(),
        ));
    }

    let sanitized_filename = crate::rag::ingest::validate_document_upload(
        content_type.as_deref(),
        &raw_filename,
        &file_bytes,
        MAX_PDF_UPLOAD_BYTES,
    )
    .map_err(AppError::Validation)?;

    Ok((sanitized_filename, raw_filename, file_bytes))
}

/// Parameters for a background multi-format document ingestion task.
struct BackgroundDocumentIngestJob {
    permit: tokio::sync::OwnedSemaphorePermit,
    tenant_id: String,
    owner_user_id: String,
    filename: String,
    file_bytes: Vec<u8>,
    admin_user_id: Option<String>,
}

/// Spawns bounded background document ingestion holding `job.permit` until completion or 65s timeout.
fn spawn_background_document_ingestion(state: &AppState, job: BackgroundDocumentIngestJob) {
    let ingester = crate::rag::ingest::DocumentIngester::with_config(
        state.pool.clone(),
        state.npae_config.clone(),
    );
    let config = crate::rag::types::ChunkingConfig::default();

    tokio::spawn(async move {
        let BackgroundDocumentIngestJob {
            permit: _permit,
            tenant_id,
            owner_user_id,
            filename,
            file_bytes,
            admin_user_id,
        } = job;
        let ingest_fut = ingester.ingest_document_scoped(
            &tenant_id,
            &owner_user_id,
            &filename,
            &file_bytes,
            &config,
        );
        match tokio::time::timeout(std::time::Duration::from_secs(65), ingest_fut).await {
            Ok(Ok(result)) => {
                // FIX: G7 (M5) — inspect `result.status` so failed extractions stored as
                // `DocumentStatus::Failed` are logged as errors, never misreported as complete.
                if result.status == crate::rag::types::DocumentStatus::Ready {
                    if let Some(ref admin_id) = admin_user_id {
                        tracing::info!(
                            admin_id = %admin_id,
                            tenant_id = %tenant_id,
                            owner_id = %owner_user_id,
                            document_id = %result.document_id,
                            chunks = result.chunks_created,
                            domain = ?result.detected_domain,
                            "Admin RAG upload complete"
                        );
                    }
                } else if let Some(ref admin_id) = admin_user_id {
                    tracing::error!(
                        admin_id = %admin_id,
                        tenant_id = %tenant_id,
                        owner_id = %owner_user_id,
                        document_id = %result.document_id,
                        status = ?result.status,
                        error = ?result.error,
                        "Admin RAG upload failed during background extraction"
                    );
                } else {
                    tracing::error!(
                        tenant_id = %tenant_id,
                        user_id = %owner_user_id,
                        document_id = %result.document_id,
                        status = ?result.status,
                        error = ?result.error,
                        "Background RAG document ingestion failed during extraction"
                    );
                }
            }
            Ok(Err(e)) => {
                if let Some(ref admin_id) = admin_user_id {
                    tracing::error!(
                        admin_id = %admin_id,
                        tenant_id = %tenant_id,
                        owner_id = %owner_user_id,
                        error = %e,
                        "Admin RAG upload failed"
                    );
                } else {
                    tracing::error!(
                        tenant_id = %tenant_id,
                        user_id = %owner_user_id,
                        error = %e,
                        "Background RAG document ingestion failed"
                    );
                }
            }
            Err(_) => {
                if let Some(ref admin_id) = admin_user_id {
                    tracing::error!(
                        admin_id = %admin_id,
                        tenant_id = %tenant_id,
                        owner_id = %owner_user_id,
                        "Admin RAG upload timed out"
                    );
                } else {
                    tracing::error!(
                        tenant_id = %tenant_id,
                        user_id = %owner_user_id,
                        "Background RAG document ingestion timed out"
                    );
                }
            }
        }
    });
}

/// Checks backing database connectivity for the RAG subsystem via `GET /api/rag/health`.
pub(crate) async fn rag_health(State(state): State<AppState>) -> axum::response::Response {
    let db_healthy = Repository::verify_database_connectivity(&state.pool).await;
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "status": if db_healthy { "healthy" } else { "unhealthy" },
            "subsystem": "rag",
            "timestamp": chrono::Utc::now().to_rfc3339(),
        })),
    )
        .into_response()
}

/// Accepts a user document upload (`.pdf`, `.docx`, `.csv`, `.tsv`, `.xlsx`, `.pptx`, `.txt`, `.md`)
/// and dispatches background ingestion via `POST /api/rag/upload`.
pub(crate) async fn rag_upload(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
    mut multipart: axum::extract::Multipart,
) -> Result<axum::response::Response, AppError> {
    let permit = state
        .pdf_ingest_sem
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            AppError::TooManyRequests(
                "Document ingestion queue is busy; please retry shortly".into(),
            )
        })?;

    let (sanitized_filename, _, file_bytes) = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        read_bounded_document_upload(&mut multipart),
    )
    .await
    .map_err(|_| AppError::Timeout("Upload read timed out".into()))??;

    spawn_background_document_ingestion(
        &state,
        BackgroundDocumentIngestJob {
            permit,
            tenant_id: auth.tenant_id,
            owner_user_id: auth.user_id,
            filename: sanitized_filename.clone(),
            file_bytes,
            admin_user_id: None,
        },
    );

    Ok((
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "status": "processing",
            "filename": sanitized_filename,
            "message": "File upload accepted. Processing started in the background."
        })),
    )
        .into_response())
}

/// Lists RAG documents owned by the authenticated user within their tenant via `GET /api/rag/documents`.
pub(crate) async fn rag_list_documents(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
    Query(params): Query<PaginationParams>,
) -> Result<axum::response::Response, AppError> {
    let limit = params.limit.unwrap_or(50).clamp(1, 100);
    let offset = params.offset.unwrap_or(0).max(0);

    let docs = state
        .rag_store
        .list_documents_scoped(&auth.tenant_id, &auth.user_id, limit, offset)
        .await
        .map_err(AppError::Database)?;

    Ok((StatusCode::OK, Json(docs)).into_response())
}

/// Fetches a single RAG document and its chunk count via `GET /api/rag/documents/:id`.
pub(crate) async fn rag_get_document(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
    Path(id): Path<String>,
) -> Result<axum::response::Response, AppError> {
    let doc = state
        .rag_store
        .get_document_scoped(&auth.tenant_id, &auth.user_id, &id)
        .await
        .map_err(AppError::Database)?
        .ok_or_else(|| AppError::NotFound("Document not found".into()))?;

    let chunk_count = state
        .rag_store
        .get_chunk_count(&id)
        .await
        .map_err(AppError::Database)?;

    Ok((
        StatusCode::OK,
        Json(serde_json::json!({
            "document": doc,
            "chunk_count": chunk_count,
        })),
    )
        .into_response())
}

/// Deletes a user's RAG document and its chunks via `DELETE /api/rag/documents/:id`.
pub(crate) async fn rag_delete_document(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
    Path(id): Path<String>,
) -> Result<axum::response::Response, AppError> {
    let deleted = state
        .rag_store
        .delete_document_scoped(&auth.tenant_id, &auth.user_id, &id)
        .await
        .map_err(AppError::Database)?;

    if !deleted {
        return Err(AppError::NotFound(
            "Document not found or access denied".into(),
        ));
    }

    Ok((
        StatusCode::OK,
        Json(serde_json::json!({
            "status": "success",
            "message": "Document and all related chunks deleted"
        })),
    )
        .into_response())
}

/// Executes hybrid RAG search scoped to `(tenant_id, user_id)` via `GET /api/rag/search`.
pub(crate) async fn rag_search(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
    Query(params): Query<crate::rag::types::RagSearchQuery>,
) -> Result<axum::response::Response, AppError> {
    validate_prompt_byte_and_word_bounds(&params.query)?;

    let doc_ids: Option<Vec<String>> = params.document_ids.map(|s| {
        s.split(',')
            .map(|id| id.trim().to_string())
            .filter(|id| !id.is_empty())
            .collect()
    });

    let query = crate::rag::types::RetrievalQuery {
        query_text: params.query,
        user_id: auth.user_id.clone(),
        document_ids: doc_ids,
        top_k: params.top_k.unwrap_or(5).clamp(1, 20),
        min_similarity: 0.25,
        include_superseded: false,
    };

    let retriever = crate::rag::retriever::DocumentRetriever::new((*state.rag_store).clone());
    let results = tokio::time::timeout(
        std::time::Duration::from_secs(REQUEST_TIMEOUT_SECS),
        retriever.retrieve_scoped(&auth.tenant_id, &query, None),
    )
    .await
    .map_err(|_| AppError::Timeout("RAG search timed out".into()))?
    .map_err(AppError::Engine)?;

    Ok((StatusCode::OK, Json(results)).into_response())
}

/// Optional query parameters for `POST /api/admin/rag/upload`.
#[derive(Debug, serde::Deserialize)]
pub(crate) struct AdminRagUploadParams {
    target_user_id: Option<String>,
}

/// Accepts a tenant-admin PDF upload via `POST /api/admin/rag/upload`.
pub(crate) async fn admin_rag_upload(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
    Query(params): Query<AdminRagUploadParams>,
    mut multipart: axum::extract::Multipart,
) -> Result<axum::response::Response, AppError> {
    let (owner_id, owner_tenant_id) = if let Some(target_id) = params.target_user_id {
        let user = Repository::find_user_by_id(&state.pool, &target_id)
            .await
            .map_err(AppError::Database)?
            .ok_or_else(|| AppError::NotFound("Target user not found".into()))?;
        if user.tenant_id != auth.tenant_id {
            return Err(AppError::NotFound("Target user not found".into()));
        }
        (user.id, user.tenant_id)
    } else {
        (auth.user_id.clone(), auth.tenant_id.clone())
    };

    let permit = state
        .pdf_ingest_sem
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            AppError::TooManyRequests(
                "Document ingestion queue is busy; please retry shortly".into(),
            )
        })?;

    let (sanitized_filename, _, file_bytes) = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        read_bounded_document_upload(&mut multipart),
    )
    .await
    .map_err(|_| AppError::Timeout("Upload read timed out".into()))??;

    spawn_background_document_ingestion(
        &state,
        BackgroundDocumentIngestJob {
            permit,
            tenant_id: owner_tenant_id,
            owner_user_id: owner_id.clone(),
            filename: sanitized_filename.clone(),
            file_bytes,
            admin_user_id: Some(auth.user_id.clone()),
        },
    );

    Ok((
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "status": "processing",
            "filename": sanitized_filename,
            "owner_user_id": owner_id,
            "uploaded_by": auth.user_id,
            "message": "Document accepted. Text extraction and embedding running in the background."
        })),
    )
        .into_response())
}

/// Lists all RAG documents in the admin's tenant via `GET /api/admin/rag/documents`.
pub(crate) async fn admin_rag_list_documents(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
    Query(params): Query<PaginationParams>,
) -> Result<axum::response::Response, AppError> {
    let limit = params.limit.unwrap_or(50).clamp(1, 200);
    let offset = params.offset.unwrap_or(0).max(0);

    let docs = state
        .rag_store
        .list_documents_by_tenant(&auth.tenant_id, limit, offset)
        .await
        .map_err(AppError::Database)?;

    Ok((StatusCode::OK, Json(docs)).into_response())
}

/// Deletes any RAG document inside the admin's tenant via `DELETE /api/admin/rag/documents/:id`.
pub(crate) async fn admin_rag_delete_document(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
    Path(id): Path<String>,
) -> Result<axum::response::Response, AppError> {
    let deleted = state
        .rag_store
        .admin_delete_document_scoped(&auth.tenant_id, &id)
        .await
        .map_err(AppError::Database)?;

    if !deleted {
        return Err(AppError::NotFound("Document not found".into()));
    }

    Ok((
        StatusCode::OK,
        Json(serde_json::json!({
            "status": "deleted",
            "document_id": id
        })),
    )
        .into_response())
}

// ── Collections & Bitemporal Document Metadata ──────────────────────────────

/// Request payload for `POST /api/rag/collections`.
#[derive(Debug, Deserialize)]
pub(crate) struct CreateCollectionRequest {
    name: String,
    #[serde(default)]
    default_domain: Option<String>,
}

/// Tri-state field representation for `PATCH` payloads distinguishing omitted, `null`, and value.
#[derive(Debug, Default)]
pub(crate) enum PatchField {
    #[default]
    Missing,
    Clear,
    Set(String),
}

impl<'de> Deserialize<'de> for PatchField {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        match Option::<String>::deserialize(deserializer)? {
            None => Ok(Self::Clear),
            Some(val) => Ok(Self::Set(val)),
        }
    }
}

/// Request payload for `PATCH /api/rag/documents/:id/metadata`.
#[derive(Debug, Deserialize)]
pub(crate) struct UpdateDocumentMetadataRequest {
    #[serde(default)]
    pub(crate) collection_id: PatchField,
    #[serde(default)]
    pub(crate) effective_date: PatchField,
    #[serde(default)]
    pub(crate) version_label: PatchField,
    #[serde(default)]
    pub(crate) supersedes_document_id: PatchField,
}

/// Validated metadata fields resolved from an [`UpdateDocumentMetadataRequest`].
struct ResolvedMetadataPatch {
    collection_id: Option<String>,
    effective_date: Option<String>,
    version_label: Option<String>,
    supersedes_document_id: Option<String>,
}

/// Validates a safe ASCII resource ID (`<= 128` chars, alphanumeric, `-`, `_`).
fn validate_resource_id(raw: &str, field_name: &str) -> Result<String, AppError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 128
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(AppError::Validation(format!(
            "Invalid {field_name}: must be non-empty, <= 128 chars, and contain only ASCII alphanumeric, '-', or '_'"
        )));
    }
    Ok(trimmed.to_string())
}

/// Validates `UpdateDocumentMetadataRequest` fields and merges omitted fields against `existing`.
fn resolve_metadata_patch(
    doc_id: &str,
    existing: &crate::rag::types::RagDocument,
    req: UpdateDocumentMetadataRequest,
) -> Result<ResolvedMetadataPatch, AppError> {
    let collection_id = match req.collection_id {
        PatchField::Missing => existing.collection_id.clone(),
        PatchField::Clear => None,
        PatchField::Set(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(validate_resource_id(trimmed, "collection_id")?)
            }
        }
    };

    let effective_date = match req.effective_date {
        PatchField::Missing => existing.effective_date.clone(),
        PatchField::Clear => None,
        PatchField::Set(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else if trimmed.len() > 32
                || trimmed.len() != 10
                || chrono::NaiveDate::parse_from_str(trimmed, "%Y-%m-%d").is_err()
            {
                return Err(AppError::Validation(
                    "Invalid effective_date: expected YYYY-MM-DD format (max 32 chars)".into(),
                ));
            } else {
                Some(trimmed.to_string())
            }
        }
    };

    let version_label = match req.version_label {
        PatchField::Missing => existing.version_label.clone(),
        PatchField::Clear => None,
        PatchField::Set(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else if trimmed.chars().count() > 64 || trimmed.chars().any(char::is_control) {
                return Err(AppError::Validation(
                    "Invalid version_label: must be <= 64 characters without control characters"
                        .into(),
                ));
            } else {
                Some(trimmed.to_string())
            }
        }
    };

    let supersedes_document_id = match req.supersedes_document_id {
        PatchField::Missing => existing.supersedes_document_id.clone(),
        PatchField::Clear => None,
        PatchField::Set(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                let sid = validate_resource_id(trimmed, "supersedes_document_id")?;
                if sid == doc_id {
                    return Err(AppError::Validation(
                        "supersedes_document_id cannot reference the document itself".into(),
                    ));
                }
                Some(sid)
            }
        }
    };

    Ok(ResolvedMetadataPatch {
        collection_id,
        effective_date,
        version_label,
        supersedes_document_id,
    })
}

/// Lists all RAG collections owned by the authenticated user within their tenant via `GET /api/rag/collections`.
pub(crate) async fn rag_list_collections(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
) -> Result<axum::response::Response, AppError> {
    let collections = state
        .rag_store
        .list_collections_scoped(&auth.tenant_id, &auth.user_id)
        .await
        .map_err(AppError::Internal)?;

    Ok((StatusCode::OK, Json(collections)).into_response())
}

/// Creates a new RAG collection scoped to `(tenant_id, user_id)` via `POST /api/rag/collections`.
pub(crate) async fn rag_create_collection(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
    Json(req): Json<CreateCollectionRequest>,
) -> Result<axum::response::Response, AppError> {
    let name_trimmed = req.name.trim();
    if name_trimmed.is_empty()
        || name_trimmed.chars().count() > 128
        || name_trimmed.chars().any(char::is_control)
    {
        return Err(AppError::Validation(
            "Collection name must be 1..=128 characters without control characters".into(),
        ));
    }

    let clean_domain = match req.default_domain.as_deref().map(str::trim) {
        Some(d) if !d.is_empty() => {
            if d.len() > 64
                || !d
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                return Err(AppError::Validation(
                    "Invalid default_domain: must be <= 64 chars and contain only ASCII alphanumeric, '_', or '-'".into(),
                ));
            }
            Some(d.to_string())
        }
        _ => None,
    };

    let collection = state
        .rag_store
        .create_collection_scoped(
            &auth.tenant_id,
            &auth.user_id,
            name_trimmed,
            clean_domain.as_deref(),
        )
        .await
        .map_err(|err| {
            if let Some(msg) = err.strip_prefix("Validation:") {
                AppError::Validation(msg.trim().to_string())
            } else {
                AppError::Internal(err)
            }
        })?;

    Ok((StatusCode::CREATED, Json(collection)).into_response())
}

/// Deletes a user's RAG collection (unassigning member documents) via `DELETE /api/rag/collections/:id`.
pub(crate) async fn rag_delete_collection(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
    Path(id): Path<String>,
) -> Result<axum::response::Response, AppError> {
    let clean_id = validate_resource_id(&id, "collection id")?;
    let deleted = state
        .rag_store
        .delete_collection_scoped(&auth.tenant_id, &auth.user_id, &clean_id)
        .await
        .map_err(AppError::Internal)?;

    if !deleted {
        return Err(AppError::NotFound(
            "Collection not found or access denied".into(),
        ));
    }

    Ok((
        StatusCode::OK,
        Json(serde_json::json!({
            "status": "success",
            "message": "Collection deleted"
        })),
    )
        .into_response())
}

/// Updates collection assignment and bitemporal metadata on a document via `PATCH /api/rag/documents/:id/metadata`.
pub(crate) async fn rag_update_document_metadata(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
    Path(id): Path<String>,
    Json(req): Json<UpdateDocumentMetadataRequest>,
) -> Result<axum::response::Response, AppError> {
    let doc_id = validate_resource_id(&id, "document id")?;
    let existing = state
        .rag_store
        .get_document_scoped(&auth.tenant_id, &auth.user_id, &doc_id)
        .await
        .map_err(AppError::Database)?
        .ok_or_else(|| AppError::NotFound("Document not found".into()))?;

    let patch = resolve_metadata_patch(&doc_id, &existing, req)?;

    if let Some(ref cid) = patch.collection_id {
        let owned = state
            .rag_store
            .list_collections_scoped(&auth.tenant_id, &auth.user_id)
            .await
            .map_err(AppError::Internal)?
            .into_iter()
            .any(|c| c.id == *cid);
        if !owned {
            return Err(AppError::NotFound("Collection not found".into()));
        }
    }

    if let Some(ref sid) = patch.supersedes_document_id {
        let superseded_owned = state
            .rag_store
            .get_document_scoped(&auth.tenant_id, &auth.user_id, sid)
            .await
            .map_err(AppError::Database)?
            .is_some();
        if !superseded_owned {
            return Err(AppError::NotFound("Superseded document not found".into()));
        }
    }

    let updated = state
        .rag_store
        .update_document_metadata_scoped(
            &auth.tenant_id,
            &auth.user_id,
            &doc_id,
            patch.collection_id.as_deref(),
            patch.effective_date.as_deref(),
            patch.version_label.as_deref(),
            patch.supersedes_document_id.as_deref(),
        )
        .await
        .map_err(AppError::Internal)?;

    if !updated {
        return Err(AppError::NotFound("Document not found".into()));
    }

    let refreshed = state
        .rag_store
        .get_document_scoped(&auth.tenant_id, &auth.user_id, &doc_id)
        .await
        .map_err(AppError::Database)?
        .ok_or_else(|| AppError::NotFound("Document not found".into()))?;

    Ok((
        StatusCode::OK,
        Json(serde_json::json!({
            "status": "success",
            "document": refreshed
        })),
    )
        .into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::types::{DocumentStatus, RagDocument};

    fn sample_doc() -> RagDocument {
        let now = chrono::Utc::now();
        RagDocument {
            id: "doc_1".to_string(),
            user_id: "u1".to_string(),
            filename: "test.pdf".to_string(),
            domain: Some("legal".to_string()),
            content_hash: "h1".to_string(),
            page_count: Some(1),
            chunk_count: Some(1),
            status: DocumentStatus::Ready,
            created_at: now,
            updated_at: now,
            collection_id: Some("col_existing".to_string()),
            effective_date: Some("2025-01-01".to_string()),
            version_label: Some("v1".to_string()),
            supersedes_document_id: None,
        }
    }

    #[test]
    fn test_resolve_metadata_patch_validation_and_partial_merge() {
        let doc = sample_doc();

        // Valid partial patch preserves omitted fields
        let ok_req: UpdateDocumentMetadataRequest = serde_json::from_value(serde_json::json!({
            "effective_date": "2026-07-01",
            "version_label": "v2.1"
        }))
        .expect("json");
        let patch = resolve_metadata_patch("doc_1", &doc, ok_req).expect("valid patch");
        assert_eq!(patch.collection_id.as_deref(), Some("col_existing"));
        assert_eq!(patch.effective_date.as_deref(), Some("2026-07-01"));
        assert_eq!(patch.version_label.as_deref(), Some("v2.1"));
        assert_eq!(patch.supersedes_document_id, None);

        // Explicit null clears collection_id
        let clear_req: UpdateDocumentMetadataRequest =
            serde_json::from_value(serde_json::json!({ "collection_id": null })).expect("json");
        let cleared = resolve_metadata_patch("doc_1", &doc, clear_req).expect("clear");
        assert_eq!(cleared.collection_id, None);

        // Invalid effective_date format rejected
        let bad_date: UpdateDocumentMetadataRequest = serde_json::from_value(serde_json::json!({
            "effective_date": "2026-02-30"
        }))
        .expect("json");
        assert!(resolve_metadata_patch("doc_1", &doc, bad_date).is_err());

        // Oversized version_label rejected (> 64 chars)
        let bad_ver: UpdateDocumentMetadataRequest = serde_json::from_value(serde_json::json!({
            "version_label": "v".repeat(65)
        }))
        .expect("json");
        assert!(resolve_metadata_patch("doc_1", &doc, bad_ver).is_err());

        // Self-supersession rejected
        let self_sup: UpdateDocumentMetadataRequest = serde_json::from_value(serde_json::json!({
            "supersedes_document_id": "doc_1"
        }))
        .expect("json");
        assert!(resolve_metadata_patch("doc_1", &doc, self_sup).is_err());
    }
}
