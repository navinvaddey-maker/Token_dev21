//! Scenario registry and Ask RAG (`Cloud` vs `Own Data`) HTTP handlers.
//!
//! // ARCH: ARCHITECTURE.md §2.1 Ask RAG Data Source Boundary — Validates `ScenarioAskRequest`
//! // and persists scenario runs via `Repository::insert_token_history_record_scoped`.

use axum::{extract::State, http::StatusCode, response::IntoResponse, Extension, Json};

use super::middleware::{
    validate_prompt_byte_and_word_bounds, MAX_LOCAL_CHUNKS, MAX_LOCAL_CHUNK_BYTES,
    REQUEST_TIMEOUT_SECS,
};
use crate::{data::Repository, domain::AuthContext, errors::AppError, AppState};

/// Maximum byte length for chunk metadata text fields (`source_file`, `section_title`).
const MAX_CHUNK_META_TEXT_BYTES: usize = 256;
/// Maximum byte length for `file_extension` metadata on retrieved/curated chunks.
const MAX_CHUNK_FILE_EXT_BYTES: usize = 32;

/// Request payload accepted by `POST /api/scenario/ask`.
#[derive(Debug, serde::Deserialize)]
pub struct ScenarioAskRequest {
    /// Execution mode (`"scenario"` or `"regular"`).
    pub app_mode: String,
    /// Optional domain identifier when `app_mode == "scenario"`.
    pub domain: Option<String>,
    /// Optional style identifier when `app_mode == "scenario"`.
    pub style: Option<String>,
    /// Optional geography identifier (alphanumeric, `_`, or `-`, <= 32 chars).
    pub geography: Option<String>,
    /// User question or prompt text.
    pub question: String,
    /// Optional compression mode (`gentle`, `balanced`, `aggressive`, `concise`, `detailed`).
    pub mode: Option<String>,
    /// Exclusive RAG data source (`"cloud"` or `"own"`).
    #[serde(default)]
    pub data_source: Option<String>,
    /// Local chunks supplied by the client companion when `data_source == "own"`.
    #[serde(default)]
    pub local_chunks: Option<Vec<crate::rag::local::LocalRetrievedChunk>>,
    /// Optional detail level hint (`"auto"`, `"concise"`, or `"structured"`).
    #[serde(default)]
    pub detail_level: Option<String>,
    /// Optional document ID allowlist scoping Cloud RAG retrieval (max 50 IDs).
    #[serde(default)]
    pub document_ids: Option<Vec<String>>,
    /// Optional RAG collection ID scoping Cloud RAG retrieval (mutually exclusive with `data_source == "own"`).
    #[serde(default)]
    pub collection_id: Option<String>,
    /// Optional parent `PromptStateLedger` ID linking this query to an earlier Scenario thread.
    #[serde(default)]
    pub parent_id: Option<String>,
    /// When `true`, strips `source`, `page`, `section`, `reliability`, and `verification` metadata from `<chunk>` tags.
    #[serde(default)]
    pub hide_sources: Option<bool>,
    /// When `true`, skips RAG retrieval/attachment and builds the prompt from question and rules only.
    #[serde(default)]
    pub exclude_evidence: Option<bool>,
    /// Optional pre-selected subset of chunks (max 10) bypassing retrieval for Deep Blueprint curation.
    #[serde(default)]
    pub curated_chunks: Option<Vec<crate::rag::local::LocalRetrievedChunk>>,
}

/// Returns the available scenario domains and styles via `GET /api/scenario/registry`.
pub(crate) async fn scenario_get_registry(
    State(state): State<AppState>,
) -> axum::response::Response {
    let domains = &state.scenario_router.domain_registry.domains;
    let styles = &state.scenario_router.style_registry.styles;
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "domains": domains,
            "styles": styles,
        })),
    )
        .into_response()
}

/// Enforces count, content byte length, and metadata field byte limits on retrieved/curated chunks.
///
/// # Errors
/// Returns [`AppError::Validation`] if chunk count exceeds `max_chunks`, content exceeds
/// `MAX_LOCAL_CHUNK_BYTES`, `source_file` or `section_title` exceeds 256 bytes, or `file_extension`
/// exceeds 32 bytes.
fn validate_retrieved_chunk_bounds(
    chunks: &[crate::rag::local::LocalRetrievedChunk],
    max_chunks: usize,
    field_name: &str,
) -> Result<(), AppError> {
    if chunks.len() > max_chunks {
        return Err(AppError::Validation(format!(
            "{field_name} exceeds maximum of {max_chunks} chunks"
        )));
    }
    for c in chunks {
        if c.content.len() > MAX_LOCAL_CHUNK_BYTES {
            return Err(AppError::Validation(format!(
                "{field_name} entry content exceeds maximum of {MAX_LOCAL_CHUNK_BYTES} bytes"
            )));
        }
        if c.source_file.len() > MAX_CHUNK_META_TEXT_BYTES {
            return Err(AppError::Validation(format!(
                "{field_name} entry source_file exceeds maximum of {MAX_CHUNK_META_TEXT_BYTES} bytes"
            )));
        }
        if c.section_title.as_deref().map_or(0, str::len) > MAX_CHUNK_META_TEXT_BYTES {
            return Err(AppError::Validation(format!(
                "{field_name} entry section_title exceeds maximum of {MAX_CHUNK_META_TEXT_BYTES} bytes"
            )));
        }
        if c.file_extension.len() > MAX_CHUNK_FILE_EXT_BYTES {
            return Err(AppError::Validation(format!(
                "{field_name} entry file_extension exceeds maximum of {MAX_CHUNK_FILE_EXT_BYTES} bytes"
            )));
        }
    }
    Ok(())
}

/// Validates chunk count and byte-length bounds and maps [`LocalRetrievedChunk`] entries into [`RagChunk`]s.
fn validate_and_map_retrieved_chunks(
    raw_chunks: Vec<crate::rag::local::LocalRetrievedChunk>,
    max_chunks: usize,
    field_name: &str,
    domain_tag: &str,
) -> Result<Vec<crate::types::RagChunk>, AppError> {
    validate_retrieved_chunk_bounds(&raw_chunks, max_chunks, field_name)?;
    let mut mapped = Vec::with_capacity(raw_chunks.len());
    for c in raw_chunks {
        let trimmed = c.content.trim();
        if trimmed.is_empty() {
            continue;
        }
        mapped.push(crate::types::RagChunk {
            domain_tag: domain_tag.to_string(),
            content: trimmed.to_string(),
            metadata: Some(crate::types::ChunkMetadata {
                page_number: Some(c.page_number),
                source_file: c.source_file.trim().to_string(),
                section_title: c.section_title,
                source_reliability: c.source_reliability,
                verification_status: c.verification_status,
                similarity_score: Some(c.score),
                chunk_index: i64::try_from(c.chunk_index).ok(),
                document_id: None,
            }),
        });
    }
    Ok(mapped)
}

/// Validates and maps `data_source` + `local_chunks` into an exclusive [`crate::scenario::ScenarioDataSource`].
fn resolve_scenario_data_source(
    data_source: Option<&str>,
    local_chunks: Option<Vec<crate::rag::local::LocalRetrievedChunk>>,
) -> Result<crate::scenario::ScenarioDataSource, AppError> {
    let source_mode = data_source.unwrap_or("cloud").trim().to_ascii_lowercase();

    match source_mode.as_str() {
        "cloud" => {
            if local_chunks.as_ref().is_some_and(|c| !c.is_empty()) {
                return Err(AppError::Validation(
                    "local_chunks cannot be provided when data_source is 'cloud'".to_string(),
                ));
            }
            Ok(crate::scenario::ScenarioDataSource::Cloud)
        }
        "own" => {
            let raw_chunks = local_chunks.unwrap_or_default();
            let mapped = validate_and_map_retrieved_chunks(
                raw_chunks,
                MAX_LOCAL_CHUNKS,
                "local_chunks",
                "local_own_data",
            )?;
            Ok(crate::scenario::ScenarioDataSource::Own {
                local_chunks: mapped,
            })
        }
        other => Err(AppError::Validation(format!(
            "invalid data_source '{other}'; expected 'cloud' or 'own'"
        ))),
    }
}

const ALLOWED_SCENARIO_MODES: &[&str] = &[
    "gentle",
    "balanced",
    "aggressive",
    "concise",
    "detailed",
    "deep_blueprint",
    "blueprint",
];

/// Validates that an identifier is non-empty, `<= 128` chars, and strictly ASCII alphanumeric/`-`/`_`.
fn validate_safe_id(raw: &str, field_name: &str) -> Result<(), AppError> {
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
    Ok(())
}

/// Validates question bounds, `app_mode`, `mode`, `geography`, `collection_id`, and `parent_id` for `POST /api/scenario/ask`.
fn validate_scenario_ask_request(req: &ScenarioAskRequest) -> Result<(), AppError> {
    validate_prompt_byte_and_word_bounds(&req.question)?;

    let app_mode_lower = req.app_mode.trim().to_ascii_lowercase();
    if app_mode_lower != "scenario" && app_mode_lower != "regular" {
        return Err(AppError::Validation(format!(
            "Invalid app_mode '{}'; expected 'scenario' or 'regular'",
            req.app_mode
        )));
    }

    if let Some(ref m) = req.mode {
        let m_lower = m.trim().to_ascii_lowercase();
        if !ALLOWED_SCENARIO_MODES.contains(&m_lower.as_str()) {
            return Err(AppError::Validation(format!(
                "Invalid mode '{m}'; expected one of: gentle, balanced, aggressive, concise, detailed, deep_blueprint, blueprint"
            )));
        }
    }

    if let Some(ref g) = req.geography {
        let g_trimmed = g.trim();
        if g_trimmed.is_empty()
            || g_trimmed.len() > 32
            || !g_trimmed
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(AppError::Validation(
                "Invalid geography identifier: must be non-empty, <= 32 chars, and contain only alphanumeric, '_', or '-'".into(),
            ));
        }
    }

    if let Some(ref dl) = req.detail_level {
        let dl_lower = dl.trim().to_ascii_lowercase();
        if !matches!(dl_lower.as_str(), "auto" | "concise" | "structured") {
            return Err(AppError::Validation(format!(
                "Invalid detail_level '{dl}'; expected one of: auto, concise, structured"
            )));
        }
    }

    let is_own = req
        .data_source
        .as_deref()
        .unwrap_or("cloud")
        .trim()
        .eq_ignore_ascii_case("own");

    if let Some(ref cid) = req.collection_id {
        if is_own {
            return Err(AppError::Validation(
                "collection_id cannot be provided when data_source is 'own'".into(),
            ));
        }
        validate_safe_id(cid, "collection_id")?;
    }

    if let Some(ref pid) = req.parent_id {
        validate_safe_id(pid, "parent_id")?;
    }

    if let Some(ref doc_ids) = req.document_ids {
        if is_own && !doc_ids.is_empty() {
            return Err(AppError::Validation(
                "document_ids cannot be provided when data_source is 'own'".into(),
            ));
        }
        if doc_ids.len() > 50 {
            return Err(AppError::Validation(
                "document_ids exceeds maximum of 50 IDs".into(),
            ));
        }
        for raw_id in doc_ids {
            validate_safe_id(raw_id, "document_ids entry")?;
        }
    }

    if let Some(ref curated) = req.curated_chunks {
        validate_retrieved_chunk_bounds(curated, MAX_LOCAL_CHUNKS, "curated_chunks")?;
    }

    Ok(())
}

/// Executes a Cloud or Own Data scenario query and logs its token history via `POST /api/scenario/ask`.
pub(crate) async fn scenario_ask(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthContext>,
    Json(mut req): Json<ScenarioAskRequest>,
) -> Result<axum::response::Response, AppError> {
    validate_scenario_ask_request(&req)?;

    let local_chunks = req.local_chunks.take();
    let scenario_source = resolve_scenario_data_source(req.data_source.as_deref(), local_chunks)?;
    let hide_sources = req.hide_sources.unwrap_or(false);
    let exclude_evidence = req.exclude_evidence.unwrap_or(false);
    let curated_chunks = if exclude_evidence {
        req.curated_chunks = None;
        None
    } else if let Some(raw_curated) = req.curated_chunks.take() {
        let mapped = validate_and_map_retrieved_chunks(
            raw_curated,
            MAX_LOCAL_CHUNKS,
            "curated_chunks",
            "curated_evidence",
        )?;
        (!mapped.is_empty()).then_some(mapped)
    } else {
        None
    };

    let _permit = if req
        .mode
        .as_deref()
        .is_some_and(crate::domain::is_aggressive_mode_name)
    {
        Some(
            state
                .aggressive_sem
                .clone()
                .try_acquire_owned()
                .map_err(|_| {
                    AppError::TooManyRequests(
                        "Deep Blueprint capacity reached; please retry shortly".into(),
                    )
                })?,
        )
    } else {
        None
    };

    let user = Repository::find_user_by_id(&state.pool, &auth.user_id)
        .await
        .map_err(AppError::Database)?;
    let business_type = user.map_or_else(|| "general".to_string(), |u| u.business_type);

    let validated_doc_ids = normalize_document_ids(req.document_ids.as_deref());
    let effective_doc_ids = resolve_collection_document_ids(
        &state,
        &auth.tenant_id,
        &auth.user_id,
        req.collection_id.as_deref(),
        validated_doc_ids,
    )
    .await?;

    let prepared_ledger =
        prepare_scenario_ledger_turn(&state, &auth.tenant_id, &auth.user_id, &req).await;

    let retriever = crate::rag::retriever::DocumentRetriever::new((*state.rag_store).clone());

    let mut resp = tokio::time::timeout(
        std::time::Duration::from_secs(REQUEST_TIMEOUT_SECS),
        state.scenario_router.handle_ask_with_options(
            crate::scenario::ScenarioAskInput {
                tenant_id: &auth.tenant_id,
                app_mode: &req.app_mode,
                domain_key: req.domain.as_deref(),
                style_key: req.style.as_deref(),
                geography: req.geography.as_deref().map(str::trim),
                question: &req.question,
                user_id: &auth.user_id,
                user_business_type: &business_type,
                compression_mode: req.mode.as_deref(),
                retriever: &retriever,
                orchestrator: Some(&state.pipeline),
                data_source: scenario_source,
                detail_level: req.detail_level.as_deref(),
                document_ids: effective_doc_ids.as_deref(),
                continuation: prepared_ledger.continuation_ctx.as_ref(),
            },
            crate::scenario::ScenarioAskOptions {
                hide_sources,
                exclude_evidence,
                curated_chunks,
            },
        ),
    )
    .await
    .map_err(|_| AppError::Timeout("Scenario query timed out".into()))?
    .map_err(|err_msg| {
        if err_msg.starts_with("Validation Error:") {
            AppError::Validation(err_msg)
        } else {
            AppError::Engine(err_msg)
        }
    })?;

    persist_scenario_ledger_and_history(&state, &auth, &req, &mut resp, prepared_ledger).await?;

    Ok((StatusCode::OK, Json(resp)).into_response())
}

/// Registers grounded `[F#]` facts, persists the updated `PromptStateLedger`, and logs `token_history`.
///
/// On a Turn 2+ follow-up that yields `is_empty_knowledge == true`, the healthy prior ledger is
/// preserved untouched without incrementing `turn_count` or overwriting its objective.
async fn persist_scenario_ledger_and_history(
    state: &AppState,
    auth: &AuthContext,
    req: &ScenarioAskRequest,
    resp: &mut crate::scenario::ScenarioResponse,
    mut prepared: PreparedScenarioLedger,
) -> Result<(), AppError> {
    if resp.is_empty_knowledge {
        if let Some((existing_ledger, _)) = prepared.existing_before_turn {
            resp.ledger_id = Some(existing_ledger.ledger_id);
            resp.continuation_turn = Some(existing_ledger.turn_count.max(1));
        } else {
            let out_ledger_id = prepared.next_ledger.ledger_id.clone();
            let out_turn = prepared.next_ledger.turn_count.max(1);
            crate::domain::continuation::store_scoped_continuation_ledger_async(
                state,
                &auth.tenant_id,
                &auth.user_id,
                prepared.next_ledger,
                prepared.parent_raw_to_store,
            )
            .await;
            resp.ledger_id = Some(out_ledger_id);
            resp.continuation_turn = Some(out_turn);
        }
    } else {
        if !resp.grounding_facts.is_empty() {
            let incoming_facts: Vec<(&str, &str)> = resp
                .grounding_facts
                .iter()
                .map(|f| (f.text.as_str(), "rag"))
                .collect();
            prepared.next_ledger.register_facts(&incoming_facts);
        }
        let out_ledger_id = prepared.next_ledger.ledger_id.clone();
        let out_turn = prepared.next_ledger.turn_count.max(1);
        crate::domain::continuation::store_scoped_continuation_ledger_async(
            state,
            &auth.tenant_id,
            &auth.user_id,
            prepared.next_ledger,
            prepared.parent_raw_to_store,
        )
        .await;
        resp.ledger_id = Some(out_ledger_id);
        resp.continuation_turn = Some(out_turn);
    }

    let history_id = uuid::Uuid::new_v4().to_string();
    let original_tokens = i64::from(crate::utils::tokens::estimate_tokens(&req.question));
    let final_tokens = i64::from(crate::utils::tokens::estimate_tokens(&resp.output_text));
    let saved_tokens = (original_tokens - final_tokens).max(0);
    let use_case = req
        .domain
        .as_deref()
        .unwrap_or_else(|| req.style.as_deref().unwrap_or("scenario"));
    let mode_str = req.mode.as_deref().unwrap_or(&req.app_mode);
    let warnings_json =
        serde_json::to_value(&resp.warnings).unwrap_or_else(|_| serde_json::json!([]));

    Repository::insert_token_history_record_scoped(
        &state.pool,
        &history_id,
        &auth.user_id,
        &auth.tenant_id,
        &req.question,
        &resp.output_text,
        saved_tokens,
        original_tokens,
        final_tokens,
        use_case,
        mode_str,
        "3.1.0",
        serde_json::json!([]),
        warnings_json,
    )
    .await
    .map_err(|e| {
        tracing::error!("Failed to record scenario interaction in token_history: {e}");
        AppError::Database(e)
    })?;

    Ok(())
}

/// Normalizes optional `document_ids`, trimming entries and collapsing an empty list to `None`.
fn normalize_document_ids(raw: Option<&[String]>) -> Option<Vec<String>> {
    raw.map(|ids| {
        ids.iter()
            .map(|id| id.trim().to_string())
            .filter(|id| !id.is_empty())
            .collect::<Vec<_>>()
    })
    .filter(|ids| !ids.is_empty())
}

/// Resolves an optional `collection_id` into scoped document IDs and intersects with any explicit `document_ids`.
///
/// When `collection_id` is supplied and contains 0 documents (or has zero overlap with `explicit_doc_ids`),
/// returns `Some(vec![])` so retrieval cleanly yields empty knowledge instead of widening to all docs.
async fn resolve_collection_document_ids(
    state: &AppState,
    tenant_id: &str,
    user_id: &str,
    collection_id: Option<&str>,
    explicit_doc_ids: Option<Vec<String>>,
) -> Result<Option<Vec<String>>, AppError> {
    let Some(cid) = collection_id.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(explicit_doc_ids);
    };

    let collection_doc_ids = state
        .rag_store
        .list_document_ids_in_collection_scoped(tenant_id, user_id, cid)
        .await
        .map_err(AppError::Internal)?;

    match explicit_doc_ids {
        Some(explicit) => {
            let allow: std::collections::HashSet<&str> =
                explicit.iter().map(String::as_str).collect();
            let intersected: Vec<String> = collection_doc_ids
                .into_iter()
                .filter(|id| allow.contains(id.as_str()))
                .collect();
            Ok(Some(intersected))
        }
        None => Ok(Some(collection_doc_ids)),
    }
}

/// Extracts active inclusion/exclusion constraints from a `PromptStateLedger` in deterministic order.
fn collect_active_ledger_constraints(
    ledger: &crate::npae::continuation::PromptStateLedger,
) -> Vec<String> {
    let mut out: Vec<String> = ledger
        .active_inclusions()
        .into_iter()
        .map(|c| c.text.clone())
        .collect();
    for exc in ledger.active_exclusions() {
        let low = exc.text.to_ascii_lowercase();
        let has_neg = ["no ", "without ", "never ", "avoid ", "exclude "]
            .iter()
            .any(|p| low.starts_with(p));
        if has_neg {
            out.push(exc.text.clone());
        } else {
            out.push(format!("exclude {}", exc.text));
        }
    }
    out
}

/// Applies constraints extracted from `question` onto `ledger` without dropping prior constraints.
fn apply_question_constraints_to_ledger(
    ledger: &mut crate::npae::continuation::PromptStateLedger,
    question: &str,
) {
    let (inclusions, exclusions) =
        crate::npae::aggressive::constraints::extract_constraints(question, &[], &[]);
    if inclusions.is_empty() && exclusions.is_empty() {
        return;
    }
    let mut ops = Vec::with_capacity(inclusions.len() + exclusions.len());
    for inc in inclusions {
        ops.push(crate::npae::continuation::ConstraintOp::AddInclusion { text: inc });
    }
    for exc in exclusions {
        ops.push(crate::npae::continuation::ConstraintOp::AddExclusion { text: exc });
    }
    ledger.apply_constraint_ops(&ops);
}

struct PreparedScenarioLedger {
    existing_before_turn: Option<(crate::npae::continuation::PromptStateLedger, String)>,
    next_ledger: crate::npae::continuation::PromptStateLedger,
    parent_raw_to_store: String,
    continuation_ctx: Option<crate::scenario::ScenarioContinuationContext>,
}

/// Loads an existing tenant-and-user-scoped Scenario `PromptStateLedger` when `parent_id` matches
/// both ownership and scenario domain, or initializes a fresh ledger for Turn 1.
async fn prepare_scenario_ledger_turn(
    state: &AppState,
    tenant_id: &str,
    user_id: &str,
    req: &ScenarioAskRequest,
) -> PreparedScenarioLedger {
    let parent_id_trimmed = req
        .parent_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let current_domain_label = req
        .domain
        .as_deref()
        .or(req.style.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("general")
        .to_string();

    if let Some((existing_snapshot, prev_raw)) =
        crate::domain::continuation::lookup_scoped_continuation_ledger_async(
            state,
            tenant_id,
            user_id,
            parent_id_trimmed,
        )
        .await
    {
        let domain_matches = existing_snapshot
            .locked_axis
            .as_ref()
            .is_some_and(|axis| axis.domain.eq_ignore_ascii_case(&current_domain_label));

        if domain_matches {
            let mut next_ledger = existing_snapshot.clone();
            let raw_prior = if existing_snapshot.objective.trim().is_empty() {
                prev_raw.trim()
            } else {
                existing_snapshot.objective.trim()
            };
            // ARCH: Bound prior_objective on a word boundary (<= 240 chars) and store only the
            // clean latest turn objective to prevent Turn 1 | Turn 2 | Turn 3 snowballing.
            let prior_objective =
                crate::scenario::prompt_builder::truncate_word_boundary(raw_prior, 240);
            let prior_constraints = collect_active_ledger_constraints(&existing_snapshot);
            let next_turn = next_ledger.advance_turn();

            apply_question_constraints_to_ledger(&mut next_ledger, &req.question);

            let q_trimmed = req.question.trim();
            if !q_trimmed.is_empty() {
                next_ledger.objective =
                    crate::scenario::prompt_builder::truncate_word_boundary(q_trimmed, 240);
            }

            let cont = crate::scenario::ScenarioContinuationContext {
                turn_number: next_turn,
                prior_objective,
                active_constraints: prior_constraints,
            };
            return PreparedScenarioLedger {
                existing_before_turn: Some((existing_snapshot, prev_raw.clone())),
                next_ledger,
                parent_raw_to_store: prev_raw,
                continuation_ctx: Some(cont),
            };
        }
    }

    let mut fresh =
        crate::npae::continuation::PromptStateLedger::new(uuid::Uuid::new_v4().to_string());
    fresh.advance_turn();
    fresh.objective =
        crate::scenario::prompt_builder::truncate_word_boundary(req.question.trim(), 240);
    fresh.locked_axis = Some(crate::npae::continuation::LockedAxis {
        domain: current_domain_label,
        perspective: "practitioner".to_string(),
        intent: "analyze".to_string(),
        confidence: 1.0,
    });
    apply_question_constraints_to_ledger(&mut fresh, &req.question);
    PreparedScenarioLedger {
        existing_before_turn: None,
        next_ledger: fresh,
        parent_raw_to_store: req.question.clone(),
        continuation_ctx: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_req(document_ids: Option<Vec<String>>) -> ScenarioAskRequest {
        ScenarioAskRequest {
            app_mode: "scenario".to_string(),
            domain: Some("legal".to_string()),
            style: None,
            geography: None,
            question: "What is the termination notice period?".to_string(),
            mode: None,
            data_source: Some("cloud".to_string()),
            local_chunks: None,
            detail_level: None,
            document_ids,
            collection_id: None,
            parent_id: None,
            hide_sources: None,
            exclude_evidence: None,
            curated_chunks: None,
        }
    }

    #[test]
    fn test_validate_scenario_ask_document_ids() {
        assert!(validate_scenario_ask_request(&base_req(None)).is_ok());
        assert!(validate_scenario_ask_request(&base_req(Some(vec![
            " doc-123_abc ".to_string(),
            "doc_456".to_string(),
        ])))
        .is_ok());

        // Reject empty entry
        assert!(validate_scenario_ask_request(&base_req(Some(vec!["   ".to_string()]))).is_err());

        // Reject > 128 chars
        assert!(validate_scenario_ask_request(&base_req(Some(vec!["a".repeat(129)]))).is_err());

        // Reject unsafe characters
        assert!(
            validate_scenario_ask_request(&base_req(Some(vec!["../etc/passwd".to_string(),])))
                .is_err()
        );
        assert!(
            validate_scenario_ask_request(&base_req(Some(vec!["id;drop".to_string()]))).is_err()
        );

        // Reject > 50 IDs
        let too_many: Vec<String> = (0..51).map(|i| format!("doc_{i}")).collect();
        assert!(validate_scenario_ask_request(&base_req(Some(too_many))).is_err());

        // Reject non-empty document_ids when data_source is "own"
        let mut own_req = base_req(Some(vec!["doc_1".to_string()]));
        own_req.data_source = Some("own".to_string());
        assert!(validate_scenario_ask_request(&own_req).is_err());

        // Empty vec collapses to None
        assert_eq!(normalize_document_ids(Some(&[])), None);
        assert_eq!(
            normalize_document_ids(Some(&[" doc_1 ".to_string()])),
            Some(vec!["doc_1".to_string()])
        );
    }

    #[test]
    fn test_validate_scenario_ask_collection_and_parent_ids() {
        let mut req = base_req(None);
        req.collection_id = Some("550e8400-e29b-41d4-a716-446655440000".to_string());
        req.parent_id = Some("ledger_turn-1".to_string());
        assert!(validate_scenario_ask_request(&req).is_ok());

        // Reject collection_id when data_source is "own"
        let mut own_col = base_req(None);
        own_col.data_source = Some("own".to_string());
        own_col.collection_id = Some("col-1".to_string());
        assert!(validate_scenario_ask_request(&own_col).is_err());

        // Reject unsafe chars / empty / oversized collection_id
        for bad in ["", "   ", "../col", "col;drop", &"c".repeat(129)] {
            let mut bad_col = base_req(None);
            bad_col.collection_id = Some(bad.to_string());
            assert!(validate_scenario_ask_request(&bad_col).is_err());

            let mut bad_parent = base_req(None);
            bad_parent.parent_id = Some(bad.to_string());
            assert!(validate_scenario_ask_request(&bad_parent).is_err());
        }
    }

    #[test]
    fn test_validate_scenario_ask_curated_chunks_and_backward_compat_json() {
        let legacy_json = r#"{
            "app_mode": "scenario",
            "domain": "legal",
            "question": "What is the termination notice period?"
        }"#;
        let parsed: ScenarioAskRequest =
            serde_json::from_str(legacy_json).expect("legacy JSON must deserialize");
        assert_eq!(parsed.hide_sources, None);
        assert_eq!(parsed.exclude_evidence, None);
        assert!(parsed.curated_chunks.is_none());

        let sample_chunk = |content: String| crate::rag::local::LocalRetrievedChunk {
            source_file: "doc.pdf".to_string(),
            file_extension: ".pdf".to_string(),
            page_number: 1,
            chunk_index: 0,
            score: 0.85,
            content,
            section_title: None,
            source_reliability: None,
            verification_status: None,
        };

        let mut ok_req = base_req(None);
        ok_req.curated_chunks = Some(vec![
            sample_chunk("Valid chunk text.".to_string());
            MAX_LOCAL_CHUNKS
        ]);
        assert!(validate_scenario_ask_request(&ok_req).is_ok());

        let mut too_many = base_req(None);
        too_many.curated_chunks = Some(vec![
            sample_chunk("Valid chunk text.".to_string());
            MAX_LOCAL_CHUNKS + 1
        ]);
        assert!(validate_scenario_ask_request(&too_many).is_err());

        let mut too_big = base_req(None);
        too_big.curated_chunks = Some(vec![sample_chunk("x".repeat(MAX_LOCAL_CHUNK_BYTES + 1))]);
        assert!(validate_scenario_ask_request(&too_big).is_err());

        // Enforce per-field metadata byte caps in validate_and_map_retrieved_chunks
        let mut long_source = sample_chunk("Valid chunk.".to_string());
        long_source.source_file = "a".repeat(257);
        assert!(validate_and_map_retrieved_chunks(
            vec![long_source],
            MAX_LOCAL_CHUNKS,
            "curated_chunks",
            "curated_evidence"
        )
        .is_err());

        let mut long_section = sample_chunk("Valid chunk.".to_string());
        long_section.section_title = Some("s".repeat(257));
        assert!(validate_and_map_retrieved_chunks(
            vec![long_section],
            MAX_LOCAL_CHUNKS,
            "curated_chunks",
            "curated_evidence"
        )
        .is_err());

        let mut long_ext = sample_chunk("Valid chunk.".to_string());
        long_ext.file_extension = "e".repeat(33);
        assert!(validate_and_map_retrieved_chunks(
            vec![long_ext],
            MAX_LOCAL_CHUNKS,
            "curated_chunks",
            "curated_evidence"
        )
        .is_err());

        let valid_mapped = validate_and_map_retrieved_chunks(
            vec![sample_chunk("Valid chunk.".to_string())],
            MAX_LOCAL_CHUNKS,
            "curated_chunks",
            "curated_evidence",
        );
        assert!(valid_mapped.is_ok());
    }
}
