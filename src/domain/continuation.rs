//! Multi-turn parent-to-continuation ledger management and Balanced/Gentle turn reconciliation.
//!
//! // ARCH: ARCHITECTURE.md §6.7 — Tenant-and-user-scoped `PromptStateLedger` storage,
//! // bounded eviction via `OryxSyncGuard`, and non-destructive legacy continuation reconciliation.

use uuid::Uuid;

use crate::{
    data::ledgers::{
        fetch_prompt_ledger_scoped, list_recent_prompt_ledgers_scoped, upsert_prompt_ledger_scoped,
        PromptLedgerSummary, DEFAULT_LEDGER_TTL_SECS,
    },
    errors::AppError,
    npae::aggressive::constraints::extract_constraints,
    npae::aggressive::structurer::{render_delta_prompt, scrub_superseded_terms},
    npae::continuation::ledger::strip_directive_or_exclusion_prefix,
    npae::continuation::router::extract_non_constraint_delta_instruction,
    npae::continuation::{
        ConstraintKind, ConstraintOp, ConstraintStatus, ContinuationKind, ContinuationPath,
        ContinuationRouter, LockedAxis, ParentMatcher, PhaseStatus, PromptStateLedger,
    },
    npae::schema::types::{ConstraintView, ContinuationMeta, PhaseView},
    utils::{security::OryxSecuritySanitizer, sync::OryxSyncGuard, text::OryxTextMatcher},
    AppState,
};

/// Maximum number of `(tenant_id, user_id, ledger_id)` entries retained in `state.prompt_ledgers`.
pub(crate) const MAX_PROMPT_LEDGERS: usize = 10_000;

/// Builds the `(tenant_id, user_id, ledger_id)` composite key for `state.prompt_ledgers`.
fn scoped_ledger_key(tenant_id: &str, user_id_str: &str, ledger_id: &str) -> String {
    format!("{tenant_id}:{user_id_str}:{ledger_id}")
}

/// Looks up a tenant-and-user-scoped [`PromptStateLedger`] and its raw parent prompt.
///
/// Checks the bounded in-memory `DashMap` hot cache first, then falls back to SQLite
/// read-through (`prompt_ledgers`), re-hydrating the hot cache on hit. SQLite errors or
/// deserialization mismatches are logged via `tracing::warn!` and treated gracefully as `None`.
///
/// # Panics
/// Never.
pub(crate) async fn lookup_scoped_continuation_ledger_async(
    state: &AppState,
    tenant_id: &str,
    user_id_str: &str,
    parent_id: Option<&str>,
) -> Option<(PromptStateLedger, String)> {
    let pid = parent_id.map(str::trim).filter(|s| !s.is_empty())?;
    let key = scoped_ledger_key(tenant_id, user_id_str, pid);
    let now_epoch = chrono::Utc::now().timestamp();
    if let Some(entry) = state.prompt_ledgers.get(&key) {
        let cached = entry.value().clone();
        drop(entry);
        // FIX: Medium #2 — evict expired hot-cache entries so TTL applies uniformly in memory & SQLite.
        if cached.0.is_expired_at(now_epoch) {
            state.prompt_ledgers.remove(&key);
        } else {
            return Some(cached);
        }
    }

    match fetch_prompt_ledger_scoped(&state.pool, tenant_id, user_id_str, pid).await {
        Ok(Some((ledger_json, parent_raw))) => {
            match serde_json::from_str::<PromptStateLedger>(&ledger_json) {
                Ok(ledger) => {
                    if ledger.is_expired_at(now_epoch) {
                        return None;
                    }
                    OryxSyncGuard::insert_into_bounded_dashmap(
                        &state.prompt_ledgers,
                        MAX_PROMPT_LEDGERS,
                        key,
                        (ledger.clone(), parent_raw.clone()),
                    );
                    Some((ledger, parent_raw))
                }
                Err(err) => {
                    tracing::warn!(
                        tenant_id = %tenant_id,
                        user_id = %user_id_str,
                        ledger_id = %pid,
                        error = %err,
                        "Failed to deserialize persisted PromptStateLedger"
                    );
                    None
                }
            }
        }
        Ok(None) => None,
        Err(err) => {
            tracing::warn!(
                tenant_id = %tenant_id,
                user_id = %user_id_str,
                ledger_id = %pid,
                error = %err,
                "Failed to read-through PromptStateLedger from SQLite"
            );
            None
        }
    }
}

/// Persists a tenant-and-user-scoped [`PromptStateLedger`] write-through to the bounded hot cache
/// and SQLite (`prompt_ledgers`) with [`DEFAULT_LEDGER_TTL_SECS`].
///
/// Serialization or SQLite write failures are logged via `tracing::warn!` so minimal test DBs
/// or transient persistence glitches never break compression responses.
///
/// # Panics
/// Never.
pub(crate) async fn store_scoped_continuation_ledger_async(
    state: &AppState,
    tenant_id: &str,
    user_id_str: &str,
    mut ledger: PromptStateLedger,
    parent_raw: String,
) {
    // FIX: Medium #2 — stamp explicit UTC epoch expiry before caching and persisting to SQLite.
    ledger.expires_at_epoch_secs = Some(chrono::Utc::now().timestamp() + DEFAULT_LEDGER_TTL_SECS);
    let key = scoped_ledger_key(tenant_id, user_id_str, &ledger.ledger_id);
    let ledger_id = ledger.ledger_id.clone();
    let turn_count = i64::from(ledger.turn_count.max(1));
    let domain = ledger
        .locked_axis
        .as_ref()
        .map_or_else(|| "general".to_string(), |axis| axis.domain.clone());
    let objective = ledger.objective.clone();
    let serialized = serde_json::to_string(&ledger);

    OryxSyncGuard::insert_into_bounded_dashmap(
        &state.prompt_ledgers,
        MAX_PROMPT_LEDGERS,
        key,
        (ledger, parent_raw.clone()),
    );

    match serialized {
        Ok(ledger_json) => {
            if let Err(err) = upsert_prompt_ledger_scoped(
                &state.pool,
                tenant_id,
                user_id_str,
                &ledger_id,
                &ledger_json,
                &parent_raw,
                turn_count,
                &domain,
                &objective,
                DEFAULT_LEDGER_TTL_SECS,
            )
            .await
            {
                tracing::warn!(
                    tenant_id = %tenant_id,
                    user_id = %user_id_str,
                    ledger_id = %ledger_id,
                    error = %err,
                    "Failed to write-through PromptStateLedger to SQLite"
                );
            }
        }
        Err(err) => {
            tracing::warn!(
                tenant_id = %tenant_id,
                user_id = %user_id_str,
                ledger_id = %ledger_id,
                error = %err,
                "Failed to serialize PromptStateLedger for SQLite persistence"
            );
        }
    }
}

/// Lists recent non-expired continuation ledgers scoped strictly to `(tenant_id, user_id_str)`.
///
/// # Errors
/// Returns [`AppError::Database`] if the SQLite query fails.
///
/// # Panics
/// Never.
pub async fn list_recent_ledgers_scoped(
    state: &AppState,
    tenant_id: &str,
    user_id_str: &str,
    limit: i64,
) -> Result<Vec<PromptLedgerSummary>, AppError> {
    list_recent_prompt_ledgers_scoped(&state.pool, tenant_id, user_id_str, limit).await
}

/// Appends preserved active constraints, sanitized resolved slots, non-markdown output format,
/// and active phase guidance onto `reconciled` when not already present.
fn append_preserved_ledger_directives(
    existing: &PromptStateLedger,
    target_phase: Option<u32>,
    reconciled: &mut String,
) {
    let base_low = reconciled.to_lowercase();
    let base_tokens = OryxTextMatcher::tokenize_alphanumeric_words(&base_low);
    let mut extra = Vec::new();

    for inc in existing.active_inclusions() {
        let inc_low = inc.text.to_lowercase();
        let inc_tokens = OryxTextMatcher::tokenize_alphanumeric_words(&inc_low);
        let core_tokens = OryxTextMatcher::tokenize_alphanumeric_words(
            strip_directive_or_exclusion_prefix(&inc_low),
        );
        if !OryxTextMatcher::contains_contiguous_token_span(&base_tokens, &inc_tokens)
            && (core_tokens.is_empty()
                || !OryxTextMatcher::contains_contiguous_token_span(&base_tokens, &core_tokens))
        {
            extra.push(inc.text.clone());
        }
    }

    for exc in existing.active_exclusions() {
        let exc_low = exc.text.to_lowercase();
        let exc_tokens = OryxTextMatcher::tokenize_alphanumeric_words(&exc_low);
        if !OryxTextMatcher::contains_contiguous_token_span(&base_tokens, &exc_tokens) {
            // FIX: Medium #3 — ensure exclusions without an explicit negation prefix are
            // prefixed with `"exclude "` before appending to `reconciled`.
            let starts_with_neg = ["no ", "without ", "never ", "avoid ", "exclude "]
                .iter()
                .any(|p| exc_low.starts_with(p));
            if starts_with_neg {
                extra.push(exc.text.clone());
            } else {
                extra.push(format!("exclude {}", exc.text));
            }
        }
    }

    if !existing.resolved_slots.is_empty() {
        for (k, v) in &existing.resolved_slots {
            if OryxSecuritySanitizer::has_prompt_injection_markers(k)
                || OryxSecuritySanitizer::has_prompt_injection_markers(v)
            {
                continue;
            }
            let clean_k =
                OryxSecuritySanitizer::escape_untrusted_xml_content(&k.replace(['[', ']'], ""));
            let clean_v =
                OryxSecuritySanitizer::escape_untrusted_xml_content(&v.replace(['[', ']'], ""));
            if !clean_k.is_empty()
                && !clean_v.is_empty()
                && !base_low.contains(&clean_v.to_lowercase())
            {
                extra.push(format!("{clean_k}: {clean_v}"));
            }
        }
    }

    // FIX: High #3 — preserve non-markdown output format & active phase guidance.
    if !existing.output_format.trim().is_empty()
        && !existing.output_format.eq_ignore_ascii_case("markdown")
        && !base_low.contains(&existing.output_format.to_lowercase())
    {
        extra.push(format!("Output format: {}", existing.output_format.trim()));
    }

    if let Some(p) = target_phase {
        if let Some(phase) = existing.phases.iter().find(|ph| ph.phase_number == p) {
            extra.push(format!(
                "Focus on Phase {} ({}): {}",
                phase.phase_number, phase.name, phase.description
            ));
        } else {
            extra.push(format!("Focus on Phase {p}"));
        }
    }

    if !extra.is_empty() {
        if !reconciled.is_empty() && !reconciled.ends_with(['.', '!', '?']) {
            reconciled.push('.');
        }
        reconciled.push(' ');
        reconciled.push_str(&extra.join("; "));
        reconciled.push('.');
    }
}

/// Builds a fresh legacy turn (`TopicReset` or `Initial`) with a newly seeded ledger.
fn build_fresh_legacy_ledger_turn(
    req: &crate::api::CompressRequest,
    scenario: Option<&crate::classifier::signal::ScenarioSignal>,
    path: ContinuationPath,
    kind: ContinuationKind,
) -> (String, PromptStateLedger, String, ContinuationMeta) {
    let mut fresh = PromptStateLedger::new(Uuid::new_v4().to_string());
    fresh.advance_turn();
    fresh.objective.clone_from(&req.raw_text);
    seed_legacy_ledger(&mut fresh, &req.raw_text, scenario);
    let meta = build_legacy_continuation_meta(
        &fresh,
        path,
        kind,
        vec![kind],
        req.raw_text.chars().take(160).collect(),
        None,
    );
    (req.raw_text.clone(), fresh, req.raw_text.clone(), meta)
}

/// Applies non-reset delta continuation state updates onto an existing parent ledger.
fn apply_delta_turn_to_ledger(
    mut existing: PromptStateLedger,
    parent_raw: String,
    delta: &crate::npae::continuation::diff::DeltaExtraction,
    req: &crate::api::CompressRequest,
) -> (String, PromptStateLedger, String, ContinuationMeta) {
    existing.advance_turn();

    let mut resolved_any = false;
    if let Some(ref slots) = req.resolved_slots {
        for (k, v) in slots {
            if existing.resolve_slot(k, v) {
                resolved_any = true;
            }
        }
    }
    if let Some(ref revoked) = req.revoked_constraints {
        if !revoked.is_empty() {
            let ops: Vec<ConstraintOp> = revoked
                .iter()
                .map(|t| ConstraintOp::Revoke { target: t.clone() })
                .collect();
            existing.apply_constraint_ops(&ops);
        }
    }

    let mut route = ContinuationRouter::classify(
        delta,
        &existing.open_slots,
        !existing.phases.is_empty(),
        req.repair_context.is_some(),
    );
    if resolved_any && !route.all_kinds.contains(&ContinuationKind::SlotFill) {
        route.all_kinds.push(ContinuationKind::SlotFill);
    }
    existing.apply_constraint_ops(&route.constraint_ops);
    if let Some(ref fmt) = route.output_format_override {
        existing.output_format.clone_from(fmt);
    }
    let target_phase = req.active_phase.or(route.target_phase);
    if let Some(p) = target_phase {
        if existing.set_active_phase(p) {
            for phase in &mut existing.phases {
                if phase.phase_number != p && phase.status == PhaseStatus::Pending {
                    phase.status = PhaseStatus::Deferred;
                }
            }
        }
    }

    let mut scrub_list: Vec<String> = existing
        .superseded_targets()
        .into_iter()
        .map(str::to_string)
        .collect();
    for entry in &existing.constraints {
        if entry.status == ConstraintStatus::Revoked
            && !scrub_list
                .iter()
                .any(|s| s.eq_ignore_ascii_case(&entry.text))
        {
            scrub_list.push(entry.text.clone());
        }
    }
    let scrub_refs: Vec<&str> = scrub_list.iter().map(String::as_str).collect();
    let raw_base = if delta.path == ContinuationPath::EditContinuation {
        req.raw_text.as_str()
    } else {
        existing.objective.as_str()
    };
    let mut reconciled = scrub_superseded_terms(raw_base, &scrub_refs);
    if delta.path == ContinuationPath::EditContinuation {
        existing.objective.clone_from(&reconciled);
    }

    append_preserved_ledger_directives(&existing, target_phase, &mut reconciled);

    if delta.path == ContinuationPath::DeltaFollowUp {
        if let Some(follow_up) =
            extract_non_constraint_delta_instruction(&delta.delta_text, &existing)
        {
            let scrubbed_follow_up = scrub_superseded_terms(&follow_up, &scrub_refs);
            let trimmed_follow_up = scrubbed_follow_up.trim();
            if !trimmed_follow_up.is_empty()
                && !reconciled
                    .to_lowercase()
                    .contains(&trimmed_follow_up.to_lowercase())
            {
                reconciled.push_str("\nFollow-up instruction: ");
                reconciled.push_str(trimmed_follow_up);
            }
        }
    }

    let delta_prompt = render_delta_prompt(&existing, &route, &[], &req.raw_text);
    let meta = build_legacy_continuation_meta(
        &existing,
        delta.path,
        route.primary_kind,
        route.all_kinds,
        route.delta_summary,
        Some(delta_prompt),
    );
    let parent_raw_to_store = if delta.path == ContinuationPath::EditContinuation {
        req.raw_text.clone()
    } else {
        parent_raw
    };
    (reconciled, existing, parent_raw_to_store, meta)
}

/// Reconciles parent-ledger state for Balanced/Gentle/Auto pipeline continuations.
///
/// // ARCH: ARCHITECTURE.md §6.7 — preserves active constraints, resolved slots, output format,
/// // active phase guidance, and non-constraint Path A follow-up instructions into `reconciled`.
pub(crate) async fn reconcile_legacy_continuation_turn(
    state: &AppState,
    user_id_str: &str,
    tenant_id: &str,
    req: &crate::api::CompressRequest,
    scenario: Option<&crate::classifier::signal::ScenarioSignal>,
) -> (String, PromptStateLedger, String, ContinuationMeta) {
    let found_parent = lookup_scoped_continuation_ledger_async(
        state,
        tenant_id,
        user_id_str,
        req.parent_id.as_deref(),
    )
    .await;

    if let Some((existing, parent_raw)) = found_parent {
        let delta = ParentMatcher::extract_delta(&parent_raw, &req.raw_text, true);
        if delta.path != ContinuationPath::TopicReset {
            return apply_delta_turn_to_ledger(existing, parent_raw, &delta, req);
        }

        return build_fresh_legacy_ledger_turn(
            req,
            scenario,
            ContinuationPath::TopicReset,
            ContinuationKind::TopicReset,
        );
    }

    build_fresh_legacy_ledger_turn(
        req,
        scenario,
        ContinuationPath::Initial,
        ContinuationKind::Initial,
    )
}

/// Seeds constraints and initial 3-axis classification into a freshly created legacy ledger.
fn seed_legacy_ledger(
    ledger: &mut PromptStateLedger,
    raw_text: &str,
    scenario: Option<&crate::classifier::signal::ScenarioSignal>,
) {
    let (inclusions, exclusions) = extract_constraints(raw_text, &[], &[]);
    let mut ops = Vec::new();
    for inc in inclusions {
        ops.push(ConstraintOp::AddInclusion { text: inc });
    }
    for exc in exclusions {
        ops.push(ConstraintOp::AddExclusion { text: exc });
    }
    ledger.apply_constraint_ops(&ops);
    if let Some(sig) = scenario {
        ledger.locked_axis = Some(LockedAxis {
            domain: sig.domain.clone(),
            perspective: "practitioner".to_string(),
            intent: sig.intent_class.clone(),
            confidence: sig.confidence.clamp(0.0, 1.0),
        });
    }
}

/// Builds [`ContinuationMeta`] from a [`PromptStateLedger`] and route metadata.
pub(crate) fn build_legacy_continuation_meta(
    ledger: &PromptStateLedger,
    path: ContinuationPath,
    primary_kind: ContinuationKind,
    all_kinds: Vec<ContinuationKind>,
    delta_summary: String,
    delta_prompt: Option<String>,
) -> ContinuationMeta {
    let active_constraints = ledger
        .constraints
        .iter()
        .filter(|c| c.status == ConstraintStatus::Active)
        .map(|c| ConstraintView {
            id: c.id.clone(),
            kind: match c.kind {
                ConstraintKind::Inclusion => "inclusion",
                ConstraintKind::Exclusion => "exclusion",
                ConstraintKind::Format => "format",
                ConstraintKind::LengthBound => "length_bound",
                ConstraintKind::Tone => "tone",
            }
            .to_string(),
            text: c.text.clone(),
            status: "active".to_string(),
        })
        .collect();
    let superseded_constraints = ledger
        .superseded_targets()
        .into_iter()
        .map(str::to_string)
        .collect();
    let phases = ledger
        .phases
        .iter()
        .map(|p| PhaseView {
            phase_number: p.phase_number,
            name: p.name.clone(),
            status: match p.status {
                PhaseStatus::Pending => "pending",
                PhaseStatus::Active => "active",
                PhaseStatus::Done => "done",
                PhaseStatus::Deferred => "deferred",
            }
            .to_string(),
        })
        .collect();
    let active_phase = ledger
        .phases
        .iter()
        .find(|p| p.status == PhaseStatus::Active)
        .map(|p| p.phase_number);

    ContinuationMeta {
        ledger_id: ledger.ledger_id.clone(),
        turn_number: ledger.turn_count.max(1),
        path,
        primary_kind,
        all_kinds,
        delta_summary,
        active_constraints,
        superseded_constraints,
        phases,
        active_phase,
        open_slots: ledger.open_slots.clone(),
        delta_prompt,
        resolved_slots: ledger.resolved_slots.clone(),
    }
}
