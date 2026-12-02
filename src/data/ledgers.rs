//! Tenant-and-user-scoped persistence and TTL pruning for multi-turn `PromptStateLedger` state.
//!
//! // ARCH: ARCHITECTURE.md §6.7, §7 sqlx Rules — write-through / read-through SQLite persistence
//! // for `PromptStateLedger` with strict `(tenant_id, user_id)` isolation and TTL expiration.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sqlx::SqlitePool;

use crate::{
    errors::AppError,
    npae::{
        continuation::ledger::{ConstraintEntry, ConstraintStatus, PhaseEntry, PhaseStatus},
        schema::types::{ConstraintView, PhaseView},
    },
};

/// Default time-to-live (7 days, in seconds) for persisted `PromptStateLedger` rows.
pub const DEFAULT_LEDGER_TTL_SECS: i64 = 7 * 24 * 60 * 60;

/// Summary projection of a persisted `PromptStateLedger` returned by `GET /api/ledgers/recent`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptLedgerSummary {
    /// Stable ledger session identifier (`PromptStateLedger::ledger_id`).
    pub ledger_id: String,
    /// Current 1-based turn counter (`>= 1`).
    pub turn_count: u32,
    /// Primary task objective captured on the ledger.
    pub objective: String,
    /// Locked or inferred domain identifier (for example `"software"` or `"general"`).
    pub domain: String,
    /// Raw parent prompt anchored for delta/edit continuation matching.
    pub parent_raw_prompt: String,
    /// UTC timestamp string of the most recent update.
    pub updated_at: String,
    /// Active constraints hydrated from `ledger_json` for UI chain resumption (`High #2`).
    #[serde(default)]
    pub active_constraints: Vec<ConstraintView>,
    /// Execution phases hydrated from `ledger_json` (`High #2`).
    #[serde(default)]
    pub phases: Vec<PhaseView>,
    /// Currently active 1-based phase number, if any (`High #2`).
    #[serde(default)]
    pub active_phase: Option<u32>,
    /// Resolved ambiguity slot values hydrated from `ledger_json` (`High #2`).
    #[serde(default)]
    pub resolved_slots: BTreeMap<String, String>,
}

/// Tolerant partial deserialization projection for hydrating UI resume fields from `ledger_json`.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct HydratedLedgerFields {
    constraints: Vec<ConstraintEntry>,
    phases: Vec<PhaseEntry>,
    resolved_slots: BTreeMap<String, String>,
}

/// Inserts or updates a `(tenant_id, user_id, ledger_id)` ledger row with a sliding TTL.
///
/// # Arguments
/// * `pool` - Shared SQLite connection pool.
/// * `tenant_id` - Authenticated tenant identifier.
/// * `user_id` - Authenticated user identifier.
/// * `ledger_id` - Unique continuation ledger identifier.
/// * `ledger_json` - Serialized JSON representation of `PromptStateLedger`.
/// * `parent_raw_prompt` - Anchored raw prompt used for `ParentMatcher` delta extraction.
/// * `turn_count` - Current 1-based turn counter.
/// * `domain` - Canonical domain label.
/// * `objective` - Anchored objective text.
/// * `ttl_secs` - Sliding TTL duration in seconds (clamped to `>= 1`).
///
/// # Errors
/// Returns [`AppError::Database`] if the SQLite upsert fails.
///
/// # Panics
/// Never.
///
/// # Invariants
/// All parameters are bound via positional placeholders and scoped to `(tenant_id, user_id, ledger_id)`.
#[allow(clippy::too_many_arguments)] // Maps 1:1 to the `prompt_ledgers` relational schema columns + TTL.
pub async fn upsert_prompt_ledger_scoped(
    pool: &SqlitePool,
    tenant_id: &str,
    user_id: &str,
    ledger_id: &str,
    ledger_json: &str,
    parent_raw_prompt: &str,
    turn_count: i64,
    domain: &str,
    objective: &str,
    ttl_secs: i64,
) -> Result<(), AppError> {
    // ARCH: §7 sqlx Rules — bind the relative offset string (`+<secs> seconds`) cleanly via parameter.
    let ttl_modifier = format!("+{} seconds", ttl_secs.max(1));
    let safe_turn_count = turn_count.max(1);

    sqlx::query(
        "INSERT INTO prompt_ledgers (
             tenant_id, user_id, ledger_id, ledger_json, parent_raw_prompt,
             turn_count, domain, objective, created_at, updated_at, expires_at
         )
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, datetime('now'), datetime('now'), datetime('now', $9))
         ON CONFLICT(tenant_id, user_id, ledger_id) DO UPDATE SET
             ledger_json = excluded.ledger_json,
             parent_raw_prompt = excluded.parent_raw_prompt,
             turn_count = excluded.turn_count,
             domain = excluded.domain,
             objective = excluded.objective,
             updated_at = datetime('now'),
             expires_at = excluded.expires_at",
    )
    .bind(tenant_id)
    .bind(user_id)
    .bind(ledger_id)
    .bind(ledger_json)
    .bind(parent_raw_prompt)
    .bind(safe_turn_count)
    .bind(domain)
    .bind(objective)
    .bind(ttl_modifier)
    .execute(pool)
    .await
    .map_err(AppError::Database)?;

    Ok(())
}

/// Fetches a non-expired `(ledger_json, parent_raw_prompt)` tuple scoped to `(tenant_id, user_id, ledger_id)`.
///
/// # Errors
/// Returns [`AppError::Database`] if the SQLite query fails.
///
/// # Panics
/// Never.
pub async fn fetch_prompt_ledger_scoped(
    pool: &SqlitePool,
    tenant_id: &str,
    user_id: &str,
    ledger_id: &str,
) -> Result<Option<(String, String)>, AppError> {
    sqlx::query_as::<_, (String, String)>(
        "SELECT ledger_json, parent_raw_prompt
         FROM prompt_ledgers
         WHERE tenant_id = $1
           AND user_id = $2
           AND ledger_id = $3
           AND expires_at > datetime('now')",
    )
    .bind(tenant_id)
    .bind(user_id)
    .bind(ledger_id)
    .fetch_optional(pool)
    .await
    .map_err(AppError::Database)
}

/// Lists the most recently updated non-expired ledgers for `(tenant_id, user_id)`.
///
/// `limit` is clamped to `1..=50`.
///
/// # Errors
/// Returns [`AppError::Database`] if the SQLite query fails.
///
/// # Panics
/// Never.
pub async fn list_recent_prompt_ledgers_scoped(
    pool: &SqlitePool,
    tenant_id: &str,
    user_id: &str,
    limit: i64,
) -> Result<Vec<PromptLedgerSummary>, AppError> {
    let clamped_limit = limit.clamp(1, 50);
    let rows = sqlx::query_as::<_, (String, i64, String, String, String, String, String)>(
        "SELECT ledger_id, turn_count, objective, domain, parent_raw_prompt, updated_at, ledger_json
         FROM prompt_ledgers
         WHERE tenant_id = $1
           AND user_id = $2
           AND expires_at > datetime('now')
         ORDER BY updated_at DESC, rowid DESC
         LIMIT $3",
    )
    .bind(tenant_id)
    .bind(user_id)
    .bind(clamped_limit)
    .fetch_all(pool)
    .await
    .map_err(AppError::Database)?;

    let summaries = rows
        .into_iter()
        .map(
            |(
                ledger_id,
                turn_count,
                objective,
                domain,
                parent_raw_prompt,
                updated_at,
                ledger_json,
            )| {
                let hydrated =
                    serde_json::from_str::<HydratedLedgerFields>(&ledger_json).unwrap_or_else(
                        |err| {
                            tracing::warn!(
                                tenant_id = %tenant_id,
                                user_id = %user_id,
                                ledger_id = %ledger_id,
                                error = %err,
                                "Failed to hydrate PromptLedgerSummary fields from ledger_json; using defaults"
                            );
                            HydratedLedgerFields::default()
                        },
                    );
                let active_constraints = hydrated
                    .constraints
                    .into_iter()
                    .filter(|c| c.status == ConstraintStatus::Active)
                    .map(|c| ConstraintView {
                        id: c.id,
                        kind: c.kind.as_str().to_string(),
                        text: c.text,
                        status: "active".to_string(),
                    })
                    .collect();
                let active_phase = hydrated
                    .phases
                    .iter()
                    .find(|p| p.status == PhaseStatus::Active)
                    .map(|p| p.phase_number);
                let phases = hydrated
                    .phases
                    .into_iter()
                    .map(|p| PhaseView {
                        phase_number: p.phase_number,
                        name: p.name,
                        status: p.status.as_str().to_string(),
                    })
                    .collect();

                PromptLedgerSummary {
                    ledger_id,
                    turn_count: u32::try_from(turn_count.max(1)).unwrap_or(u32::MAX),
                    objective,
                    domain,
                    parent_raw_prompt,
                    updated_at,
                    active_constraints,
                    phases,
                    active_phase,
                    resolved_slots: hydrated.resolved_slots,
                }
            },
        )
        .collect();

    Ok(summaries)
}

/// Deletes all expired `prompt_ledgers` rows (`expires_at <= datetime('now')`) and returns the deleted count.
///
/// # Errors
/// Returns [`AppError::Database`] if the SQLite delete fails.
///
/// # Panics
/// Never.
pub async fn prune_expired_prompt_ledgers(pool: &SqlitePool) -> Result<u64, AppError> {
    let result = sqlx::query(
        "DELETE FROM prompt_ledgers
         WHERE expires_at <= datetime('now')",
    )
    .execute(pool)
    .await
    .map_err(AppError::Database)?;

    Ok(result.rows_affected())
}
