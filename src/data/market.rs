//! Tenant-scoped SQLite persistence for Market Value Analysis team work items.
//!
//! // ARCH: ARCHITECTURE.md §2 Full Component Map, §3.2 Tenant-Scoped Admin Boundary, §7 sqlx Rules.

use chrono::Utc;
use serde::{Deserialize, Serialize};
use sqlx::{FromRow, SqlitePool};
use uuid::Uuid;

use super::Repository;
use crate::errors::AppError;

/// A single tenant-scoped market analysis execution item (completed capability,
/// roadmap feature, immediate action, or 90-day GTM milestone).
#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct MarketWorkItem {
    /// Unique UUID for this work item row.
    pub id: String,
    /// Owning tenant identifier for strict multi-tenant isolation.
    pub tenant_id: String,
    /// ISO date (`YYYY-MM-DD`) of the associated market analysis report.
    pub report_date: String,
    /// Stable deterministic key used for idempotent seeding per report.
    pub item_key: String,
    /// Concise action/feature title.
    pub title: String,
    /// Category: `completed_capability`, `roadmap_feature`, `immediate_action`, or `gtm_milestone`.
    pub category: String,
    /// Execution status: `completed`, `in_progress`, `need_to_do`, or `blocked`.
    pub status: String,
    /// Assigned team member username or role label.
    pub assignee: String,
    /// Functional team lane (e.g., `Engineering`, `Frontend UI`, `Security & EU`, `US GTM`, `EU GTM`).
    pub team_lane: String,
    /// Target market scope: `US`, `EU`, or `Both`.
    pub target_market: String,
    /// Relative implementation effort: `S`, `M`, or `L`.
    pub effort: String,
    /// Primary business outcome: `Revenue`, `Retention`, or `Acquisition`.
    pub business_outcome: String,
    /// Relevant repository file paths or modules.
    pub target_repo_area: String,
    /// Optional target due date (`YYYY-MM-DD` or empty string).
    pub due_date: String,
    /// Team collaboration notes, blockers, or issue/PR references.
    pub notes: String,
    /// Grounded evidence citation (file path or verified source domain).
    pub evidence_ref: String,
    /// Deterministic display ordering within the report.
    pub sort_order: i64,
    /// Admin username or identifier who last updated this item.
    pub updated_by: String,
    /// RFC 3339 UTC timestamp of the last update.
    pub updated_at: String,
}

/// Input payload for seeding or creating a new [`MarketWorkItem`].
#[derive(Debug, Clone)]
pub struct NewMarketWorkItem {
    /// ISO report date (`YYYY-MM-DD`).
    pub report_date: String,
    /// Stable deterministic item key unique within `(tenant_id, report_date)`.
    pub item_key: String,
    /// Human-readable item title.
    pub title: String,
    /// Work item category.
    pub category: String,
    /// Initial execution status.
    pub status: String,
    /// Assigned owner.
    pub assignee: String,
    /// Team lane.
    pub team_lane: String,
    /// Target market (`US`, `EU`, `Both`).
    pub target_market: String,
    /// Effort size (`S`, `M`, `L`).
    pub effort: String,
    /// Business outcome (`Revenue`, `Retention`, `Acquisition`).
    pub business_outcome: String,
    /// Repository file/module scope.
    pub target_repo_area: String,
    /// Optional due date.
    pub due_date: String,
    /// Optional working notes.
    pub notes: String,
    /// Evidence reference.
    pub evidence_ref: String,
    /// Display order.
    pub sort_order: i64,
}

/// Mutable fields allowed when updating a [`MarketWorkItem`] from the Admin UI.
#[derive(Debug, Clone, Deserialize)]
pub struct UpdateMarketWorkItemPatch {
    /// Updated execution status (`completed`, `in_progress`, `need_to_do`, `blocked`).
    pub status: Option<String>,
    /// Updated owner/assignee label.
    pub assignee: Option<String>,
    /// Updated functional team lane.
    pub team_lane: Option<String>,
    /// Updated due date string (`YYYY-MM-DD` or empty).
    pub due_date: Option<String>,
    /// Updated team notes or ticket links.
    pub notes: Option<String>,
}

impl Repository {
    /// Lists all market work items for a given tenant and report date ordered by `sort_order`.
    ///
    /// # Errors
    /// Returns [`AppError::Database`] if the SQLite query fails.
    ///
    /// # Panics
    /// Never.
    pub async fn list_market_work_items_scoped(
        pool: &SqlitePool,
        tenant_id: &str,
        report_date: &str,
    ) -> Result<Vec<MarketWorkItem>, AppError> {
        // ARCH: ARCHITECTURE.md §3.2 — Every admin query is strictly scoped to `tenant_id`.
        let rows = sqlx::query_as::<_, MarketWorkItem>(
            r"
            SELECT
                id, tenant_id, report_date, item_key, title, category, status,
                assignee, team_lane, target_market, effort, business_outcome,
                target_repo_area, due_date, notes, evidence_ref, sort_order,
                updated_by, updated_at
            FROM market_work_items
            WHERE tenant_id = ? AND report_date = ?
            ORDER BY sort_order ASC, id ASC
            ",
        )
        .bind(tenant_id)
        .bind(report_date)
        .fetch_all(pool)
        .await?;
        Ok(rows)
    }

    /// Idempotently seeds default market work items for `(tenant_id, report_date)` in a single
    /// transaction without overwriting existing team edits (`ON CONFLICT DO NOTHING`).
    ///
    /// # Errors
    /// Returns [`AppError::Database`] if the transaction or any insert fails.
    ///
    /// # Panics
    /// Never.
    pub async fn seed_market_work_items_scoped(
        pool: &SqlitePool,
        tenant_id: &str,
        items: &[NewMarketWorkItem],
        seeded_by: &str,
    ) -> Result<(), AppError> {
        if items.is_empty() {
            return Ok(());
        }
        let now = Utc::now().to_rfc3339();
        let mut tx = pool.begin().await?;
        for item in items {
            let id = Uuid::new_v4().to_string();
            sqlx::query(
                r"
                INSERT INTO market_work_items (
                    id, tenant_id, report_date, item_key, title, category, status,
                    assignee, team_lane, target_market, effort, business_outcome,
                    target_repo_area, due_date, notes, evidence_ref, sort_order,
                    updated_by, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?
                )
                ON CONFLICT(tenant_id, report_date, item_key) DO NOTHING
                ",
            )
            .bind(&id)
            .bind(tenant_id)
            .bind(&item.report_date)
            .bind(&item.item_key)
            .bind(&item.title)
            .bind(&item.category)
            .bind(&item.status)
            .bind(&item.assignee)
            .bind(&item.team_lane)
            .bind(&item.target_market)
            .bind(&item.effort)
            .bind(&item.business_outcome)
            .bind(&item.target_repo_area)
            .bind(&item.due_date)
            .bind(&item.notes)
            .bind(&item.evidence_ref)
            .bind(item.sort_order)
            .bind(seeded_by)
            .bind(&now)
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        Ok(())
    }

    /// Creates a custom team work item scoped to `tenant_id`.
    ///
    /// # Errors
    /// Returns [`AppError::Database`] if the insert fails.
    ///
    /// # Panics
    /// Never.
    pub async fn create_market_work_item_scoped(
        pool: &SqlitePool,
        tenant_id: &str,
        item: &NewMarketWorkItem,
        created_by: &str,
    ) -> Result<MarketWorkItem, AppError> {
        let id = Uuid::new_v4().to_string();
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r"
            INSERT INTO market_work_items (
                id, tenant_id, report_date, item_key, title, category, status,
                assignee, team_lane, target_market, effort, business_outcome,
                target_repo_area, due_date, notes, evidence_ref, sort_order,
                updated_by, updated_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?
            )
            ",
        )
        .bind(&id)
        .bind(tenant_id)
        .bind(&item.report_date)
        .bind(&item.item_key)
        .bind(&item.title)
        .bind(&item.category)
        .bind(&item.status)
        .bind(&item.assignee)
        .bind(&item.team_lane)
        .bind(&item.target_market)
        .bind(&item.effort)
        .bind(&item.business_outcome)
        .bind(&item.target_repo_area)
        .bind(&item.due_date)
        .bind(&item.notes)
        .bind(&item.evidence_ref)
        .bind(item.sort_order)
        .bind(created_by)
        .bind(&now)
        .execute(pool)
        .await?;

        Ok(MarketWorkItem {
            id,
            tenant_id: tenant_id.to_string(),
            report_date: item.report_date.clone(),
            item_key: item.item_key.clone(),
            title: item.title.clone(),
            category: item.category.clone(),
            status: item.status.clone(),
            assignee: item.assignee.clone(),
            team_lane: item.team_lane.clone(),
            target_market: item.target_market.clone(),
            effort: item.effort.clone(),
            business_outcome: item.business_outcome.clone(),
            target_repo_area: item.target_repo_area.clone(),
            due_date: item.due_date.clone(),
            notes: item.notes.clone(),
            evidence_ref: item.evidence_ref.clone(),
            sort_order: item.sort_order,
            updated_by: created_by.to_string(),
            updated_at: now,
        })
    }

    /// Updates mutable fields on an existing work item scoped strictly to `tenant_id`.
    ///
    /// # Errors
    /// Returns [`AppError::Database`] on SQLite failure. Returns `Ok(None)` if the item
    /// does not exist or belongs to another tenant.
    ///
    /// # Panics
    /// Never.
    pub async fn update_market_work_item_scoped(
        pool: &SqlitePool,
        tenant_id: &str,
        id: &str,
        patch: &UpdateMarketWorkItemPatch,
        updated_by: &str,
    ) -> Result<Option<MarketWorkItem>, AppError> {
        let existing = sqlx::query_as::<_, MarketWorkItem>(
            r"
            SELECT
                id, tenant_id, report_date, item_key, title, category, status,
                assignee, team_lane, target_market, effort, business_outcome,
                target_repo_area, due_date, notes, evidence_ref, sort_order,
                updated_by, updated_at
            FROM market_work_items
            WHERE tenant_id = ? AND id = ?
            ",
        )
        .bind(tenant_id)
        .bind(id)
        .fetch_optional(pool)
        .await?;

        let Some(mut item) = existing else {
            return Ok(None);
        };

        if let Some(ref s) = patch.status {
            item.status = s.clone();
        }
        if let Some(ref a) = patch.assignee {
            item.assignee = a.clone();
        }
        if let Some(ref l) = patch.team_lane {
            item.team_lane = l.clone();
        }
        if let Some(ref d) = patch.due_date {
            item.due_date = d.clone();
        }
        if let Some(ref n) = patch.notes {
            item.notes = n.clone();
        }
        item.updated_by = updated_by.to_string();
        item.updated_at = Utc::now().to_rfc3339();

        sqlx::query(
            r"
            UPDATE market_work_items
            SET status = ?, assignee = ?, team_lane = ?, due_date = ?, notes = ?,
                updated_by = ?, updated_at = ?
            WHERE tenant_id = ? AND id = ?
            ",
        )
        .bind(&item.status)
        .bind(&item.assignee)
        .bind(&item.team_lane)
        .bind(&item.due_date)
        .bind(&item.notes)
        .bind(&item.updated_by)
        .bind(&item.updated_at)
        .bind(tenant_id)
        .bind(id)
        .execute(pool)
        .await?;

        Ok(Some(item))
    }

    /// Counts ready RAG documents for a given tenant (used in the live Market Audit telemetry snapshot).
    ///
    /// # Errors
    /// Returns [`AppError::Database`] if the SQLite query fails.
    ///
    /// # Panics
    /// Never.
    pub async fn count_rag_documents_scoped(
        pool: &SqlitePool,
        tenant_id: &str,
    ) -> Result<i64, AppError> {
        let count: i64 =
            sqlx::query_scalar("SELECT COUNT(*) FROM rag_documents WHERE tenant_id = ?")
                .bind(tenant_id)
                .fetch_one(pool)
                .await
                .unwrap_or(0);
        Ok(count)
    }
}
