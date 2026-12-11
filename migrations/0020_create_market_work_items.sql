-- Forward-safe migration: tenant-scoped Market Value Analysis work items & team execution tracker.
-- Rollback note: DROP TABLE IF EXISTS market_work_items; (no foreign-key dependents).
CREATE TABLE IF NOT EXISTS market_work_items (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    report_date TEXT NOT NULL,
    item_key TEXT NOT NULL,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'need_to_do',
    assignee TEXT NOT NULL DEFAULT 'Unassigned',
    team_lane TEXT NOT NULL DEFAULT 'Engineering',
    target_market TEXT NOT NULL DEFAULT 'Both',
    effort TEXT NOT NULL DEFAULT 'M',
    business_outcome TEXT NOT NULL DEFAULT 'Revenue',
    target_repo_area TEXT NOT NULL DEFAULT '',
    due_date TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    evidence_ref TEXT NOT NULL DEFAULT '',
    sort_order INTEGER NOT NULL DEFAULT 0,
    updated_by TEXT NOT NULL DEFAULT 'system',
    updated_at TEXT NOT NULL,
    UNIQUE(tenant_id, report_date, item_key)
);

CREATE INDEX IF NOT EXISTS idx_market_work_items_tenant_report
    ON market_work_items (tenant_id, report_date, sort_order);
