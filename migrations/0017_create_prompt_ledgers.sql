-- ARCH: ARCHITECTURE.md §6.7 — Tenant-and-user-scoped persistent PromptStateLedger storage with TTL.
-- Rollback / Risk notes: Forward-only new table creation; zero lock impact on existing tables.
CREATE TABLE IF NOT EXISTS prompt_ledgers (
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    ledger_id TEXT NOT NULL,
    ledger_json TEXT NOT NULL,
    parent_raw_prompt TEXT NOT NULL,
    turn_count INTEGER NOT NULL DEFAULT 1,
    domain TEXT NOT NULL DEFAULT 'general',
    objective TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    expires_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, user_id, ledger_id)
);

CREATE INDEX IF NOT EXISTS idx_prompt_ledgers_expires_at
    ON prompt_ledgers (expires_at);

CREATE INDEX IF NOT EXISTS idx_prompt_ledgers_tenant_user_updated
    ON prompt_ledgers (tenant_id, user_id, updated_at DESC);
