//! Domain use cases for the Admin Market Value Intelligence & Team Execution Workspace.
//!
//! // ARCH: ARCHITECTURE.md §2 Full Component Map — Pure domain logic bridging `/api/admin/market/*`
//! // handlers, `reports/market-analysis-YYYY-MM-DD.md` artifacts, live codebase readiness checks,
//! // and tenant-scoped `market_work_items` persistence.

use std::path::{Path, PathBuf};

use chrono::{NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use sqlx::SqlitePool;
use uuid::Uuid;

use crate::data::market::{MarketWorkItem, NewMarketWorkItem, UpdateMarketWorkItemPatch};
use crate::data::Repository;
use crate::errors::AppError;

/// Relative directory containing dated `market-analysis-YYYY-MM-DD.md` reports.
const REPORTS_DIR: &str = "reports";
/// Maximum allowed report markdown size read into memory (1 MiB).
const MAX_REPORT_BYTES: u64 = 1024 * 1024;
/// EU AI Act Annex III Article 12 & Article 26(6) enforcement deadline (Regulation (EU) 2026/1744).
const EU_AI_ACT_DEADLINE: (i32, u32, u32) = (2027, 12, 2);

const ALLOWED_STATUSES: &[&str] = &["completed", "in_progress", "need_to_do", "blocked"];
const ALLOWED_CATEGORIES: &[&str] = &[
    "completed_capability",
    "roadmap_feature",
    "immediate_action",
    "gtm_milestone",
];
const ALLOWED_MARKETS: &[&str] = &["US", "EU", "Both"];
const ALLOWED_EFFORTS: &[&str] = &["S", "M", "L"];
const ALLOWED_OUTCOMES: &[&str] = &["Revenue", "Retention", "Acquisition"];

/// Metadata summary for a dated market analysis report file in `reports/`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketReportSummary {
    /// Safe validated filename (`market-analysis-YYYY-MM-DD.md`).
    pub filename: String,
    /// Extracted ISO date (`YYYY-MM-DD`).
    pub report_date: String,
    /// File size in bytes.
    pub size_bytes: u64,
    /// True for the newest dated report in `reports/`.
    pub is_latest: bool,
}

/// Deterministic codebase readiness check verified directly against local repository files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadinessCheck {
    /// Stable check identifier.
    pub key: String,
    /// Executive label.
    pub label: String,
    /// Domain category (`Core Engine`, `Compliance`, `GTM`, `Scale`).
    pub category: String,
    /// `"completed"` when verified present in the repo, `"need_to_do"` otherwise.
    pub status: String,
    /// Inspected file or directory path.
    pub repo_path: String,
    /// Concise verification detail.
    pub detail: String,
}

/// Live server-side telemetry and codebase readiness snapshot computed for the admin's tenant.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveAuditSnapshot {
    /// Total tenant users.
    pub total_users: i64,
    /// Total compression pipeline runs for this tenant.
    pub total_compressions: i64,
    /// Cumulative tokens saved across tenant runs.
    pub total_tokens_saved: i64,
    /// Conservative estimated API cost savings in USD (at \$3.00 / 1M input tokens blended).
    pub estimated_api_savings_usd: f64,
    /// Count of tenant RAG documents indexed in SQLite.
    pub rag_documents_count: i64,
    /// Days remaining until EU AI Act Annex III Art. 12 enforcement (Dec 2, 2027).
    pub eu_ai_act_days_remaining: i64,
    /// RFC 3339 UTC timestamp when this live audit ran.
    pub generated_at: String,
    /// Deterministic codebase readiness checks.
    pub readiness_checks: Vec<ReadinessCheck>,
}

/// Full payload returned by `GET /api/admin/market/report` and `POST /api/admin/market/run-audit`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketWorkspacePayload {
    /// All available dated reports sorted newest-first.
    pub reports: Vec<MarketReportSummary>,
    /// Currently selected report date (`YYYY-MM-DD`).
    pub active_report_date: String,
    /// Safe filename of the active report.
    pub active_filename: String,
    /// Raw Markdown contents of the active report.
    pub markdown: String,
    /// Live server telemetry and codebase readiness audit.
    pub live_audit: LiveAuditSnapshot,
    /// Tenant-scoped work items (completed capabilities, roadmap features, GTM milestones).
    pub tasks: Vec<MarketWorkItem>,
}

/// Input payload for creating a custom team work item via `POST /api/admin/market/tasks`.
#[derive(Debug, Clone, Deserialize)]
pub struct CreateMarketTaskRequest {
    /// Target report ISO date (`YYYY-MM-DD`).
    pub report_date: String,
    /// Concise item title (3–200 chars).
    pub title: String,
    /// Category (`roadmap_feature`, `immediate_action`, `gtm_milestone`, `completed_capability`).
    pub category: Option<String>,
    /// Initial status (`need_to_do`, `in_progress`, `completed`, `blocked`).
    pub status: Option<String>,
    /// Assigned owner.
    pub assignee: Option<String>,
    /// Functional team lane.
    pub team_lane: Option<String>,
    /// Target market (`US`, `EU`, `Both`).
    pub target_market: Option<String>,
    /// Effort (`S`, `M`, `L`).
    pub effort: Option<String>,
    /// Business outcome (`Revenue`, `Retention`, `Acquisition`).
    pub business_outcome: Option<String>,
    /// Target repository files or area.
    pub target_repo_area: Option<String>,
    /// Optional due date (`YYYY-MM-DD`).
    pub due_date: Option<String>,
    /// Optional notes.
    pub notes: Option<String>,
}

/// Validates that a filename strictly matches `market-analysis-YYYY-MM-DD.md` with no path separators.
///
/// # Panics
/// Never.
#[must_use]
pub fn extract_valid_report_date(filename: &str) -> Option<String> {
    if filename.contains('/') || filename.contains('\\') || filename.contains("..") {
        return None;
    }
    let rest = filename.strip_prefix("market-analysis-")?;
    let date_str = rest.strip_suffix(".md")?;
    if date_str.len() != 10 {
        return None;
    }
    NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
        .ok()
        .map(|_| date_str.to_string())
}

/// Validates an ISO date query parameter (`YYYY-MM-DD`).
///
/// # Panics
/// Never.
#[must_use]
pub fn is_valid_iso_date(date_str: &str) -> bool {
    date_str.len() == 10 && NaiveDate::parse_from_str(date_str, "%Y-%m-%d").is_ok()
}

/// Lists all valid `reports/market-analysis-YYYY-MM-DD.md` files sorted newest-first.
///
/// # Errors
/// Returns [`AppError::Internal`] if the blocking filesystem task fails.
///
/// # Panics
/// Never.
pub async fn admin_list_market_reports() -> Result<Vec<MarketReportSummary>, AppError> {
    tokio::task::spawn_blocking(list_reports_sync)
        .await
        .map_err(|e| AppError::Internal(format!("Report listing task failed: {e}")))?
}

fn list_reports_sync() -> Result<Vec<MarketReportSummary>, AppError> {
    let dir = Path::new(REPORTS_DIR);
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let entries = std::fs::read_dir(dir)
        .map_err(|e| AppError::Internal(format!("Failed to read reports directory: {e}")))?;

    let mut reports = Vec::new();
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        let Some(report_date) = extract_valid_report_date(name_str) else {
            continue;
        };
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() || meta.len() > MAX_REPORT_BYTES {
            continue;
        }
        reports.push(MarketReportSummary {
            filename: name_str.to_string(),
            report_date,
            size_bytes: meta.len(),
            is_latest: false,
        });
    }

    reports.sort_by(|a, b| b.report_date.cmp(&a.report_date));
    if let Some(first) = reports.first_mut() {
        first.is_latest = true;
    }
    Ok(reports)
}

fn read_report_file_sync(date_str: &str) -> Result<(String, String), AppError> {
    if !is_valid_iso_date(date_str) {
        return Err(AppError::Validation(
            "Invalid report date format; expected YYYY-MM-DD".to_string(),
        ));
    }
    let filename = format!("market-analysis-{date_str}.md");
    let path: PathBuf = Path::new(REPORTS_DIR).join(&filename);
    let meta = std::fs::metadata(&path)
        .map_err(|_| AppError::NotFound(format!("Market report {filename} not found")))?;
    if !meta.is_file() || meta.len() > MAX_REPORT_BYTES {
        return Err(AppError::Validation(
            "Report file exceeds size limit or is invalid".to_string(),
        ));
    }
    let content = std::fs::read_to_string(&path)
        .map_err(|e| AppError::Internal(format!("Failed to read report file: {e}")))?;
    Ok((filename, content))
}

fn run_codebase_readiness_checks_sync() -> Vec<ReadinessCheck> {
    let readme_exists = Path::new("README.md").is_file();
    let firewall_src = std::fs::read_to_string("src/rag/firewall.rs").unwrap_or_default();
    let has_eu_pii = firewall_src.contains("Iban") || firewall_src.contains("IBAN");
    let api_mod_src = std::fs::read_to_string("src/api/mod.rs").unwrap_or_default();
    let has_openai_proxy = api_mod_src.contains("/v1/chat/completions");
    let has_audit_export = api_mod_src.contains("/api/admin/audit/export");
    let mcp_src = std::fs::read_to_string("src/rag/mcp.rs").unwrap_or_default();
    let has_http_mcp = mcp_src.contains("Mcp-Method") || api_mod_src.contains("/mcp");
    let has_local_vault =
        Path::new("static/local_vault.js").is_file() && Path::new("src/bin/rag.rs").is_file();
    let has_verifier = Path::new("src/npae/grounding/verifier.rs").is_file();
    let has_balanced = Path::new("src/algorithms/sparse_coding.rs").is_file();

    vec![
        ReadinessCheck {
            key: "chk_balanced_compression".to_string(),
            label: "Deterministic Constraint-Locked Compression (30–55%)".to_string(),
            category: "Core Engine".to_string(),
            status: if has_balanced {
                "completed"
            } else {
                "need_to_do"
            }
            .to_string(),
            repo_path: "src/algorithms/sparse_coding.rs".to_string(),
            detail: "Negations, bounds, and multi-word constraint locks enforced in Balanced Mode."
                .to_string(),
        },
        ReadinessCheck {
            key: "chk_own_data_vault".to_string(),
            label: "3-Tier Zero-Upload Own Data Local Vault".to_string(),
            category: "Sovereignty".to_string(),
            status: if has_local_vault {
                "completed"
            } else {
                "need_to_do"
            }
            .to_string(),
            repo_path: "static/local_vault.js, src/bin/rag.rs".to_string(),
            detail: "Browser FSA/OPFS + Local Rust Companion keep raw documents off cloud storage."
                .to_string(),
        },
        ReadinessCheck {
            key: "chk_grounding_verifier".to_string(),
            label: "LLM-Free [F#] Grounding Verifier & SHA-256 Certificates".to_string(),
            category: "Compliance".to_string(),
            status: if has_verifier {
                "completed"
            } else {
                "need_to_do"
            }
            .to_string(),
            repo_path: "src/npae/grounding/verifier.rs, src/rag/mcp.rs".to_string(),
            detail: "Deterministic citation/numeric verification with tamper-evident Art. 12 hash."
                .to_string(),
        },
        ReadinessCheck {
            key: "chk_openai_proxy".to_string(),
            label: "Drop-In OpenAI/Anthropic Proxy (/v1/chat/completions)".to_string(),
            category: "Acquisition".to_string(),
            status: if has_openai_proxy {
                "completed"
            } else {
                "need_to_do"
            }
            .to_string(),
            repo_path: "src/api/mod.rs, src/rag/firewall.rs".to_string(),
            detail: if has_openai_proxy {
                "Drop-in proxy route detected in router."
            } else {
                "Not yet routed — needed for 1-line base_url adoption wedge."
            }
            .to_string(),
        },
        ReadinessCheck {
            key: "chk_eu_pii_pack".to_string(),
            label: "EU PII Pack (IBAN, EU VAT, Belgian NISS) & Art. 12 Export".to_string(),
            category: "Compliance".to_string(),
            status: if has_eu_pii && has_audit_export {
                "completed"
            } else {
                "need_to_do"
            }
            .to_string(),
            repo_path: "src/rag/firewall.rs, src/api/admin.rs".to_string(),
            detail: if has_eu_pii && has_audit_export {
                "EU PII detectors and Art. 12 export endpoint detected."
            } else {
                "Currently covers Email/Phone/US SSN/Secret; add EU IBAN/VAT/NISS + 180-day export."
            }
            .to_string(),
        },
        ReadinessCheck {
            key: "chk_readme_plg".to_string(),
            label: "Public Developer README.md & 1-Command MCP Install".to_string(),
            category: "GTM".to_string(),
            status: if readme_exists {
                "completed"
            } else {
                "need_to_do"
            }
            .to_string(),
            repo_path: "README.md".to_string(),
            detail: if readme_exists {
                "Root README.md present."
            } else {
                "Missing at repository root — blocks developer PLG funnel."
            }
            .to_string(),
        },
        ReadinessCheck {
            key: "chk_http_mcp".to_string(),
            label: "Stateless Enterprise HTTP MCP Transport + OAuth 2.1".to_string(),
            category: "Scale".to_string(),
            status: if has_http_mcp {
                "completed"
            } else {
                "need_to_do"
            }
            .to_string(),
            repo_path: "src/rag/mcp.rs, src/api/mod.rs".to_string(),
            detail: if has_http_mcp {
                "HTTP MCP transport detected."
            } else {
                "Currently stdio-only (`rag --mcp`); add stateless HTTP for team deployments."
            }
            .to_string(),
        },
    ]
}

fn build_default_work_items(
    report_date: &str,
    checks: &[ReadinessCheck],
) -> Vec<NewMarketWorkItem> {
    let check_status = |key: &str, fallback: &str| -> String {
        checks
            .iter()
            .find(|c| c.key == key)
            .map_or_else(|| fallback.to_string(), |c| c.status.clone())
    };

    vec![
        // Completed Core Capabilities (Phase 1 Audit)
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "cap_balanced_compression".to_string(),
            title: "Deterministic 30–55% Constraint-Locked Compression (Balanced Mode)".to_string(),
            category: "completed_capability".to_string(),
            status: check_status("chk_balanced_compression", "completed"),
            assignee: "Core Engine".to_string(),
            team_lane: "Engineering".to_string(),
            target_market: "Both".to_string(),
            effort: "L".to_string(),
            business_outcome: "Revenue".to_string(),
            target_repo_area: "src/algorithms/sparse_coding.rs, src/pipeline/orchestrator.rs".to_string(),
            due_date: String::new(),
            notes: "Verified in ARCHITECTURE.md §1.5; protects negations, numbers, and multi-word constraint locks.".to_string(),
            evidence_ref: "ARCHITECTURE.md §1.5".to_string(),
            sort_order: 10,
        },
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "cap_own_data_vault".to_string(),
            title: "3-Tier Zero-Upload Own Data Local Vault (FSA / OPFS / Rust Daemon)".to_string(),
            category: "completed_capability".to_string(),
            status: check_status("chk_own_data_vault", "completed"),
            assignee: "Platform Team".to_string(),
            team_lane: "Security & EU".to_string(),
            target_market: "EU".to_string(),
            effort: "L".to_string(),
            business_outcome: "Acquisition".to_string(),
            target_repo_area: "static/local_vault.js, src/bin/rag.rs, src/rag/local.rs".to_string(),
            due_date: String::new(),
            notes: "Raw files never leave user device; solves EU CLOUD Act / GDPR Art. 48 blockers.".to_string(),
            evidence_ref: "ARCHITECTURE.md §2.1".to_string(),
            sort_order: 20,
        },
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "cap_grounding_verifier".to_string(),
            title: "LLM-Free [F#] Grounding Verifier & SHA-256 Art. 12 Certificates".to_string(),
            category: "completed_capability".to_string(),
            status: check_status("chk_grounding_verifier", "completed"),
            assignee: "Core Engine".to_string(),
            team_lane: "Security & EU".to_string(),
            target_market: "Both".to_string(),
            effort: "M".to_string(),
            business_outcome: "Retention".to_string(),
            target_repo_area: "src/npae/grounding/verifier.rs, src/rag/mcp.rs".to_string(),
            due_date: String::new(),
            notes: "Deterministic claim/numeric/conflict verification + SHA-256 VerificationCertificate.".to_string(),
            evidence_ref: "src/rag/mcp.rs:120".to_string(),
            sort_order: 30,
        },
        // Prioritized Need-To-Do Roadmap Features (Phase 4)
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "feat_1_openai_proxy".to_string(),
            title: "Ship Drop-In OpenAI/Anthropic Firewall & Compression Proxy (/v1/chat/completions)".to_string(),
            category: "immediate_action".to_string(),
            status: check_status("chk_openai_proxy", "need_to_do"),
            assignee: "Unassigned".to_string(),
            team_lane: "Engineering".to_string(),
            target_market: "Both".to_string(),
            effort: "M".to_string(),
            business_outcome: "Acquisition".to_string(),
            target_repo_area: "src/api/mod.rs, src/rag/firewall.rs, src/bin/rag.rs".to_string(),
            due_date: String::new(),
            notes: "1-line base_url swap running OryxContextFirewall + Balanced compression + local PII restoration.".to_string(),
            evidence_ref: "Gap G2/G4 — Portkey/LiteLLM wedge".to_string(),
            sort_order: 100,
        },
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "feat_2_eu_pii_art12".to_string(),
            title: "Build EU PII Pack (IBAN, EU VAT, Belgian NISS) + 6-Month Art. 12 Audit Export".to_string(),
            category: "immediate_action".to_string(),
            status: check_status("chk_eu_pii_pack", "need_to_do"),
            assignee: "Unassigned".to_string(),
            team_lane: "Security & EU".to_string(),
            target_market: "EU".to_string(),
            effort: "M".to_string(),
            business_outcome: "Revenue".to_string(),
            target_repo_area: "src/rag/firewall.rs, src/rag/mcp.rs, src/api/admin.rs".to_string(),
            due_date: String::new(),
            notes: "Directly satisfies EU AI Act Art. 12 & Art. 26(6) ahead of Dec 2, 2027 enforcement.".to_string(),
            evidence_ref: "Reg. (EU) 2026/1744 — Gap G3".to_string(),
            sort_order: 110,
        },
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "feat_3_finops_dashboard".to_string(),
            title: "Launch Admin FinOps ROI & Token-Savings Dashboard + CFO Export".to_string(),
            category: "immediate_action".to_string(),
            status: "need_to_do".to_string(),
            assignee: "Unassigned".to_string(),
            team_lane: "Frontend UI".to_string(),
            target_market: "US".to_string(),
            effort: "S".to_string(),
            business_outcome: "Retention".to_string(),
            target_repo_area: "src/api/admin.rs, static/admin.html, static/admin.js".to_string(),
            due_date: String::new(),
            notes: "Translate saved tokens & Tier 1/2/3 routing into hard USD savings for NY CFO renewals.".to_string(),
            evidence_ref: "src/api/mod.rs compression-analytics".to_string(),
            sort_order: 120,
        },
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "feat_4_http_mcp".to_string(),
            title: "Add Stateless HTTP MCP Transport + OAuth 2.1 Tenant RBAC".to_string(),
            category: "roadmap_feature".to_string(),
            status: check_status("chk_http_mcp", "need_to_do"),
            assignee: "Unassigned".to_string(),
            team_lane: "Engineering".to_string(),
            target_market: "Both".to_string(),
            effort: "M".to_string(),
            business_outcome: "Acquisition".to_string(),
            target_repo_area: "src/rag/mcp.rs, src/api/mod.rs, src/api/middleware.rs".to_string(),
            due_date: String::new(),
            notes: "Upgrade oryx-mcp from stdio-only to AAIF stateless HTTP for 50–500 seat enterprise teams.".to_string(),
            evidence_ref: "modelcontextprotocol.io — Gap G4".to_string(),
            sort_order: 130,
        },
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "feat_5_readme_plg".to_string(),
            title: "Publish Root README.md, Docker/Homebrew One-Liners & oryx-mcp Quickstart".to_string(),
            category: "roadmap_feature".to_string(),
            status: check_status("chk_readme_plg", "need_to_do"),
            assignee: "Unassigned".to_string(),
            team_lane: "Product".to_string(),
            target_market: "Both".to_string(),
            effort: "S".to_string(),
            business_outcome: "Acquisition".to_string(),
            target_repo_area: "README.md, Dockerfile, src/bin/rag.rs".to_string(),
            due_date: String::new(),
            notes: "Remove zero-doc friction and turn oryx-mcp into a bottom-up PLG funnel.".to_string(),
            evidence_ref: "README.md verified absent".to_string(),
            sort_order: 140,
        },
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "feat_6_pgvector_scale".to_string(),
            title: "Complete PostgreSQL + pgvector HNSW Backend (GAP-15 + GAP-39)".to_string(),
            category: "roadmap_feature".to_string(),
            status: "need_to_do".to_string(),
            assignee: "Unassigned".to_string(),
            team_lane: "Engineering".to_string(),
            target_market: "Both".to_string(),
            effort: "L".to_string(),
            business_outcome: "Retention".to_string(),
            target_repo_area: "crates/db/, src/rag/store.rs, Cargo.toml".to_string(),
            due_date: String::new(),
            notes: "Eliminates SQLite <10K chunk full-table cosine scan limit for large enterprise datarooms.".to_string(),
            evidence_ref: "ARCHITECTURE.md §3.2, GAP-15/39".to_string(),
            sort_order: 150,
        },
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "feat_7_sso_metering".to_string(),
            title: "Add Enterprise SSO (OIDC/SAML) + Workspace Metering / Entitlements".to_string(),
            category: "roadmap_feature".to_string(),
            status: "need_to_do".to_string(),
            assignee: "Unassigned".to_string(),
            team_lane: "Security & EU".to_string(),
            target_market: "Both".to_string(),
            effort: "M".to_string(),
            business_outcome: "Revenue".to_string(),
            target_repo_area: "src/api/auth.rs, src/api/middleware.rs".to_string(),
            due_date: String::new(),
            notes: "Required procurement checkbox for US Fortune 1000 and EU regulated enterprises.".to_string(),
            evidence_ref: "src/api/mod.rs (JWT+bcrypt only)".to_string(),
            sort_order: 160,
        },
        // 90-Day GTM Milestones (Phase 5)
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "gtm_30_plg_launch".to_string(),
            title: "Day 1–30: Launch oryx-mcp on MCP Registries & Show HN with Live Benchmark".to_string(),
            category: "gtm_milestone".to_string(),
            status: "need_to_do".to_string(),
            assignee: "Unassigned".to_string(),
            team_lane: "US GTM".to_string(),
            target_market: "Both".to_string(),
            effort: "S".to_string(),
            business_outcome: "Acquisition".to_string(),
            target_repo_area: "README.md, reports/market-analysis-2026-12-11.md".to_string(),
            due_date: String::new(),
            notes: "Side-by-side 30–55% Balanced savings + zero dropped constraints + [F#] verification demo.".to_string(),
            evidence_ref: "90-Day GTM Plan (Days 1–30)".to_string(),
            sort_order: 200,
        },
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "gtm_60_ny_shadow_pilots".to_string(),
            title: "Day 31–60 (NY): Outreach to 40 NYC FinTech/PE VP Engs for 7-Day Shadow ROI Audit".to_string(),
            category: "gtm_milestone".to_string(),
            status: "need_to_do".to_string(),
            assignee: "Unassigned".to_string(),
            team_lane: "US GTM".to_string(),
            target_market: "US".to_string(),
            effort: "M".to_string(),
            business_outcome: "Revenue".to_string(),
            target_repo_area: "reports/market-analysis-2026-12-11.md".to_string(),
            due_date: String::new(),
            notes: "Run proxy in shadow mode and deliver CFO token savings + hallucination reduction report.".to_string(),
            evidence_ref: "90-Day GTM Plan (Days 31–60 US)".to_string(),
            sort_order: 210,
        },
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "gtm_60_brussels_whitepaper".to_string(),
            title: "Day 31–60 (Brussels): Publish EU AI Act Art. 12 & GDPR Art. 48 Sovereign RAG Whitepaper".to_string(),
            category: "gtm_milestone".to_string(),
            status: "need_to_do".to_string(),
            assignee: "Unassigned".to_string(),
            team_lane: "EU GTM".to_string(),
            target_market: "EU".to_string(),
            effort: "M".to_string(),
            business_outcome: "Revenue".to_string(),
            target_repo_area: "reports/market-analysis-2026-12-11.md".to_string(),
            due_date: String::new(),
            notes: "Target 30 Brussels law firms, public-affairs consultancies, and Benelux CISOs/DPOs.".to_string(),
            evidence_ref: "90-Day GTM Plan (Days 31–60 EU)".to_string(),
            sort_order: 220,
        },
        NewMarketWorkItem {
            report_date: report_date.to_string(),
            item_key: "gtm_90_convert_annual".to_string(),
            title: "Day 61–90: Convert Pilots to Annual Team/Sovereign Contracts & Publish 2 Case Studies".to_string(),
            category: "gtm_milestone".to_string(),
            status: "need_to_do".to_string(),
            assignee: "Unassigned".to_string(),
            team_lane: "US GTM".to_string(),
            target_market: "Both".to_string(),
            effort: "M".to_string(),
            business_outcome: "Revenue".to_string(),
            target_repo_area: "reports/market-analysis-2026-12-11.md".to_string(),
            due_date: String::new(),
            notes: "1 NY FinOps ROI case study + 1 Brussels Sovereign Compliance case study.".to_string(),
            evidence_ref: "90-Day GTM Plan (Days 61–90)".to_string(),
            sort_order: 230,
        },
    ]
}

async fn build_live_audit_snapshot(
    pool: &SqlitePool,
    tenant_id: &str,
) -> Result<LiveAuditSnapshot, AppError> {
    let stats = crate::domain::admin_get_stats(pool, tenant_id).await?;
    let rag_docs = Repository::count_rag_documents_scoped(pool, tenant_id).await?;
    let readiness_checks = tokio::task::spawn_blocking(run_codebase_readiness_checks_sync)
        .await
        .map_err(|e| AppError::Internal(format!("Readiness check task failed: {e}")))?;

    let today = Utc::now().date_naive();
    let deadline = NaiveDate::from_ymd_opt(
        EU_AI_ACT_DEADLINE.0,
        EU_AI_ACT_DEADLINE.1,
        EU_AI_ACT_DEADLINE.2,
    )
    .unwrap_or(today);
    let eu_days = (deadline - today).num_days().max(0);

    let total_users = stats["total_users"].as_i64().unwrap_or(0);
    let total_compressions = stats["total_compressions"].as_i64().unwrap_or(0);
    let total_tokens_saved = stats["total_tokens_saved"].as_i64().unwrap_or(0);

    #[allow(clippy::cast_precision_loss)]
    let est_savings = (total_tokens_saved.max(0) as f64 / 1_000_000.0) * 3.0;

    Ok(LiveAuditSnapshot {
        total_users,
        total_compressions,
        total_tokens_saved,
        estimated_api_savings_usd: (est_savings * 100.0).round() / 100.0,
        rag_documents_count: rag_docs,
        eu_ai_act_days_remaining: eu_days,
        generated_at: Utc::now().to_rfc3339(),
        readiness_checks,
    })
}

/// Loads the requested (or latest) market report, runs live tenant telemetry/readiness checks,
/// idempotently seeds default team work items if none exist, and returns the unified workspace payload.
///
/// # Errors
/// Returns [`AppError::BadRequest`] for an invalid date format, [`AppError::NotFound`] if a
/// specifically requested report date does not exist, or [`AppError::Database`]/[`AppError::Internal`].
///
/// # Panics
/// Never.
pub async fn admin_get_market_workspace_scoped(
    pool: &SqlitePool,
    tenant_id: &str,
    requested_date: Option<&str>,
    actor: &str,
) -> Result<MarketWorkspacePayload, AppError> {
    let reports = admin_list_market_reports().await?;

    let (active_report_date, active_filename, markdown) = if let Some(date_str) = requested_date {
        let owned = date_str.to_string();
        let (fname, md) = tokio::task::spawn_blocking(move || read_report_file_sync(&owned))
            .await
            .map_err(|e| AppError::Internal(format!("Report read task failed: {e}")))??;
        (date_str.to_string(), fname, md)
    } else if let Some(latest) = reports.first() {
        let owned = latest.report_date.clone();
        let (fname, md) = tokio::task::spawn_blocking(move || read_report_file_sync(&owned))
            .await
            .map_err(|e| AppError::Internal(format!("Report read task failed: {e}")))??;
        (latest.report_date.clone(), fname, md)
    } else {
        let today = Utc::now().format("%Y-%m-%d").to_string();
        (
            today,
            String::new(),
            "# No Market Analysis Report Found\n\nRun the `market-value-analyst` skill to generate `reports/market-analysis-YYYY-MM-DD.md`.".to_string(),
        )
    };

    let live_audit = build_live_audit_snapshot(pool, tenant_id).await?;
    let defaults = build_default_work_items(&active_report_date, &live_audit.readiness_checks);
    Repository::seed_market_work_items_scoped(pool, tenant_id, &defaults, actor).await?;
    let tasks =
        Repository::list_market_work_items_scoped(pool, tenant_id, &active_report_date).await?;

    Ok(MarketWorkspacePayload {
        reports,
        active_report_date,
        active_filename,
        markdown,
        live_audit,
        tasks,
    })
}

/// Lists tenant-scoped work items for a report date (seeding defaults on first access).
///
/// # Errors
/// Returns [`AppError::BadRequest`] if `report_date` is invalid or [`AppError::Database`] on DB error.
///
/// # Panics
/// Never.
pub async fn admin_list_market_tasks_scoped(
    pool: &SqlitePool,
    tenant_id: &str,
    report_date: &str,
    actor: &str,
) -> Result<Vec<MarketWorkItem>, AppError> {
    if !is_valid_iso_date(report_date) {
        return Err(AppError::Validation(
            "Invalid report date format; expected YYYY-MM-DD".to_string(),
        ));
    }
    let checks = tokio::task::spawn_blocking(run_codebase_readiness_checks_sync)
        .await
        .map_err(|e| AppError::Internal(format!("Readiness check task failed: {e}")))?;
    let defaults = build_default_work_items(report_date, &checks);
    Repository::seed_market_work_items_scoped(pool, tenant_id, &defaults, actor).await?;
    Repository::list_market_work_items_scoped(pool, tenant_id, report_date).await
}

/// Creates a new custom team work item scoped to `tenant_id` after allowlist validation.
///
/// # Errors
/// Returns [`AppError::BadRequest`] if any input fails length or allowlist validation.
///
/// # Panics
/// Never.
pub async fn admin_create_market_task_scoped(
    pool: &SqlitePool,
    tenant_id: &str,
    req: CreateMarketTaskRequest,
    actor: &str,
) -> Result<MarketWorkItem, AppError> {
    if !is_valid_iso_date(&req.report_date) {
        return Err(AppError::Validation(
            "Invalid report_date; expected YYYY-MM-DD".to_string(),
        ));
    }
    let title = req.title.trim().to_string();
    if title.len() < 3 || title.len() > 200 {
        return Err(AppError::Validation(
            "Task title must be between 3 and 200 characters".to_string(),
        ));
    }
    let category = req
        .category
        .unwrap_or_else(|| "roadmap_feature".to_string());
    if !ALLOWED_CATEGORIES.contains(&category.as_str()) {
        return Err(AppError::Validation("Invalid category value".to_string()));
    }
    let status = req.status.unwrap_or_else(|| "need_to_do".to_string());
    if !ALLOWED_STATUSES.contains(&status.as_str()) {
        return Err(AppError::Validation("Invalid status value".to_string()));
    }
    let target_market = req.target_market.unwrap_or_else(|| "Both".to_string());
    if !ALLOWED_MARKETS.contains(&target_market.as_str()) {
        return Err(AppError::Validation(
            "Invalid target_market; expected US, EU, or Both".to_string(),
        ));
    }
    let effort = req.effort.unwrap_or_else(|| "M".to_string());
    if !ALLOWED_EFFORTS.contains(&effort.as_str()) {
        return Err(AppError::Validation(
            "Invalid effort; expected S, M, or L".to_string(),
        ));
    }
    let business_outcome = req
        .business_outcome
        .unwrap_or_else(|| "Revenue".to_string());
    if !ALLOWED_OUTCOMES.contains(&business_outcome.as_str()) {
        return Err(AppError::Validation(
            "Invalid business_outcome; expected Revenue, Retention, or Acquisition".to_string(),
        ));
    }
    let due_date = req.due_date.unwrap_or_default().trim().to_string();
    if !due_date.is_empty() && !is_valid_iso_date(&due_date) {
        return Err(AppError::Validation(
            "Invalid due_date; expected YYYY-MM-DD or empty".to_string(),
        ));
    }

    let assignee = clamp_trimmed(req.assignee.as_deref().unwrap_or("Unassigned"), 80);
    let team_lane = clamp_trimmed(req.team_lane.as_deref().unwrap_or("Engineering"), 60);
    let target_repo_area = clamp_trimmed(req.target_repo_area.as_deref().unwrap_or(""), 240);
    let notes = clamp_trimmed(req.notes.as_deref().unwrap_or(""), 2000);

    let new_item = NewMarketWorkItem {
        report_date: req.report_date,
        item_key: format!("custom_{}", Uuid::new_v4().simple()),
        title,
        category,
        status,
        assignee: if assignee.is_empty() {
            "Unassigned".to_string()
        } else {
            assignee
        },
        team_lane: if team_lane.is_empty() {
            "Engineering".to_string()
        } else {
            team_lane
        },
        target_market,
        effort,
        business_outcome,
        target_repo_area,
        due_date,
        notes,
        evidence_ref: format!("Added by {actor}"),
        sort_order: 500,
    };

    Repository::create_market_work_item_scoped(pool, tenant_id, &new_item, actor).await
}

/// Validates and applies a partial update to an existing tenant-scoped work item.
///
/// # Errors
/// Returns [`AppError::BadRequest`] on invalid field values or [`AppError::NotFound`] if missing.
///
/// # Panics
/// Never.
pub async fn admin_update_market_task_scoped(
    pool: &SqlitePool,
    tenant_id: &str,
    task_id: &str,
    mut patch: UpdateMarketWorkItemPatch,
    actor: &str,
) -> Result<MarketWorkItem, AppError> {
    if let Some(ref s) = patch.status {
        if !ALLOWED_STATUSES.contains(&s.as_str()) {
            return Err(AppError::Validation("Invalid status value".to_string()));
        }
    }
    if let Some(ref d) = patch.due_date {
        let trimmed = d.trim();
        if !trimmed.is_empty() && !is_valid_iso_date(trimmed) {
            return Err(AppError::Validation(
                "Invalid due_date; expected YYYY-MM-DD or empty".to_string(),
            ));
        }
        patch.due_date = Some(trimmed.to_string());
    }
    if let Some(ref a) = patch.assignee {
        patch.assignee = Some(clamp_trimmed(a, 80));
    }
    if let Some(ref l) = patch.team_lane {
        patch.team_lane = Some(clamp_trimmed(l, 60));
    }
    if let Some(ref n) = patch.notes {
        patch.notes = Some(clamp_trimmed(n, 2000));
    }

    Repository::update_market_work_item_scoped(pool, tenant_id, task_id, &patch, actor)
        .await?
        .ok_or_else(|| AppError::NotFound("Market work item not found".to_string()))
}

fn clamp_trimmed(raw: &str, max_chars: usize) -> String {
    raw.trim().chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_valid_report_date_rejects_traversal() {
        assert_eq!(
            extract_valid_report_date("market-analysis-2026-12-11.md"),
            Some("2026-12-11".to_string())
        );
        assert_eq!(
            extract_valid_report_date("../market-analysis-2026-12-11.md"),
            None
        );
        assert_eq!(
            extract_valid_report_date("market-analysis-2026-13-99.md"),
            None
        );
        assert_eq!(extract_valid_report_date("other.md"), None);
    }

    #[tokio::test]
    async fn test_market_work_items_tenant_isolation_and_crud() {
        let pool = sqlx::sqlite::SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .expect("in-memory sqlite pool");

        sqlx::migrate!("./migrations")
            .run(&pool)
            .await
            .expect("migrations");

        let seeded = admin_list_market_tasks_scoped(&pool, "tenant_a", "2026-12-11", "admin_a")
            .await
            .expect("seed tenant_a");
        assert!(!seeded.is_empty());

        let created = admin_create_market_task_scoped(
            &pool,
            "tenant_a",
            CreateMarketTaskRequest {
                report_date: "2026-12-11".to_string(),
                title: "Verify Brussels DPO checklist".to_string(),
                category: Some("gtm_milestone".to_string()),
                status: Some("in_progress".to_string()),
                assignee: Some("navin".to_string()),
                team_lane: Some("EU GTM".to_string()),
                target_market: Some("EU".to_string()),
                effort: Some("S".to_string()),
                business_outcome: Some("Revenue".to_string()),
                target_repo_area: Some("reports/".to_string()),
                due_date: Some("2027-01-15".to_string()),
                notes: Some("Kickoff call scheduled".to_string()),
            },
            "admin_a",
        )
        .await
        .expect("create custom task");

        // Cross-tenant update must return NotFound
        let cross = admin_update_market_task_scoped(
            &pool,
            "tenant_b",
            &created.id,
            UpdateMarketWorkItemPatch {
                status: Some("completed".to_string()),
                assignee: None,
                team_lane: None,
                due_date: None,
                notes: None,
            },
            "admin_b",
        )
        .await;
        assert!(cross.is_err());

        // Same-tenant update succeeds
        let updated = admin_update_market_task_scoped(
            &pool,
            "tenant_a",
            &created.id,
            UpdateMarketWorkItemPatch {
                status: Some("completed".to_string()),
                assignee: Some("eu-lead".to_string()),
                team_lane: None,
                due_date: None,
                notes: Some("Signed off".to_string()),
            },
            "admin_a",
        )
        .await
        .expect("update same tenant");
        assert_eq!(updated.status, "completed");
        assert_eq!(updated.assignee, "eu-lead");
    }
}
