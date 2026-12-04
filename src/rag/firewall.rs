//! Local Context Firewall with reversible PII/secret vault, prompt compression,
//! deterministic model tier routing, grounding verification, and local restoration
//! (`src/rag/firewall.rs`).
//!
//! // ARCH: ARCHITECTURE.md §1.2, §1.4, §2.1, §7.2 — Ensures raw emails, phone numbers,
//! // SSNs, and API/Bearer secrets never leave the user's device when compressing or routing
//! // prompts to external LLMs, while verifying downstream answers with SHA-256 certificates
//! // and restoring non-secret PII placeholders deterministically on-device.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, LazyLock};

use dashmap::DashMap;
use regex::Regex;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use crate::npae::aggressive::config::ConfigHandle;
use crate::npae::grounding::verifier::{verify_grounding, NumberedFact, VerifyGroundingRequest};
use crate::npae::grounding::verifier::{GroundingReport, UnsupportedClaim, VerifiedItem};
use crate::npae::ory::OryEngine;
use crate::npae::schema::types::{NpaeConfig, RenderStyle};
use crate::pipeline::orchestrator::PipelineOrchestrator;
use crate::scenario::prompt_builder::{
    classify_query_complexity, DetailLevelOverride, QueryComplexity,
};
use crate::session::SessionHistory;
use crate::types::OrchestratorResponse;
use crate::utils::tokens::estimate_tokens;

use super::mcp::{
    block_on_orchestrator, build_verification_certificate, compute_savings_pct,
    load_default_unified_config, VerificationCertificate,
};

/// Maximum accepted raw prompt byte length for [`OryxContextFirewall::prepare_request`] (64 KiB).
pub const MAX_FIREWALL_PROMPT_BYTES: usize = 64 * 1024;
/// Maximum accepted raw prompt word count for [`OryxContextFirewall::prepare_request`].
pub const MAX_FIREWALL_PROMPT_WORDS: usize = 8_000;
/// Maximum accepted `llm_answer` byte length for [`OryxContextFirewall::verify_and_restore`] (64 KiB).
pub const MAX_FIREWALL_ANSWER_BYTES: usize = 64 * 1024;
/// Maximum accepted `harness_prompt` byte length for [`OryxContextFirewall::verify_and_restore`] (128 KiB).
pub const MAX_FIREWALL_HARNESS_BYTES: usize = 128 * 1024;
/// Maximum accepted `facts` slice length for [`OryxContextFirewall::verify_and_restore`].
pub const MAX_FIREWALL_FACTS_COUNT: usize = 64;
/// Maximum accepted `redaction_map.entries` length for [`OryxContextFirewall::verify_and_restore`].
pub const MAX_FIREWALL_REDACTION_ENTRIES: usize = 256;

/// Canonical tier label for simple low-token lookups with zero unresolved conflicts.
pub const MODEL_TIER_LOCAL_SLM: &str = "Tier 1: Local SLM";
/// Canonical tier label for standard bounded synthesis.
pub const MODEL_TIER_BALANCED_FRONTIER: &str = "Tier 2: Balanced Frontier";
/// Canonical tier label for multi-factor analysis, high token volume, or conflicting evidence.
pub const MODEL_TIER_FRONTIER_REASONING: &str = "Tier 3: Frontier Reasoning";

static SECRET_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?-i)\b(?i:Bearer)\s+[A-Za-z0-9\-._~+/]+=*|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b|\bsk-[A-Za-z0-9_-]{10,}\b|\bgh[pousr]_[A-Za-z0-9]{12,}\b|\bAKIA[0-9A-Z]{16}\b",
    )
    .ok()
});

static EMAIL_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b").ok());

static SSN_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"\b\d{3}-\d{2}-\d{4}\b").ok());

static PHONE_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?:\+\d{1,3}[\s.-]?(?:\(\d{2,5}\)[\s.-]?|\d{2,5}[\s.-])\d{3,5}(?:[\s.-]?\d{3,5})?|(?:\(\d{3}\)[\s.-]?|\b\d{3}[\s.-])\d{3}[\s.-]?\d{4})\b",
    )
    .ok()
});

static EXISTING_PLACEHOLDER_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"\[(EMAIL|PHONE|SSN|SECRET)_(\d+)\]").ok());

/// Category of sensitive entity redacted by [`OryxContextFirewall`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum PiiEntityKind {
    /// Email address (`[EMAIL_#]`).
    Email,
    /// Telephone number (`[PHONE_#]`).
    Phone,
    /// US Social Security Number (`[SSN_#]`).
    Ssn,
    /// API key, GitHub/AWS credential, or Bearer token (`[SECRET_#]`).
    Secret,
}

impl PiiEntityKind {
    /// Returns the placeholder prefix token for this entity category.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    const fn placeholder_prefix(self) -> &'static str {
        match self {
            Self::Email => "EMAIL",
            Self::Phone => "PHONE",
            Self::Ssn => "SSN",
            Self::Secret => "SECRET",
        }
    }
}

/// A single reversible redaction mapping retained locally on-device.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PiiRedactionEntry {
    /// Deterministic placeholder token inserted into sanitized text (e.g. `"[EMAIL_1]"`).
    pub placeholder: String,
    /// Sensitive entity category (`email`, `phone`, `ssn`, or `secret`).
    pub kind: PiiEntityKind,
    /// Original raw value stored strictly on-device.
    pub original: String,
}

/// Reversible on-device PII vault mapping placeholder tokens back to original values.
///
/// // ARCH: ARCHITECTURE.md §2.1 — Raw PII/secrets stay strictly inside this local vault and are
/// // never transmitted to external LLM providers.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct PiiRedactionMap {
    /// Ordered unique redaction mappings produced for a prompt.
    #[serde(default)]
    pub entries: Vec<PiiRedactionEntry>,
}

/// Output produced by [`OryxContextFirewall::prepare_request`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FirewallPrepareResult {
    /// Prompt after reversible PII/secret masking (before compression).
    pub sanitized_prompt: String,
    /// Compressed sanitized prompt with guaranteed placeholder preservation.
    pub compressed_prompt: String,
    /// Estimated BPE token count of `sanitized_prompt`.
    pub input_tokens: u32,
    /// Estimated BPE token count of `compressed_prompt`.
    pub output_tokens: u32,
    /// Percentage token reduction from `input_tokens` to `output_tokens`.
    pub savings_pct: f64,
    /// Number of unique sensitive entities masked.
    pub pii_entities_masked: usize,
    /// Ordered list of placeholder tokens active in `sanitized_prompt` and `compressed_prompt`.
    pub placeholders: Vec<String>,
    /// Deterministic model routing recommendation (`Tier 1..3`).
    pub recommended_model_tier: String,
    /// Local reversible redaction vault retained on-device for post-LLM restoration.
    pub redaction_map: PiiRedactionMap,
}

/// Output produced by [`OryxContextFirewall::verify_and_restore`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FirewallVerifyRestoreResult {
    /// Overall deterministic grounding pass/fail verdict.
    pub passed: bool,
    /// `true` when the answer violated the `<output_contract>` format.
    pub contract_violated: bool,
    /// Overall faithfulness score in `[0.0, 1.0]`.
    pub grounding_score: f32,
    /// Verified `FOUND` items backed by cited `[F#]` facts.
    pub grounded: Vec<VerifiedItem>,
    /// Verified `PARTIAL_MATCH` items backed by cited `[F#]` facts plus gap notes.
    pub partial: Vec<VerifiedItem>,
    /// Verified `NOT_FOUND` items that abstained cleanly.
    pub not_found: Vec<VerifiedItem>,
    /// Claims or rows failing citation, numeric/date, lexical, or injection checks.
    pub unsupported_claims: Vec<UnsupportedClaim>,
    /// Requested items missing from the response table.
    pub missing_items: Vec<String>,
    /// Tamper-evident EU AI Act Article 12 SHA-256 verification certificate.
    pub verification_certificate: VerificationCertificate,
    /// Verified answer with non-secret PII placeholders restored locally (`[SECRET_#]` withheld unless `restore_secrets == true`).
    pub restored_answer: String,
}

/// Pure-Rust Local Context Firewall coordinating reversible PII masking, in-memory prompt
/// compression, deterministic model tier routing, grounding verification, and local restoration.
///
/// // ARCH: ARCHITECTURE.md §2.1, §1.2, §7.2 — Zero cloud egress for raw PII/secrets.
#[derive(Clone)]
pub struct OryxContextFirewall {
    orchestrator: Arc<PipelineOrchestrator>,
    runtime_handle: Option<tokio::runtime::Handle>,
}

impl fmt::Debug for OryxContextFirewall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OryxContextFirewall")
            .field("has_runtime_handle", &self.runtime_handle.is_some())
            .finish_non_exhaustive()
    }
}

impl OryxContextFirewall {
    /// Creates an [`OryxContextFirewall`] backed by the provided [`PipelineOrchestrator`].
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn new(orchestrator: Arc<PipelineOrchestrator>) -> Self {
        Self {
            orchestrator,
            runtime_handle: tokio::runtime::Handle::try_current().ok(),
        }
    }

    /// Attaches an explicit Tokio [`tokio::runtime::Handle`] so compression reuses the caller's
    /// runtime when invoked from `spawn_blocking` or synchronous threads.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn with_runtime_handle(mut self, handle: tokio::runtime::Handle) -> Self {
        self.runtime_handle = Some(handle);
        self
    }

    /// Creates an [`OryxContextFirewall`] backed by an in-memory [`PipelineOrchestrator`]
    /// loaded from `ORYX_CONFIG_PATH`, `config/unified.json`, or the embedded fallback config.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn with_in_memory_orchestrator() -> Self {
        // ARCH: §1.4 & §2 — Pure in-memory orchestrator with zero SQLite dependencies.
        let cfg = load_default_unified_config();
        let config_handle = Arc::new(ConfigHandle::new(cfg));
        let ory_engine = Arc::new(Mutex::new(OryEngine::new()));
        let schema_priors = Arc::new(DashMap::new());
        let orchestrator = Arc::new(PipelineOrchestrator::build(
            schema_priors,
            config_handle,
            ory_engine,
        ));
        Self::new(orchestrator)
    }

    /// Deterministically masks emails (`[EMAIL_#]`), phone numbers (`[PHONE_#]`), SSNs
    /// (`[SSN_#]`), and Bearer/API secrets (`[SECRET_#]`), reusing identical placeholders when
    /// the same sensitive value appears multiple times.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn redact_pii_reversible(&self, text: &str) -> (String, PiiRedactionMap) {
        // Initialize sequence counters above any attacker-supplied `[EMAIL_N]`/`[PHONE_N]`/
        // `[SSN_N]`/`[SECRET_N]` tokens already in `text` to guarantee collision-free placeholders.
        let mut vault = RedactionVaultBuilder::with_existing_floor(text);
        // Order matters: Secrets first (so Bearer/JWT/sk- keys never trigger email/phone patterns),
        // then Emails, then SSNs (before Phone so `123-45-6789` never matches phone digits), then Phones.
        let after_secrets =
            apply_regex_mask(text, SECRET_RE.as_ref(), PiiEntityKind::Secret, &mut vault);
        let after_emails = apply_regex_mask(
            &after_secrets,
            EMAIL_RE.as_ref(),
            PiiEntityKind::Email,
            &mut vault,
        );
        let after_ssns = apply_regex_mask(
            &after_emails,
            SSN_RE.as_ref(),
            PiiEntityKind::Ssn,
            &mut vault,
        );
        let after_phones = apply_regex_mask(
            &after_ssns,
            PHONE_RE.as_ref(),
            PiiEntityKind::Phone,
            &mut vault,
        );

        (
            after_phones,
            PiiRedactionMap {
                entries: vault.entries,
            },
        )
    }

    /// Restores non-secret PII placeholders (`[EMAIL_#]`, `[PHONE_#]`, `[SSN_#]`) locally on
    /// the user's device, keeping `[SECRET_#]` tokens masked for defense-in-depth.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn restore_pii(&self, text: &str, map: &PiiRedactionMap) -> String {
        self.restore_pii_with_options(text, map, false)
    }

    /// Restores placeholders from `map` in a single pass, optionally restoring `[SECRET_#]`
    /// tokens only when `restore_secrets` is explicitly `true`.
    ///
    /// Strictly validates that each `entry.placeholder` matches its declared `entry.kind`
    /// (`[EMAIL_<n>]`, `[PHONE_<n>]`, `[SSN_<n>]`, `[SECRET_<n>]`), ignores non-firewall tags such
    /// as `[F1]`, and blocks `[SECRET_*]` restoration unless `restore_secrets == true` even if
    /// `entry.kind` was spoofed.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn restore_pii_with_options(
        &self,
        text: &str,
        map: &PiiRedactionMap,
        restore_secrets: bool,
    ) -> String {
        if text.is_empty() || map.entries.is_empty() {
            return text.to_string();
        }

        let lookup: HashMap<&str, &PiiRedactionEntry> = map
            .entries
            .iter()
            .filter(|entry| {
                is_valid_firewall_placeholder(&entry.placeholder, entry.kind)
                    && (restore_secrets
                        || (entry.kind != PiiEntityKind::Secret
                            && !entry.placeholder.starts_with("[SECRET_")))
            })
            .map(|entry| (entry.placeholder.as_str(), entry))
            .collect();

        if lookup.is_empty() {
            return text.to_string();
        }

        let mut out = String::with_capacity(text.len());
        let mut cursor = 0usize;
        while cursor < text.len() {
            let rest = &text[cursor..];
            let Some(rel_open) = rest.find('[') else {
                out.push_str(rest);
                break;
            };
            let open_idx = cursor + rel_open;
            out.push_str(&text[cursor..open_idx]);

            if let Some(rel_close) = text[open_idx..].find(']') {
                let close_idx = open_idx + rel_close + 1;
                let candidate = &text[open_idx..close_idx];
                if let Some(entry) = lookup.get(candidate) {
                    out.push_str(&entry.original);
                    cursor = close_idx;
                    continue;
                }
            }

            out.push('[');
            cursor = open_idx + 1;
        }
        out
    }

    /// Sanitizes, compresses, verifies placeholder survival, and routes a prompt locally before
    /// external LLM egress.
    ///
    /// # Arguments
    /// * `prompt` - Raw user prompt text (`<= 64 KiB`, `<= 8,000` words).
    /// * `mode` - Optional compression mode (`"balanced"` default, `"gentle"`, or `"aggressive"`).
    /// * `conflict_count` - Unresolved evidence conflict count used in deterministic tier routing.
    ///
    /// # Errors
    /// Returns `Err(String)` if `prompt` is empty or exceeds bounds, `mode` is unsupported, or
    /// `PipelineOrchestrator` fails.
    ///
    /// # Panics
    /// Never.
    pub fn prepare_request(
        &self,
        prompt: &str,
        mode: Option<&str>,
        conflict_count: usize,
    ) -> Result<FirewallPrepareResult, String> {
        let prompt_trimmed = prompt.trim();
        if prompt_trimmed.is_empty() {
            return Err("Invalid params: 'prompt' must not be empty".to_string());
        }
        if prompt.len() > MAX_FIREWALL_PROMPT_BYTES
            || prompt_trimmed.split_whitespace().count() > MAX_FIREWALL_PROMPT_WORDS
        {
            return Err(format!(
                "Invalid params: 'prompt' exceeds {MAX_FIREWALL_PROMPT_BYTES} bytes or {MAX_FIREWALL_PROMPT_WORDS} words"
            ));
        }

        let mode_norm = mode.unwrap_or("balanced").trim().to_ascii_lowercase();
        if !matches!(mode_norm.as_str(), "balanced" | "gentle" | "aggressive") {
            return Err(format!(
                "Invalid params: unsupported mode '{mode_norm}'; expected balanced, gentle, or aggressive"
            ));
        }

        let (sanitized_prompt, redaction_map) = self.redact_pii_reversible(prompt);
        let placeholders: Vec<String> = redaction_map
            .entries
            .iter()
            .map(|e| e.placeholder.clone())
            .collect();
        let pii_entities_masked = placeholders.len();
        let estimated_input_tokens = estimate_tokens(sanitized_prompt.trim());

        let orchestrator = Arc::clone(&self.orchestrator);
        // Protect `[EMAIL_#]`/`[PHONE_#]`/`[SSN_#]`/`[SECRET_#]` tokens as atomic alphanumeric
        // sentinels (`oryxph0001end`) across compression so lexical pruning never mangles
        // `[EMAIL_1]` into `email 1`.
        let (mut prompt_for_orch, sentinel_pairs) =
            protect_placeholders_with_sentinels(&sanitized_prompt, &placeholders);
        let mode_for_orch = mode_norm;

        let resp = block_on_orchestrator(self.runtime_handle.as_ref(), async move {
            let mut session = SessionHistory::new(5);
            let npae_cfg = NpaeConfig {
                render_style: Some(RenderStyle::Crisp),
                ..Default::default()
            };
            let out = orchestrator
                .process(
                    &prompt_for_orch,
                    &mut session,
                    None,
                    Some(&mode_for_orch),
                    Some(&npae_cfg),
                    None,
                )
                .await
                .map_err(|e| e.to_string());
            prompt_for_orch.clear();
            out
        })??;

        let (raw_compressed_prompt, input_tokens) = match resp {
            OrchestratorResponse::Legacy(legacy) => (legacy.response, estimated_input_tokens),
            OrchestratorResponse::Aggressive(aggr) => {
                let in_tok = if aggr.token_original > 0 {
                    aggr.token_original
                } else {
                    estimated_input_tokens
                };
                (aggr.optimized_prompt, in_tok)
            }
        };

        let mut compressed_prompt =
            restore_sentinels_to_placeholders(&raw_compressed_prompt, &sentinel_pairs);
        let mut output_tokens = estimate_tokens(&compressed_prompt);

        // Guarantee every redaction placeholder present in `sanitized_prompt` survives compression.
        let missing_placeholders: Vec<&str> = placeholders
            .iter()
            .map(String::as_str)
            .filter(|ph| !compressed_prompt.contains(ph))
            .collect();
        if !missing_placeholders.is_empty() {
            if !compressed_prompt.is_empty() && !compressed_prompt.ends_with('\n') {
                compressed_prompt.push('\n');
            }
            compressed_prompt.push_str("Constraints: Preserve redaction placeholders: ");
            compressed_prompt.push_str(&missing_placeholders.join(", "));
            output_tokens = estimate_tokens(&compressed_prompt);
        }

        let complexity =
            classify_query_complexity(&sanitized_prompt, &[], &[], DetailLevelOverride::Auto);
        let recommended_model_tier =
            recommend_model_tier(complexity, input_tokens, conflict_count).to_string();
        let savings_pct = compute_savings_pct(input_tokens, output_tokens);

        Ok(FirewallPrepareResult {
            sanitized_prompt,
            compressed_prompt,
            input_tokens,
            output_tokens,
            savings_pct,
            pii_entities_masked,
            placeholders,
            recommended_model_tier,
            redaction_map,
        })
    }

    /// Deterministically verifies `llm_answer` via [`verify_grounding`], builds a SHA-256
    /// [`VerificationCertificate`], and restores non-secret PII tokens locally on the verified reply.
    ///
    /// # Arguments
    /// * `llm_answer` - Candidate LLM answer containing `[F#]` citations and/or placeholders.
    /// * `facts` - Numbered `[F#]` grounding facts.
    /// * `harness_prompt` - Optional rendered harness prompt containing `<facts>` or `<context>` XML.
    /// * `redaction_map` - Reversible PII vault emitted by [`OryxContextFirewall::prepare_request`].
    /// * `restore_secrets` - Whether to restore `[SECRET_#]` tokens (`false` recommended).
    ///
    /// # Errors
    /// Returns `Err(String)` if `llm_answer` is empty or certificate serialization fails.
    ///
    /// # Panics
    /// Never.
    pub fn verify_and_restore(
        &self,
        llm_answer: &str,
        facts: &[NumberedFact],
        harness_prompt: Option<&str>,
        redaction_map: &PiiRedactionMap,
        restore_secrets: bool,
    ) -> Result<FirewallVerifyRestoreResult, String> {
        if llm_answer.trim().is_empty() {
            return Err("Invalid params: 'llm_answer' must not be empty".to_string());
        }
        if llm_answer.len() > MAX_FIREWALL_ANSWER_BYTES {
            return Err(format!(
                "Invalid params: 'llm_answer' exceeds {MAX_FIREWALL_ANSWER_BYTES} bytes"
            ));
        }
        if let Some(harness) = harness_prompt {
            if harness.len() > MAX_FIREWALL_HARNESS_BYTES {
                return Err(format!(
                    "Invalid params: 'harness_prompt' exceeds {MAX_FIREWALL_HARNESS_BYTES} bytes"
                ));
            }
        }
        if facts.len() > MAX_FIREWALL_FACTS_COUNT {
            return Err(format!(
                "Invalid params: 'facts' exceeds maximum count of {MAX_FIREWALL_FACTS_COUNT}"
            ));
        }
        if redaction_map.entries.len() > MAX_FIREWALL_REDACTION_ENTRIES {
            return Err(format!(
                "Invalid params: 'redaction_map.entries' exceeds maximum count of {MAX_FIREWALL_REDACTION_ENTRIES}"
            ));
        }

        let req = VerifyGroundingRequest {
            facts: Vec::new(),
            numbered_facts: facts.to_vec(),
            harness_prompt: harness_prompt.map(str::to_string),
            requested_items: Vec::new(),
            llm_answer: llm_answer.to_string(),
        };
        let report: GroundingReport = verify_grounding(&req).map_err(|e| e.to_string())?;
        let verification_certificate =
            build_verification_certificate(llm_answer, &[], facts, harness_prompt, &report)?;
        let restored_answer =
            self.restore_pii_with_options(llm_answer, redaction_map, restore_secrets);

        Ok(FirewallVerifyRestoreResult {
            passed: report.passed,
            contract_violated: report.contract_violated,
            grounding_score: report.grounding_score,
            grounded: report.grounded,
            partial: report.partial,
            not_found: report.not_found,
            unsupported_claims: report.unsupported_claims,
            missing_items: report.missing_items,
            verification_certificate,
            restored_answer,
        })
    }
}

/// Computes deterministic model tier recommendation from [`QueryComplexity`], token count, and
/// `conflict_count`.
///
/// # Panics
/// Never.
#[must_use]
pub const fn recommend_model_tier(
    complexity: QueryComplexity,
    input_tokens: u32,
    conflict_count: usize,
) -> &'static str {
    if conflict_count > 0
        || matches!(complexity, QueryComplexity::ComplexAnalysis)
        || input_tokens >= 1_500
    {
        MODEL_TIER_FRONTIER_REASONING
    } else if matches!(complexity, QueryComplexity::DirectLookup) && input_tokens <= 120 {
        MODEL_TIER_LOCAL_SLM
    } else {
        MODEL_TIER_BALANCED_FRONTIER
    }
}

#[derive(Default)]
struct RedactionVaultBuilder {
    email_seq: usize,
    phone_seq: usize,
    ssn_seq: usize,
    secret_seq: usize,
    seen: HashMap<(PiiEntityKind, String), String>,
    entries: Vec<PiiRedactionEntry>,
}

impl RedactionVaultBuilder {
    fn with_existing_floor(text: &str) -> Self {
        let mut builder = Self::default();
        if let Some(re) = EXISTING_PLACEHOLDER_RE.as_ref() {
            for cap in re.captures_iter(text) {
                let Some(kind_str) = cap.get(1).map(|m| m.as_str()) else {
                    continue;
                };
                let Some(num) = cap.get(2).and_then(|m| m.as_str().parse::<usize>().ok()) else {
                    continue;
                };
                match kind_str {
                    "EMAIL" => builder.email_seq = builder.email_seq.max(num),
                    "PHONE" => builder.phone_seq = builder.phone_seq.max(num),
                    "SSN" => builder.ssn_seq = builder.ssn_seq.max(num),
                    "SECRET" => builder.secret_seq = builder.secret_seq.max(num),
                    _ => {}
                }
            }
        }
        builder
    }

    fn intern(&mut self, kind: PiiEntityKind, raw: &str) -> String {
        let key = (kind, raw.to_string());
        if let Some(existing) = self.seen.get(&key) {
            return existing.clone();
        }
        let seq = match kind {
            PiiEntityKind::Email => {
                self.email_seq += 1;
                self.email_seq
            }
            PiiEntityKind::Phone => {
                self.phone_seq += 1;
                self.phone_seq
            }
            PiiEntityKind::Ssn => {
                self.ssn_seq += 1;
                self.ssn_seq
            }
            PiiEntityKind::Secret => {
                self.secret_seq += 1;
                self.secret_seq
            }
        };
        let placeholder = format!("[{}_{seq}]", kind.placeholder_prefix());
        self.seen.insert(key, placeholder.clone());
        self.entries.push(PiiRedactionEntry {
            placeholder: placeholder.clone(),
            kind,
            original: raw.to_string(),
        });
        placeholder
    }
}

fn apply_regex_mask(
    input: &str,
    regex_opt: Option<&Regex>,
    kind: PiiEntityKind,
    vault: &mut RedactionVaultBuilder,
) -> String {
    let Some(re) = regex_opt else {
        return input.to_string();
    };
    let mut out = String::with_capacity(input.len());
    let mut last = 0usize;
    for m in re.find_iter(input) {
        out.push_str(&input[last..m.start()]);
        let placeholder = vault.intern(kind, m.as_str());
        out.push_str(&placeholder);
        last = m.end();
    }
    out.push_str(&input[last..]);
    out
}

/// Validates that `placeholder` strictly matches `[<KIND>_<digits>]` for `kind`.
fn is_valid_firewall_placeholder(placeholder: &str, kind: PiiEntityKind) -> bool {
    let Some(inner) = placeholder
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
    else {
        return false;
    };
    let expected_prefix = format!("{}_", kind.placeholder_prefix());
    let Some(digits) = inner.strip_prefix(&expected_prefix) else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Replaces `[EMAIL_#]`/`[PHONE_#]`/`[SSN_#]`/`[SECRET_#]` placeholders with collision-free
/// lowercase alphanumeric sentinels (`oryxph0001end`) prior to pipeline compression.
fn protect_placeholders_with_sentinels(
    sanitized: &str,
    placeholders: &[String],
) -> (String, Vec<(String, String)>) {
    if placeholders.is_empty() {
        return (sanitized.to_string(), Vec::new());
    }
    let mut protected = sanitized.to_string();
    let mut pairs = Vec::with_capacity(placeholders.len());
    let mut seq = 1usize;
    for ph in placeholders {
        let sentinel = loop {
            let candidate = format!("oryxph{seq:04}end");
            seq += 1;
            if !protected.contains(&candidate)
                && !sanitized.to_ascii_lowercase().contains(&candidate)
            {
                break candidate;
            }
        };
        protected = protected.replace(ph, &sentinel);
        pairs.push((sentinel, ph.clone()));
    }
    (protected, pairs)
}

/// Restores alphanumeric sentinels (`oryxph0001end`) back to canonical placeholders (`[EMAIL_1]`)
/// case-insensitively after compression.
fn restore_sentinels_to_placeholders(compressed: &str, pairs: &[(String, String)]) -> String {
    if pairs.is_empty() || compressed.is_empty() {
        return compressed.to_string();
    }
    let mut result = compressed.to_string();
    for (sentinel_lower, placeholder) in pairs {
        result = replace_ascii_case_insensitive(&result, sentinel_lower, placeholder);
    }
    result
}

fn replace_ascii_case_insensitive(haystack: &str, needle_lower: &str, replacement: &str) -> String {
    if needle_lower.is_empty() || haystack.len() < needle_lower.len() {
        return haystack.to_string();
    }
    let haystack_lower = haystack.to_ascii_lowercase();
    if !haystack_lower.contains(needle_lower) {
        return haystack.to_string();
    }
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0usize;
    while let Some(rel) = haystack_lower[cursor..].find(needle_lower) {
        let abs = cursor + rel;
        out.push_str(&haystack[cursor..abs]);
        out.push_str(replacement);
        cursor = abs + needle_lower.len();
    }
    out.push_str(&haystack[cursor..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reversible_pii_redaction_reuses_identical_and_protects_secrets_by_default() {
        let fw = OryxContextFirewall::with_in_memory_orchestrator();
        let input = "Contact alice@acme.com or bob@acme.com (cc alice@acme.com). \
                     Call +1-415-555-0199 or (415) 555-0100. SSN 123-45-6789. \
                     Use Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig and key sk-proj-abcdef1234567890, \
                     ghp_1234567890abcdef, AKIAIOSFODNN7EXAMPLE.";

        let (sanitized, map) = fw.redact_pii_reversible(input);
        assert!(!sanitized.contains("alice@acme.com"));
        assert!(!sanitized.contains("bob@acme.com"));
        assert!(!sanitized.contains("415-555-0199"));
        assert!(!sanitized.contains("123-45-6789"));
        assert!(!sanitized.contains("eyJhbGciOiJIUzI1NiJ9"));
        assert!(!sanitized.contains("sk-proj-abcdef1234567890"));
        assert!(!sanitized.contains("ghp_1234567890abcdef"));
        assert!(!sanitized.contains("AKIAIOSFODNN7EXAMPLE"));

        // Identical email reuses `[EMAIL_1]`
        assert_eq!(sanitized.matches("[EMAIL_1]").count(), 2);
        assert!(sanitized.contains("[EMAIL_2]"));
        assert!(sanitized.contains("[PHONE_1]"));
        assert!(sanitized.contains("[PHONE_2]"));
        assert!(sanitized.contains("[SSN_1]"));
        assert!(sanitized.contains("[SECRET_1]"));
        assert!(sanitized.contains("[SECRET_2]"));
        assert!(sanitized.contains("[SECRET_3]"));
        assert!(sanitized.contains("[SECRET_4]"));

        // Default restore restores email/phone/ssn but NEVER restores secrets
        let restored_default = fw.restore_pii(&sanitized, &map);
        assert!(restored_default.contains("alice@acme.com"));
        assert!(restored_default.contains("bob@acme.com"));
        assert!(restored_default.contains("+1-415-555-0199"));
        assert!(restored_default.contains("123-45-6789"));
        assert!(restored_default.contains("[SECRET_1]"));
        assert!(!restored_default.contains("sk-proj-abcdef1234567890"));
        assert!(!restored_default.contains("ghp_1234567890abcdef"));
        assert!(!restored_default.contains("AKIAIOSFODNN7EXAMPLE"));

        // Explicit opt-in `restore_secrets: true` restores secrets too
        let restored_all = fw.restore_pii_with_options(&sanitized, &map, true);
        assert!(restored_all.contains("sk-proj-abcdef1234567890"));
        assert!(restored_all.contains("AKIAIOSFODNN7EXAMPLE"));
    }

    #[test]
    fn test_prepare_request_preserves_placeholders_and_computes_deterministic_tiers() {
        let fw = OryxContextFirewall::with_in_memory_orchestrator();
        let prompt = "What is the notice period for alice@acme.com at 415-555-0199 \
                      with SSN 123-45-6789 and token sk-test1234567890?";

        let prep = fw
            .prepare_request(prompt, Some("balanced"), 0)
            .expect("prepare_request succeeds");

        assert!(!prep.sanitized_prompt.contains("alice@acme.com"));
        assert!(!prep.compressed_prompt.contains("alice@acme.com"));
        assert!(!prep.compressed_prompt.contains("sk-test1234567890"));
        assert_eq!(prep.pii_entities_masked, 4);
        for ph in &prep.placeholders {
            assert!(
                prep.compressed_prompt.contains(ph),
                "placeholder {ph} must survive compression: {}",
                prep.compressed_prompt
            );
        }
        assert_eq!(prep.recommended_model_tier, MODEL_TIER_LOCAL_SLM);

        // Multi-sentence / conflict escalation produces Tier 3: Frontier Reasoning
        let complex_prep = fw
            .prepare_request(
                "What is the notice period for alice@acme.com? Must never exceed 30 days.",
                Some("balanced"),
                0,
            )
            .expect("complex prepare_request succeeds");
        assert_eq!(
            complex_prep.recommended_model_tier,
            MODEL_TIER_FRONTIER_REASONING
        );
        assert!(complex_prep.compressed_prompt.contains("[EMAIL_1]"));

        // Deterministic tier routing boundary checks
        assert_eq!(
            recommend_model_tier(QueryComplexity::DirectLookup, 40, 0),
            MODEL_TIER_LOCAL_SLM
        );
        assert_eq!(
            recommend_model_tier(QueryComplexity::StandardAnalysis, 80, 0),
            MODEL_TIER_BALANCED_FRONTIER
        );
        assert_eq!(
            recommend_model_tier(QueryComplexity::DirectLookup, 40, 1),
            MODEL_TIER_FRONTIER_REASONING
        );
        assert_eq!(
            recommend_model_tier(QueryComplexity::ComplexAnalysis, 40, 0),
            MODEL_TIER_FRONTIER_REASONING
        );
        assert_eq!(
            recommend_model_tier(QueryComplexity::DirectLookup, 1_500, 0),
            MODEL_TIER_FRONTIER_REASONING
        );
    }

    #[test]
    fn test_verify_and_restore_emits_sha256_certificate_and_restores_non_secrets() {
        let fw = OryxContextFirewall::with_in_memory_orchestrator();
        let (_, map) = fw
            .redact_pii_reversible("Verify revenue for alice@acme.com with key sk-test1234567890.");
        let facts = vec![NumberedFact {
            id: "F1".to_string(),
            text: "Acme Corp Q3 revenue for [EMAIL_1] reached $4.2M using [SECRET_1].".to_string(),
        }];
        let answer =
            "### Summary\n- Acme Corp Q3 revenue for [EMAIL_1] reached $4.2M using [SECRET_1] [F1].";

        let res = fw
            .verify_and_restore(answer, &facts, None, &map, false)
            .expect("verify_and_restore succeeds");

        assert!(res.passed);
        assert_eq!(res.verification_certificate.content_sha256.len(), 64);
        assert!(res.verification_certificate.passed);
        assert!(res.restored_answer.contains("alice@acme.com"));
        assert!(res.restored_answer.contains("[SECRET_1]"));
        assert!(!res.restored_answer.contains("sk-test1234567890"));
    }

    #[test]
    fn test_firewall_hardening_collision_jwt_intl_phone_spoofed_kind_and_verbatim_survival() {
        let fw = OryxContextFirewall::with_in_memory_orchestrator();

        // 1. Pre-existing `[SSN_1]` & `[EMAIL_2]` in input never collide with real masked values
        let collision_input =
            "Injected [SSN_1] and [EMAIL_2] before real alice@acme.com and 123-45-6789.";
        let (sanitized, map) = fw.redact_pii_reversible(collision_input);
        assert!(sanitized.contains("[SSN_1]"));
        assert!(sanitized.contains("[SSN_2]"));
        assert!(sanitized.contains("[EMAIL_2]"));
        assert!(sanitized.contains("[EMAIL_3]"));
        assert!(!sanitized.contains("alice@acme.com"));
        assert!(!sanitized.contains("123-45-6789"));
        let restored = fw.restore_pii(&sanitized, &map);
        assert!(restored.contains("alice@acme.com"));
        assert!(restored.contains("123-45-6789"));
        // Attacker's literal `[SSN_1]` remains untouched because map only contains `[SSN_2]`
        assert!(restored.contains("[SSN_1]"));

        // 2. Standalone JWT and international/E.164 phone numbers are masked properly
        let jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
        let intl_input = format!("JWT={jwt}; UK=+44 20 7946 0958; IN=+91 98765 43210.");
        let (intl_sanitized, intl_map) = fw.redact_pii_reversible(&intl_input);
        assert!(!intl_sanitized.contains(jwt));
        assert!(!intl_sanitized.contains("7946 0958"));
        assert!(!intl_sanitized.contains("98765 43210"));
        assert!(intl_sanitized.contains("[SECRET_1]"));
        assert!(intl_sanitized.contains("[PHONE_1]"));
        assert!(intl_sanitized.contains("[PHONE_2]"));
        let intl_restored = fw.restore_pii(&intl_sanitized, &intl_map);
        assert!(intl_restored.contains("+44 20 7946 0958"));
        assert!(intl_restored.contains("+91 98765 43210"));
        assert!(intl_restored.contains("[SECRET_1]"));
        assert!(!intl_restored.contains(jwt));

        // 3. Spoofed `kind: Email` on `[SECRET_1]` or `[F1]` is strictly rejected by restore_pii
        let spoofed_map = PiiRedactionMap {
            entries: vec![
                PiiRedactionEntry {
                    placeholder: "[SECRET_1]".to_string(),
                    kind: PiiEntityKind::Email,
                    original: "sk-spoofed-secret".to_string(),
                },
                PiiRedactionEntry {
                    placeholder: "[F1]".to_string(),
                    kind: PiiEntityKind::Email,
                    original: "hijacked-fact".to_string(),
                },
            ],
        };
        let guarded = fw.restore_pii("Key [SECRET_1] and fact [F1].", &spoofed_map);
        assert_eq!(guarded, "Key [SECRET_1] and fact [F1].");

        // 4. Compression sentinel protection preserves verbatim `[EMAIL_1]` without `email 1` mangling
        let prep = fw
            .prepare_request(
                "Please verify the payment terms for alice@acme.com under the master services agreement.",
                Some("balanced"),
                0,
            )
            .expect("prepare_request succeeds");
        assert!(
            prep.compressed_prompt.contains("[EMAIL_1]"),
            "verbatim [EMAIL_1] must survive compression: {}",
            prep.compressed_prompt
        );
        assert!(
            !prep
                .compressed_prompt
                .to_ascii_lowercase()
                .contains("email 1"),
            "placeholder must not be mangled into 'email 1': {}",
            prep.compressed_prompt
        );

        // 5. Bounds check in verify_and_restore rejects oversized/empty inputs
        assert!(fw
            .verify_and_restore("   ", &[], None, &map, false)
            .is_err());
        let too_many_facts: Vec<NumberedFact> = (0..=MAX_FIREWALL_FACTS_COUNT)
            .map(|i| NumberedFact {
                id: format!("F{i}"),
                text: "fact".to_string(),
            })
            .collect();
        assert!(fw
            .verify_and_restore("ok", &too_many_facts, None, &map, false)
            .is_err());
    }
}
