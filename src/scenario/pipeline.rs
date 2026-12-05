//! Deterministic Scenario & Regular pipeline components: parser, schema-driven gap engine,
//! executed-only local tools, `EvidenceBundle` conflict detection, and prompt composition.
//!
//! // ARCH: ARCHITECTURE.md §1.4, §2.1, §5 (GAP-42), §6.6 — Replaces static switch-based gaps,
//! // unexecuted tool stubs, and duplicate prompt wrappers with composable, schema-driven stages.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use super::prompt_builder::{
    classify_query_complexity, DetailLevelOverride, ExecutedToolResult, GapFinding,
    QueryComplexity, ScenarioPromptBuilder, ScenarioPromptInput,
};
use super::registry::{
    GapRuleApplicability, GapRuleSpec, GapSeverity, ScenarioDomainConfig, ScenarioStyleConfig,
};
use crate::npae::aggressive::rag_context::DerivedFact;
use crate::npae::aggressive::structurer::{
    EvidenceBundle, EvidenceConflict, PromptBudget, Provenance,
};
use crate::npae::grounding::verifier::{sanitize_untrusted_fact, NumberedFact};
use crate::rag::types::{SourceReliability, VerificationStatus};
use crate::types::RagChunk;
use crate::utils::security::OryxSecuritySanitizer;
use crate::utils::text::OryxTextMatcher;

/// Structured RAG evidence card item aligned 1-to-1 with `[F1]..[Fn]` grounding facts.
///
/// // ARCH: ARCHITECTURE.md §2.1 & §6.6 — Supports the Interactive RAG Evidence Card Picker &
/// // Live Prompt Builder without mutating canonical `output_text`, `citations`, or `grounding_facts`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ScenarioEvidenceItem {
    /// Fact identifier without brackets (e.g. `"F1"`).
    pub id: String,
    /// Sanitized source filename or fallback document label.
    pub filename: String,
    /// 1-based page number inside the source document.
    pub page_number: u32,
    /// Active section heading detected for this passage, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section_title: Option<String>,
    /// Normalized similarity/relevance score in `[0.0, 1.0]`.
    pub score: f32,
    /// Relevance tier derived from `score`: `"high"` (`>= 0.70`), `"medium"` (`>= 0.45`), or `"low"`.
    pub relevance_tier: String,
    /// Clean normalized passage text.
    pub text: String,
    /// Exact `OryxSecuritySanitizer`-escaped `<chunk id="F#" ...>...</chunk>` XML block.
    pub xml_chunk: String,
    /// Anonymous `OryxSecuritySanitizer`-escaped `<chunk id="F#">\n    <content>\n...\n    </content>\n  </chunk>`
    /// XML block omitting `source`, `page`, `section`, `reliability`, and `verification` attributes.
    pub xml_chunk_anonymous: String,
    /// Estimated BPE token count computed via [`crate::utils::tokens::estimate_tokens`].
    pub token_estimate: u32,
    /// Other `[F#]` fact identifiers that contradict this item.
    #[serde(default)]
    pub conflict_ids: Vec<String>,
}

/// Decomposed prompt contract sections surfaced for the Live Prompt Builder UI.
///
/// // ARCH: ARCHITECTURE.md §1.4 & §6.6 — Exposes modular directive, schema, objective, and
/// // continuation sections alongside `output_text` for deterministic client-side inspection.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScenarioPromptSections {
    /// `# SYSTEM PROMPT` / directive and grounding rules block.
    pub system_rules: String,
    /// `# RESPONSE SCHEMA` / output contract block (empty string if none).
    pub output_format: String,
    /// `# OBJECTIVE` / user question block.
    pub objective: String,
    /// Prior-turn continuation context, if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior_context: Option<String>,
    /// Execution mode tag (`"scenario"` or `"regular"`).
    pub mode_tag: String,
}

/// Unified response contract returned by Scenario and Regular Ask RAG pipelines.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioResponse {
    /// Execution mode (`"Scenario"` or `"Regular"`).
    pub mode: String,
    /// Selected domain key (Scenario) or style key (Regular).
    pub selection: String,
    /// Rendered System + User prompt contract (or `"Not found in the internal knowledge base"`).
    pub output_text: String,
    /// Provenance-rich citation strings (`[F1]: ...`).
    pub citations: Vec<String>,
    /// Namespaces searched during retrieval.
    pub searched_namespaces: Vec<String>,
    /// Exclusive data source badge (`internal knowledge base` vs `own local folder only`).
    pub source_badge: String,
    /// `true` when zero relevant chunks were retrieved.
    pub is_empty_knowledge: bool,
    /// Non-fatal operational warnings (e.g., web search refusal).
    pub warnings: Vec<String>,
    /// Unified `[F1]..[Fn]` grounding facts aligned 1-to-1 with rendered `<chunk>` IDs.
    #[serde(default)]
    pub grounding_facts: Vec<NumberedFact>,
    /// Resolved adaptive complexity tier (`"direct_lookup"`, `"standard_analysis"`, `"complex_analysis"`).
    #[serde(default)]
    pub complexity_tier: String,
    /// Deterministic numeric/metric contradictions detected across retrieved chunks.
    #[serde(default)]
    pub conflicts: Vec<String>,
    /// Stable `PromptStateLedger` identifier for multi-turn scenario follow-ups.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ledger_id: Option<String>,
    /// 1-based turn counter within the active scenario continuation ledger.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuation_turn: Option<u32>,
    /// Recommended execution model tier for orchestrator routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_model_tier: Option<String>,
    /// Selection rationale explaining the recommended model tier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_tier_rationale: Option<String>,
    /// Deterministically executed local tool outputs separated from `output_text`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub executed_tools: Vec<ExecutedToolResult>,
    /// Domain-specific compliance disclaimer separated from `output_text`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disclaimer: Option<String>,
    /// Structured evidence card items aligned 1-to-1 with `grounding_facts`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence_items: Vec<ScenarioEvidenceItem>,
    /// Decomposed prompt sections for the Live Prompt Builder UI.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_sections: Option<ScenarioPromptSections>,
}

/// Deterministic query token analyzer for Scenario intake.
#[derive(Debug, Clone, Copy, Default)]
pub struct ScenarioParser;

impl ScenarioParser {
    /// Extracts salient intent tokens and produces a compact parser summary string.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn parse(input: &str, domain: &ScenarioDomainConfig) -> String {
        let clean_tokens: Vec<&str> = input
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| s.len() > 1)
            .collect();
        let token_count = clean_tokens.len();

        let mut key_terms = Vec::new();
        for t in &clean_tokens {
            if t.len() >= 4
                && !matches!(
                    t.to_lowercase().as_str(),
                    "this"
                        | "that"
                        | "with"
                        | "from"
                        | "they"
                        | "been"
                        | "have"
                        | "what"
                        | "which"
                        | "when"
                        | "where"
                        | "how"
                        | "who"
                        | "whom"
                        | "than"
                        | "then"
                        | "these"
                        | "those"
                        | "each"
                        | "every"
                        | "some"
                        | "such"
                        | "only"
                        | "into"
                        | "over"
                        | "after"
                        | "also"
                        | "would"
                        | "could"
                        | "should"
                        | "about"
                        | "there"
                        | "their"
                        | "please"
                )
            {
                key_terms.push(*t);
            }
        }
        key_terms.dedup();
        let sample = if key_terms.is_empty() {
            String::new()
        } else {
            format!(
                "; focus tokens: [{}]",
                key_terms
                    .iter()
                    .take(4)
                    .copied()
                    .collect::<Vec<&str>>()
                    .join(", ")
            )
        };

        format!(
            "[Scenario_Parser:{}] Extracted intent and structured inputs for domain '{}' ({token_count} tokens{sample})",
            domain.parser, domain.key
        )
    }
}

/// Schema-driven contextual completeness and parameter gap evaluator.
#[derive(Debug, Clone, Copy, Default)]
pub struct ScenarioGapCheck;

impl ScenarioGapCheck {
    /// Evaluates schema-driven `gap_rule_specs` from `domain` using whole-word/phrase boundary
    /// matching, applicability gating (`ExcludeOnLookup`, `WhenTriggersPresent`), geography
    /// satisfaction, and retrieved-context satisfaction.
    ///
    /// Falls back to synthesized specs from `domain.gap_check_rules` when `gap_rule_specs` is empty.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn evaluate_contextual(
        input: &str,
        domain: &ScenarioDomainConfig,
        geography: Option<&str>,
        chunks: &[RagChunk],
        complexity: QueryComplexity,
    ) -> (bool, Vec<GapFinding>) {
        let synthesized;
        let specs: &[GapRuleSpec] = if domain.gap_rule_specs.is_empty() {
            synthesized = synthesize_legacy_gap_specs(&domain.gap_check_rules);
            &synthesized
        } else {
            &domain.gap_rule_specs
        };

        let input_lower = input.to_ascii_lowercase();
        let input_word_count = input_lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .count();
        let has_geography = geography.is_some_and(|g| !g.trim().is_empty());
        let chunk_lowers: Vec<String> = chunks
            .iter()
            .map(|c| c.content.to_ascii_lowercase())
            .collect();

        let mut findings = Vec::new();

        for spec in specs {
            match spec.applicability {
                GapRuleApplicability::ExcludeOnLookup
                    if complexity == QueryComplexity::DirectLookup =>
                {
                    continue;
                }
                GapRuleApplicability::WhenTriggersPresent => {
                    let triggered = spec.trigger_terms.iter().any(|term| {
                        OryxTextMatcher::contains_whole_word_or_phrase(
                            &input_lower,
                            &term.to_ascii_lowercase(),
                        )
                    });
                    if !triggered {
                        continue;
                    }
                }
                GapRuleApplicability::Always | GapRuleApplicability::ExcludeOnLookup => {}
            }

            if spec.satisfied_by_geography && has_geography {
                continue;
            }

            if let Some(min_words) = spec.min_words {
                let context_satisfies_min = spec.satisfied_by_context && !chunks.is_empty();
                if min_words > 0 && input_word_count < min_words && !context_satisfies_min {
                    findings.push(GapFinding {
                        rule_id: spec.id.clone(),
                        message: format!(
                            "{} ({input_word_count} words < {min_words} min)",
                            spec.description
                        ),
                        severity: spec.severity,
                    });
                    continue;
                }
            }

            if !spec.satisfaction_terms.is_empty() {
                let satisfied_in_query = spec.satisfaction_terms.iter().any(|term| {
                    OryxTextMatcher::contains_whole_word_or_phrase(
                        &input_lower,
                        &term.to_ascii_lowercase(),
                    )
                });
                let satisfied_in_chunks = spec.satisfied_by_context
                    && chunk_lowers.iter().any(|cl| {
                        spec.satisfaction_terms.iter().any(|term| {
                            OryxTextMatcher::contains_whole_word_or_phrase(
                                cl,
                                &term.to_ascii_lowercase(),
                            )
                        })
                    });
                if !satisfied_in_query && !satisfied_in_chunks {
                    findings.push(GapFinding {
                        rule_id: spec.id.clone(),
                        message: spec.description.clone(),
                        severity: spec.severity,
                    });
                }
            }
        }

        (findings.is_empty(), findings)
    }

    /// Backward-compatible gap check wrapper evaluating `domain` rules with `StandardAnalysis`
    /// complexity and no geography/context chunks.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn evaluate(input: &str, domain: &ScenarioDomainConfig) -> (bool, Vec<String>) {
        let (ok, findings) =
            Self::evaluate_contextual(input, domain, None, &[], QueryComplexity::StandardAnalysis);
        let formatted = findings
            .into_iter()
            .map(|f| format!("Rule '{}': {}", f.rule_id, f.message))
            .collect();
        (ok, formatted)
    }
}

fn synthesize_legacy_gap_specs(rule_ids: &[String]) -> Vec<GapRuleSpec> {
    rule_ids
        .iter()
        .map(|id| match id.as_str() {
            "clause_completeness" => GapRuleSpec {
                id: id.clone(),
                description: "Query may lack factual detail for complete clause analysis".into(),
                applicability: GapRuleApplicability::ExcludeOnLookup,
                trigger_terms: vec![],
                satisfaction_terms: vec![],
                satisfied_by_geography: false,
                satisfied_by_context: true,
                severity: GapSeverity::Low,
                min_words: Some(6),
            },
            "jurisdiction_check" => GapRuleSpec {
                id: id.clone(),
                description: "Jurisdiction or governing territory not specified".into(),
                applicability: GapRuleApplicability::ExcludeOnLookup,
                trigger_terms: vec![],
                satisfaction_terms: vec![
                    "jurisdiction".into(),
                    "governing law".into(),
                    "state".into(),
                    "federal".into(),
                    "statute".into(),
                    "act".into(),
                    "code".into(),
                    "court".into(),
                    "india".into(),
                    "us".into(),
                    "uk".into(),
                    "eu".into(),
                    "california".into(),
                    "delaware".into(),
                    "england".into(),
                    "delhi".into(),
                    "kerala".into(),
                    "tamil nadu".into(),
                    "andhra".into(),
                    "telangana".into(),
                    "karnataka".into(),
                    "maharashtra".into(),
                ],
                satisfied_by_geography: true,
                satisfied_by_context: true,
                severity: GapSeverity::Medium,
                min_words: None,
            },
            "liability_cap" => GapRuleSpec {
                id: id.clone(),
                description: "Financial bounds or liability cap parameters not specified".into(),
                applicability: GapRuleApplicability::WhenTriggersPresent,
                trigger_terms: vec![
                    "contract".into(),
                    "agreement".into(),
                    "indemnity".into(),
                    "indemnification".into(),
                    "liability".into(),
                    "damages".into(),
                    "cap".into(),
                ],
                satisfaction_terms: vec![
                    "liability cap".into(),
                    "cap".into(),
                    "limit".into(),
                    "maximum".into(),
                    "damages".into(),
                    "usd".into(),
                    "inr".into(),
                    "rs".into(),
                    "penalty".into(),
                    "consideration".into(),
                ],
                satisfied_by_geography: false,
                satisfied_by_context: true,
                severity: GapSeverity::Medium,
                min_words: None,
            },
            _ => GapRuleSpec {
                id: id.clone(),
                description: format!("Required scenario parameter '{id}' may be incomplete"),
                applicability: GapRuleApplicability::Always,
                trigger_terms: vec![],
                satisfaction_terms: vec![],
                satisfied_by_geography: false,
                satisfied_by_context: true,
                severity: GapSeverity::Low,
                min_words: Some(1),
            },
        })
        .collect()
}

/// Trait implemented by deterministic offline tools registered in [`ScenarioToolRouter`].
pub trait ScenarioToolExecutor: Send + Sync {
    /// Canonical tool identifier emitted in [`ExecutedToolResult::tool_name`].
    fn name(&self) -> &'static str;

    /// Executes the tool deterministically against retrieved `chunks`, returning `None` when no
    /// concrete findings are produced (so unapplicable tools never pollute prompts).
    fn execute(
        &self,
        domain: &ScenarioDomainConfig,
        query: &str,
        chunks: &[RagChunk],
    ) -> Option<String>;
}

/// Deterministic source, page, section, and provenance indexer over retrieved chunks.
#[derive(Debug, Clone, Copy, Default)]
pub struct CitationIndexerTool;

impl ScenarioToolExecutor for CitationIndexerTool {
    fn name(&self) -> &'static str {
        "internal_citation_indexer"
    }

    fn execute(
        &self,
        _domain: &ScenarioDomainConfig,
        _query: &str,
        chunks: &[RagChunk],
    ) -> Option<String> {
        if chunks.is_empty() {
            return None;
        }

        let mut pages_by_source: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut sections: Vec<String> = Vec::new();
        let mut seen_sections: HashSet<String> = HashSet::new();
        let mut primary_count = 0usize;
        let mut secondary_count = 0usize;
        let mut verified_count = 0usize;
        let mut pending_count = 0usize;

        for (idx, chunk) in chunks.iter().enumerate() {
            let meta = chunk.metadata.as_ref();
            let src = meta
                .map(|m| m.source_file.trim())
                .filter(|s| !s.is_empty())
                .map_or_else(|| format!("Doc-{}", idx + 1), str::to_string);
            let page = meta.and_then(|m| m.page_number).unwrap_or(1);
            pages_by_source.entry(src).or_default().push(page);

            if let Some(sec) = meta
                .and_then(|m| m.section_title.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if seen_sections.insert(sec.to_ascii_lowercase()) && sections.len() < 4 {
                    sections.push(sec.to_string());
                }
            }
            if let Some(rel) = meta.and_then(|m| m.source_reliability) {
                match rel {
                    SourceReliability::Primary => primary_count += 1,
                    SourceReliability::Secondary => secondary_count += 1,
                    SourceReliability::Unverified => {}
                }
            }
            if let Some(ver) = meta.and_then(|m| m.verification_status) {
                match ver {
                    VerificationStatus::Verified => verified_count += 1,
                    VerificationStatus::PendingVerification => pending_count += 1,
                    VerificationStatus::Unverified => {}
                }
            }
        }

        let source_summaries: Vec<String> = pages_by_source
            .into_iter()
            .map(|(src, mut pages)| {
                pages.sort_unstable();
                pages.dedup();
                match (pages.first(), pages.last()) {
                    (Some(&first), Some(&last)) if first == last => format!("{src} (p.{first})"),
                    (Some(&first), Some(&last)) => format!("{src} (p.{first}-{last})"),
                    _ => src,
                }
            })
            .collect();

        let mut parts = vec![format!("Sources: {}", source_summaries.join(", "))];
        if !sections.is_empty() {
            parts.push(format!("Sections: [{}]", sections.join("; ")));
        }
        let mut prov_parts = Vec::new();
        if primary_count > 0 {
            prov_parts.push(format!("{primary_count} primary"));
        }
        if secondary_count > 0 {
            prov_parts.push(format!("{secondary_count} secondary"));
        }
        if verified_count > 0 {
            prov_parts.push(format!("{verified_count} verified"));
        }
        if pending_count > 0 {
            prov_parts.push(format!("{pending_count} pending_verification"));
        }
        if !prov_parts.is_empty() {
            parts.push(format!("Provenance: {}", prov_parts.join(", ")));
        }

        Some(parts.join(" | "))
    }
}

/// Deterministic quantitative metric, currency, percentage, and duration extractor over chunks.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetricExtractorTool;

impl ScenarioToolExecutor for MetricExtractorTool {
    fn name(&self) -> &'static str {
        "internal_metric_extractor"
    }

    fn execute(
        &self,
        _domain: &ScenarioDomainConfig,
        _query: &str,
        chunks: &[RagChunk],
    ) -> Option<String> {
        if chunks.is_empty() {
            return None;
        }

        let mut highlights: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        for chunk in chunks {
            let tokens: Vec<&str> = chunk.content.split_whitespace().collect();
            for (idx, raw_tok) in tokens.iter().enumerate() {
                let tok = raw_tok.trim_matches(|c: char| {
                    matches!(c, ',' | ';' | ':' | '(' | ')' | '[' | ']' | '"' | '\'')
                });
                let tok_clean = tok.trim_end_matches('.');
                if tok_clean.is_empty() {
                    continue;
                }

                let mut candidate: Option<String> = None;

                // Currency tokens prefixed with symbol (`$4.2M`, `₹50,000`, `€100`, `£25k`) or percentages
                let is_symbol_currency = (tok_clean.starts_with('$')
                    || tok_clean.starts_with('₹')
                    || tok_clean.starts_with('€')
                    || tok_clean.starts_with('£'))
                    && tok_clean.chars().any(|c| c.is_ascii_digit());
                let is_pct =
                    tok_clean.ends_with('%') && tok_clean.chars().any(|c| c.is_ascii_digit());
                if is_symbol_currency || is_pct {
                    candidate = Some(tok_clean.to_string());
                } else if (tok_clean.eq_ignore_ascii_case("rs")
                    || tok_clean.eq_ignore_ascii_case("rs.")
                    || tok_clean.eq_ignore_ascii_case("inr")
                    || tok_clean.eq_ignore_ascii_case("usd"))
                    && tokens
                        .get(idx + 1)
                        .is_some_and(|next| next.chars().any(|c| c.is_ascii_digit()))
                {
                    let next = tokens[idx + 1].trim_matches(|c: char| {
                        matches!(c, ',' | ';' | ':' | '(' | ')' | '[' | ']' | '.')
                    });
                    candidate = Some(format!("{tok_clean} {next}"));
                } else if tok_clean.chars().all(|c| c.is_ascii_digit() || c == '.')
                    && tok_clean.chars().any(|c| c.is_ascii_digit())
                {
                    if let Some(next_raw) = tokens.get(idx + 1) {
                        let next_clean = next_raw
                            .trim_matches(|c: char| !c.is_alphanumeric())
                            .to_ascii_lowercase();
                        if matches!(
                            next_clean.as_str(),
                            "day"
                                | "days"
                                | "month"
                                | "months"
                                | "year"
                                | "years"
                                | "week"
                                | "weeks"
                                | "hour"
                                | "hours"
                        ) {
                            candidate = Some(format!("{tok_clean} {next_clean}"));
                        }
                    }
                }

                if let Some(item) = candidate {
                    let key = item.to_ascii_lowercase();
                    if seen.insert(key) {
                        highlights.push(item);
                        if highlights.len() >= 8 {
                            return Some(format!(
                                "Extracted bounds/metrics: {}",
                                highlights.join(", ")
                            ));
                        }
                    }
                }
            }
        }

        if highlights.is_empty() {
            None
        } else {
            Some(format!(
                "Extracted bounds/metrics: {}",
                highlights.join(", ")
            ))
        }
    }
}

/// Deterministic offline tool router executing allowlisted executors against retrieved evidence.
#[derive(Debug, Clone, Copy, Default)]
pub struct ScenarioToolRouter;

impl ScenarioToolRouter {
    /// Executes all allowlisted deterministic tools mapped to real [`ScenarioToolExecutor`]s,
    /// deduplicating aliases and omitting tools that have no applicable findings.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn execute_registered_tools(
        domain: &ScenarioDomainConfig,
        query: &str,
        chunks: &[RagChunk],
    ) -> Vec<ExecutedToolResult> {
        let citation_tool = CitationIndexerTool;
        let metric_tool = MetricExtractorTool;
        let mut executed_names: HashSet<&'static str> = HashSet::new();
        let mut results = Vec::new();

        for tool_id in &domain.tool_allowlist {
            let executor: Option<&dyn ScenarioToolExecutor> = match tool_id.as_str() {
                "internal_citation_indexer"
                | "internal_statute_lookup"
                | "internal_clause_indexer" => Some(&citation_tool),
                "internal_metric_extractor"
                | "internal_metrics_lookup"
                | "internal_ledger_lookup" => Some(&metric_tool),
                _ => None,
            };

            if let Some(exec) = executor {
                if !executed_names.insert(exec.name()) {
                    continue;
                }
                if let Some(summary) = exec.execute(domain, query, chunks) {
                    results.push(ExecutedToolResult {
                        tool_name: exec.name().to_string(),
                        summary,
                    });
                }
            }
        }

        results
    }

    /// Backward-compatible wrapper returning formatted summaries for executed tools (empty when no
    /// chunks or findings exist — never emits `"not executed"` noise).
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn execute_tools(domain: &ScenarioDomainConfig, query: &str) -> Vec<String> {
        Self::execute_registered_tools(domain, query, &[])
            .into_iter()
            .map(|r| format!("[{}]: {}", r.tool_name, r.summary))
            .collect()
    }
}

/// Post-composition citation invariant validator.
#[derive(Debug, Clone, Copy, Default)]
pub struct ScenarioOutputValidator;

impl ScenarioOutputValidator {
    /// Verifies that non-empty scenario responses carry at least one internal citation unless the
    /// canonical `"Not found in the internal knowledge base"` response was returned.
    ///
    /// # Errors
    /// Returns `Err` if a non-empty response has zero citations.
    ///
    /// # Panics
    /// Never.
    pub fn validate(output: &str, citations: &[String], is_empty: bool) -> Result<(), String> {
        if !is_empty
            && citations.is_empty()
            && !output.contains("Not found in the internal knowledge base")
        {
            return Err(
                "Scenario_Output_Validator error: Answer missing mandatory internal citations."
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// Runs deterministic `EvidenceBundle` numeric/date contradiction detection across the active
/// evidence pool with `[F1]..[Fn]` IDs aligned to [`ScenarioPromptBuilder`].
///
/// # Panics
/// Never.
#[must_use]
pub fn detect_scenario_conflicts(
    rag_chunks: &[RagChunk],
    derived_facts: Option<&[DerivedFact]>,
) -> Vec<EvidenceConflict> {
    let mut bundle = EvidenceBundle::new();
    let mut id_map: HashMap<String, String> = HashMap::new();

    if let Some(facts) = derived_facts {
        if !facts.is_empty() {
            for (idx, fact) in facts.iter().enumerate() {
                let trimmed = fact.text.trim().trim_end_matches('.');
                let fact_id = format!("F{}", idx + 1);
                let score =
                    (0.95 - (f32::from(u16::try_from(idx).unwrap_or(u16::MAX)) * 0.01)).max(0.10);
                if bundle.push_fact(
                    trimmed,
                    Provenance::RagDocument {
                        source_file: fact.source_file.clone(),
                        page_number: fact.page_number,
                        score,
                    },
                    score,
                ) {
                    id_map
                        .entry(sanitize_untrusted_fact(trimmed))
                        .or_insert(fact_id);
                }
            }
            return bundle
                .pack_aligned(
                    &PromptBudget {
                        max_evidence_tokens: 2400,
                        max_items: 24,
                    },
                    &id_map,
                )
                .conflicts;
        }
    }

    for (idx, chunk) in rag_chunks.iter().enumerate() {
        let trimmed = chunk.content.trim().trim_end_matches('.');
        let fact_id = format!("F{}", idx + 1);
        let meta = chunk.metadata.as_ref();
        let src = meta.map(|m| m.source_file.clone()).unwrap_or_default();
        let page = meta.and_then(|m| m.page_number);
        let score = meta.and_then(|m| m.similarity_score).unwrap_or_else(|| {
            (0.95 - (f32::from(u16::try_from(idx).unwrap_or(u16::MAX)) * 0.01)).max(0.10)
        });

        if bundle.push_fact(
            trimmed,
            Provenance::RagDocument {
                source_file: src,
                page_number: page,
                score,
            },
            score,
        ) {
            id_map
                .entry(sanitize_untrusted_fact(trimmed))
                .or_insert(fact_id);
        }
    }

    bundle
        .pack_aligned(
            &PromptBudget {
                max_evidence_tokens: 2400,
                max_items: 24,
            },
            &id_map,
        )
        .conflicts
}

/// Composes final Scenario prompt outputs using [`ScenarioPromptBuilder`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ScenarioOutputComposer;

impl ScenarioOutputComposer {
    /// Composes a deduplicated, complexity-adaptive [`ScenarioResponse`] from a complete
    /// [`ScenarioPromptInput`].
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn compose_scenario_result_v2(
        input: &ScenarioPromptInput<'_>,
        searched_namespace: String,
        warnings: Vec<String>,
    ) -> ScenarioResponse {
        let searched_ns = vec![searched_namespace];

        if input.rag_chunks.is_empty() && !input.exclude_evidence {
            let not_found_text = format!(
                "Not found in the internal knowledge base\n\nSearched namespaces: {}",
                searched_ns.join(", ")
            );
            let mut all_warnings = warnings;
            if all_warnings.is_empty() {
                all_warnings.push(
                    "Retrieval returned 0 relevant documents in target domain namespace."
                        .to_string(),
                );
            }
            return ScenarioResponse {
                mode: "Scenario".to_string(),
                selection: input.domain.key.clone(),
                output_text: not_found_text,
                citations: vec![],
                searched_namespaces: searched_ns,
                source_badge: "Source: internal knowledge base only".to_string(),
                is_empty_knowledge: true,
                warnings: all_warnings,
                grounding_facts: vec![],
                complexity_tier: input.complexity.as_str().to_string(),
                conflicts: vec![],
                ledger_id: None,
                continuation_turn: None,
                recommended_model_tier: None,
                model_tier_rationale: None,
                executed_tools: vec![],
                disclaimer: None,
                evidence_items: vec![],
                prompt_sections: None,
            };
        }

        let built = ScenarioPromptBuilder::build(input);
        ScenarioResponse {
            mode: "Scenario".to_string(),
            selection: input.domain.key.clone(),
            output_text: built.output_text,
            citations: built.citations,
            searched_namespaces: searched_ns,
            source_badge: "Source: internal knowledge base only".to_string(),
            is_empty_knowledge: false,
            warnings,
            grounding_facts: built.grounding_facts,
            complexity_tier: built.complexity.as_str().to_string(),
            conflicts: built.conflict_strings,
            ledger_id: None,
            continuation_turn: None,
            recommended_model_tier: Some(built.recommended_model_tier),
            model_tier_rationale: Some(built.model_tier_rationale),
            executed_tools: built.executed_tools,
            disclaimer: (!built.disclaimer.is_empty()).then_some(built.disclaimer),
            evidence_items: built.evidence_items,
            prompt_sections: Some(built.prompt_sections),
        }
    }

    /// Backward-compatible Scenario prompt composition entrypoint delegating to
    /// [`Self::compose_scenario_result_v2`].
    ///
    /// # Arguments
    /// - `domain`: Scenario domain configuration containing schema, namespace, and tool rules.
    /// - `rag_chunks`: Verified grounding evidence chunks retrieved from internal knowledge base.
    /// - `parser_summary`: Intent and key token extraction summary.
    /// - `gap_issues`: List of domain completeness warnings.
    /// - `tool_logs`: List of executed tool output strings.
    /// - `searched_namespace`: Namespace that was queried for document retrieval.
    /// - `question`: Original user intake query.
    /// - `geography`: Optional region filter (e.g. `"india"`, `"us"`).
    ///
    /// # Panics
    /// Never.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn compose_scenario_result(
        domain: &ScenarioDomainConfig,
        rag_chunks: &[RagChunk],
        parser_summary: &str,
        gap_issues: &[String],
        tool_logs: &[String],
        searched_namespace: String,
        question: &str,
        geography: Option<&str>,
    ) -> ScenarioResponse {
        // ARCH: §1.4 — deterministic prompt composition across intent and industry verticals.
        let gap_findings: Vec<GapFinding> = gap_issues
            .iter()
            .enumerate()
            .map(|(idx, msg)| GapFinding {
                rule_id: format!("rule_{}", idx + 1),
                message: msg.clone(),
                severity: GapSeverity::Medium,
            })
            .collect();

        let executed_tools: Vec<ExecutedToolResult> = tool_logs
            .iter()
            .filter(|t| !t.to_ascii_lowercase().contains("not executed"))
            .map(|t| {
                if let Some((name, rest)) = t.strip_prefix('[').and_then(|s| s.split_once("]:")) {
                    ExecutedToolResult {
                        tool_name: name.trim().to_string(),
                        summary: rest.trim().to_string(),
                    }
                } else {
                    ExecutedToolResult {
                        tool_name: "internal_tool".to_string(),
                        summary: t.clone(),
                    }
                }
            })
            .collect();

        let complexity = classify_query_complexity(
            question,
            rag_chunks,
            &gap_findings,
            DetailLevelOverride::Auto,
        );
        let conflicts = detect_scenario_conflicts(rag_chunks, None);

        Self::compose_scenario_result_v2(
            &ScenarioPromptInput {
                domain,
                rag_chunks,
                derived_facts: None,
                parser_summary,
                gaps: &gap_findings,
                executed_tools: &executed_tools,
                conflicts: &conflicts,
                aggressive_constraints: &[],
                compressed_objective: None,
                question,
                geography,
                detail_override: DetailLevelOverride::Auto,
                complexity,
                continuation: None,
                hide_sources: false,
                exclude_evidence: false,
            },
            searched_namespace,
            vec![],
        )
    }
}

/// Regular (style-driven) Ask RAG prompt builder.
#[derive(Debug, Clone, Copy, Default)]
pub struct ScenarioRegularPipeline;

impl ScenarioRegularPipeline {
    /// Runs Regular mode prompt generation with default prompt loading and no compressed objective.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn run(
        question: &str,
        style: &ScenarioStyleConfig,
        prompts_dir: &str,
        rag_chunks: &[RagChunk],
        searched_namespaces: Vec<String>,
        compression_mode: Option<&str>,
    ) -> ScenarioResponse {
        Self::run_with_options(
            question,
            style,
            prompts_dir,
            rag_chunks,
            searched_namespaces,
            compression_mode,
            None,
            None,
        )
    }

    /// Runs Regular mode prompt generation with optional cached style instructions.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn run_with_instructions(
        question: &str,
        style: &ScenarioStyleConfig,
        prompts_dir: &str,
        rag_chunks: &[RagChunk],
        searched_namespaces: Vec<String>,
        compression_mode: Option<&str>,
        style_instructions: Option<&str>,
    ) -> ScenarioResponse {
        Self::run_with_options(
            question,
            style,
            prompts_dir,
            rag_chunks,
            searched_namespaces,
            compression_mode,
            style_instructions,
            None,
        )
    }

    /// Runs Regular mode prompt generation with cached style instructions and an optional
    /// pre-compressed objective (avoiding duplicate prompt/chunk concatenation).
    ///
    /// # Panics
    /// Never.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn run_with_options(
        question: &str,
        style: &ScenarioStyleConfig,
        prompts_dir: &str,
        rag_chunks: &[RagChunk],
        searched_namespaces: Vec<String>,
        compression_mode: Option<&str>,
        style_instructions: Option<&str>,
        compressed_objective: Option<&str>,
    ) -> ScenarioResponse {
        Self::run_with_picker_options(
            question,
            style,
            prompts_dir,
            rag_chunks,
            searched_namespaces,
            compression_mode,
            style_instructions,
            compressed_objective,
            false,
            false,
        )
    }

    /// Runs Regular mode prompt generation with cached style instructions, an optional
    /// pre-compressed objective, and Interactive Evidence Card Picker privacy/exclusion flags.
    ///
    /// # Panics
    /// Never.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn run_with_picker_options(
        question: &str,
        style: &ScenarioStyleConfig,
        prompts_dir: &str,
        rag_chunks: &[RagChunk],
        searched_namespaces: Vec<String>,
        compression_mode: Option<&str>,
        style_instructions: Option<&str>,
        compressed_objective: Option<&str>,
        hide_sources: bool,
        exclude_evidence: bool,
    ) -> ScenarioResponse {
        let q_lower = question.to_ascii_lowercase();
        let is_web_request = q_lower.contains("search the web")
            || q_lower.contains("online info")
            || q_lower.contains("internet");

        let mut warnings = Vec::new();
        if is_web_request {
            warnings.push(
                "External web search request refused. Query processed using internal knowledge base only."
                    .to_string(),
            );
        }

        if rag_chunks.is_empty() && !exclude_evidence {
            let not_found_text = format!(
                "Not found in the internal knowledge base\n\nSearched namespaces: {}",
                searched_namespaces.join(", ")
            );
            return ScenarioResponse {
                mode: "Regular".to_string(),
                selection: style.key.clone(),
                output_text: not_found_text,
                citations: vec![],
                searched_namespaces,
                source_badge: "Source: internal knowledge base only".to_string(),
                is_empty_knowledge: true,
                warnings,
                grounding_facts: vec![],
                complexity_tier: QueryComplexity::StandardAnalysis.as_str().to_string(),
                conflicts: vec![],
                ledger_id: None,
                continuation_turn: None,
                recommended_model_tier: None,
                model_tier_rationale: None,
                executed_tools: vec![],
                disclaimer: None,
                evidence_items: vec![],
                prompt_sections: None,
            };
        }

        let instructions_resolved = if let Some(inst) = style_instructions {
            inst.to_string()
        } else {
            let prompt_path = Path::new(prompts_dir).join(&style.prompt_file);
            fs::read_to_string(&prompt_path).unwrap_or_else(|_| format!("Style: {}", style.label))
        };

        let complexity = if exclude_evidence {
            classify_query_complexity(question, &[], &[], DetailLevelOverride::Auto)
        } else {
            classify_query_complexity(question, rag_chunks, &[], DetailLevelOverride::Auto)
        };
        let conflicts = if exclude_evidence {
            Vec::new()
        } else {
            detect_scenario_conflicts(rag_chunks, None)
        };

        use std::fmt::Write as _;

        let mut system_rules = String::new();
        let mode_tag = compression_mode.unwrap_or("balanced");
        let _ = writeln!(
            system_rules,
            "**Response Style**: {} (Mode: {mode_tag})\n",
            style.label
        );

        system_rules.push_str("### Style Persona & Directives\n");
        system_rules.push_str(instructions_resolved.trim());
        system_rules.push_str("\n\n");

        if style.key.eq_ignore_ascii_case("aggressive") {
            system_rules.push_str("### Core Stance & Risk Evaluation\n");
            system_rules.push_str(
                "Based strictly on internal knowledge, here is the strongest supported position:\n\n",
            );
        }

        let mut body = String::new();
        body.push_str(&system_rules);

        let objective_raw = compressed_objective
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| question.trim());
        let safe_objective = OryxSecuritySanitizer::escape_xml_inline_text(objective_raw);
        body.push_str("### Objective\n");
        body.push_str(&safe_objective);
        body.push_str("\n\n");

        let (citations, grounding_facts, evidence_items, conflict_strings) = if exclude_evidence {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        } else {
            render_regular_evidence_section(&mut body, rag_chunks, &conflicts, hide_sources)
        };

        let prompt_sections = ScenarioPromptSections {
            system_rules: system_rules.trim_end().to_string(),
            output_format: String::new(),
            objective: safe_objective,
            prior_context: None,
            mode_tag: "regular".to_string(),
        };

        ScenarioResponse {
            mode: "Regular".to_string(),
            selection: style.key.clone(),
            output_text: body,
            citations,
            searched_namespaces,
            source_badge: "Source: internal knowledge base only".to_string(),
            is_empty_knowledge: false,
            warnings,
            grounding_facts,
            complexity_tier: complexity.as_str().to_string(),
            conflicts: conflict_strings,
            ledger_id: None,
            continuation_turn: None,
            recommended_model_tier: None,
            model_tier_rationale: None,
            executed_tools: vec![],
            disclaimer: None,
            evidence_items,
            prompt_sections: Some(prompt_sections),
        }
    }
}

fn render_regular_evidence_section(
    body: &mut String,
    rag_chunks: &[RagChunk],
    conflicts: &[EvidenceConflict],
    hide_sources: bool,
) -> (
    Vec<String>,
    Vec<NumberedFact>,
    Vec<ScenarioEvidenceItem>,
    Vec<String>,
) {
    use std::fmt::Write as _;

    let (context_xml, citations, grounding_facts, mut evidence_items) =
        ScenarioPromptBuilder::render_evidence_context_with_items(
            None,
            rag_chunks,
            None,
            hide_sources,
        );
    body.push_str(&context_xml);
    body.push_str("\n\n");

    let conflict_strings = ScenarioPromptBuilder::format_evidence_conflicts(conflicts);
    ScenarioPromptBuilder::attach_conflict_ids(&mut evidence_items, &conflict_strings);

    if !conflict_strings.is_empty() {
        body.push_str("### Detected Evidence Conflicts\n");
        for line in &conflict_strings {
            let _ = writeln!(body, "- {line}");
        }
        body.push('\n');
    }

    body.push_str("### Citations\n");
    if hide_sources {
        for item in &evidence_items {
            let _ = writeln!(body, "- [{}]: [Source hidden]", item.id);
        }
    } else {
        for cit in &citations {
            let _ = writeln!(body, "- {cit}");
        }
    }

    (citations, grounding_facts, evidence_items, conflict_strings)
}
