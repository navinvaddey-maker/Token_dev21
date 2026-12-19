//! Scenario security guards: egress domain allowlisting, tenant namespace isolation,
//! and metadata-aware topical chunk relevance filtering.
//!
//! // ARCH: ARCHITECTURE.md §1.4 & §2.1 — Enforces outbound tool egress allowlists, isolates
//! // retrieval by domain namespace, and prevents cross-topic table leakage while preserving
//! // multi-section PDF recall across content and `section_title`.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use tracing::{info, warn};

use crate::utils::text::OryxTextMatcher;

/// High-signal 3-character domain acronyms retained in topical relevance filtering.
// FIX: G3 — Expand founder/diligence financial & SaaS KPI acronyms (without duplicates) so
// queries mentioning GRR, ACV, FCF, TAM/SAM/SOM, MFN, IRR, etc. survive lexical filtering.
const HIGH_SIGNAL_3CHAR_ACRONYMS: &[&str] = &[
    "arr", "mrr", "nrr", "roi", "eps", "tax", "fee", "cap", "sla", "nda", "msa", "gst", "vat",
    "act", "sec", "law", "ipo", "kpi", "cac", "ltv", "gmv", "grr", "acv", "fcf", "tam", "sam",
    "som", "icp", "mom", "qoq", "yoy", "mfn", "rsu", "iso", "nso", "irr", "dpi", "dso", "dpo",
    "nps", "roe", "roa", "ebt", "nav", "apr", "apy",
];

/// High-signal 2-character domain tokens retained in topical relevance filtering and fact derivation.
const HIGH_SIGNAL_2CHAR_TOKENS: &[&str] = &["ai", "ml", "ip", "eu", "uk", "us", "hr", "qa", "db"];

/// Minimum raw dense cosine similarity (`all-MiniLM-L6-v2`) required to bypass the lexical
/// overlap veto on genuine neural dense hits.
///
/// // ARCH: ARCHITECTURE.md §3.2 — Calibrated semantic floor for neural dense retrieval.
pub const STRONG_DENSE_SEMANTIC_THRESHOLD: f32 = 0.62;

/// Returns `true` when `word_lower` is a high-signal 2- or 3-character domain acronym/token.
///
/// # Arguments
/// * `word_lower` - Lowercased alphanumeric token to inspect.
///
/// # Panics
/// Never.
#[must_use]
pub(crate) fn is_high_signal_acronym(word_lower: &str) -> bool {
    HIGH_SIGNAL_3CHAR_ACRONYMS.contains(&word_lower)
        || HIGH_SIGNAL_2CHAR_TOKENS.contains(&word_lower)
}

/// Returns `true` when `word_lower` is a generic query stop-word excluded from term matching.
fn is_query_stopword(word_lower: &str) -> bool {
    matches!(
        word_lower,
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
            | "search"
    )
}

/// Extracts deduplicated, non-stopword query terms in original query order.
///
/// Retains tokens of `>= 4` characters alongside high-signal 2- and 3-character domain acronyms
/// ([`is_high_signal_acronym`]), excluding [`GENERIC_QUERY_META_WORDS`] whenever specific domain
/// terms are present.
///
/// # Arguments
/// * `query` - User query text.
///
/// # Panics
/// Never.
#[must_use]
pub(crate) fn extract_query_terms(query: &str) -> Vec<String> {
    let query_lower = query.to_lowercase();
    let base_terms: Vec<String> = query_lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|&w| {
            let is_long_or_acronym = w.chars().count() >= 4 || is_high_signal_acronym(w);
            is_long_or_acronym && !is_query_stopword(w)
        })
        .map(str::to_string)
        .collect();

    let specific_terms: Vec<String> = base_terms
        .iter()
        .filter(|w| !GENERIC_QUERY_META_WORDS.contains(&w.as_str()))
        .cloned()
        .collect();

    let raw_terms = if specific_terms.is_empty() {
        base_terms
    } else {
        specific_terms
    };

    let mut seen = HashSet::with_capacity(raw_terms.len());
    let mut deduped = Vec::with_capacity(raw_terms.len());
    for term in raw_terms {
        if seen.insert(term.clone()) {
            deduped.push(term);
        }
    }
    deduped
}

/// Builds the lowercased combined searchable text from `chunk_content` and optional `section_title`.
fn build_combined_lower(chunk_content: &str, section_title: Option<&str>) -> String {
    match section_title.map(str::trim).filter(|s| !s.is_empty()) {
        Some(sec) => format!("{}\n{}", sec.to_lowercase(), chunk_content.to_lowercase()),
        None => chunk_content.to_lowercase(),
    }
}

/// Returns the matched query term or financial synonym if `term` matches `combined_lower`.
fn match_query_term_or_synonym(term: &str, combined_lower: &str) -> Option<String> {
    let base_match = if term.chars().count() <= 3 {
        OryxTextMatcher::contains_whole_word_or_phrase(combined_lower, term)
    } else {
        // FIX: D1 — the stem uses `char_indices` to cleanly land on char boundary for UTF-8 safety
        let stem = if term.chars().count() > 5 {
            term.char_indices()
                .last()
                .map_or(term, |(last_char_start, _)| &term[..last_char_start])
        } else {
            term
        };
        combined_lower.contains(stem)
    };
    if base_match {
        return Some(term.to_string());
    }
    financial_synonyms(term)
        .iter()
        .find(|&&syn| OryxTextMatcher::contains_whole_word_or_phrase(combined_lower, syn))
        .map(|&syn| syn.to_string())
}

/// Extracts up to 8 deduplicated matched query terms or financial synonyms found in
/// `chunk_content` or optional `section_title`, preserving query order.
///
/// # Arguments
/// * `query` - User query text.
/// * `chunk_content` - Retrieved chunk body text.
/// * `section_title` - Optional section heading associated with the chunk.
///
/// # Panics
/// Never.
#[must_use]
pub(crate) fn extract_matched_query_terms(
    query: &str,
    chunk_content: &str,
    section_title: Option<&str>,
) -> Vec<String> {
    let query_terms = extract_query_terms(query);
    if query_terms.is_empty() {
        return Vec::new();
    }
    let combined_lower = build_combined_lower(chunk_content, section_title);
    let mut seen = HashSet::new();
    let mut matched = Vec::new();

    for term in &query_terms {
        if let Some(hit) = match_query_term_or_synonym(term, &combined_lower) {
            if seen.insert(hit.clone()) {
                matched.push(hit);
                if matched.len() >= 8 {
                    break;
                }
            }
        }
    }
    matched
}

/// Generic document/query meta-words excluded when specific domain terms are present so
/// queries like `"annual revenue breakdown"` do not demand matching `"company"` or `"breakdown"`.
pub(crate) const GENERIC_QUERY_META_WORDS: &[&str] = &[
    "company",
    "document",
    "documents",
    "report",
    "reports",
    "file",
    "files",
    "section",
    "sections",
    "page",
    "pages",
    "table",
    "tables",
    "breakdown",
    "summary",
    "details",
    "detail",
    "total",
    "annual",
    "quarterly",
    "monthly",
    "yearly",
    "provide",
    "show",
    "list",
    "give",
    "tell",
    "find",
    "explain",
    "describe",
    "analyze",
    "analyse",
    "evaluate",
    "review",
    "check",
    "summarize",
    "using",
    "based",
    "provided",
    "data",
    "pdf",
];

/// Returns concise whole-word financial and founder-diligence synonyms for query terms.
// FIX: G3 — Map founder data-room KPIs via `founder_diligence_synonyms` without exceeding
// clippy's function line limit.
fn financial_synonyms(term: &str) -> &'static [&'static str] {
    match term {
        "revenue" | "revenues" => &[
            "revenue", "revenues", "sales", "turnover", "arr", "mrr", "income",
        ],
        "profit" | "profits" | "earnings" => &[
            "profit",
            "profits",
            "ebitda",
            "margin",
            "margins",
            "earnings",
            "net income",
        ],
        "margin" | "margins" => &["margin", "margins", "ebitda", "profit", "gross"],
        "cost" | "costs" | "expense" | "expenses" => &[
            "cost", "costs", "expense", "expenses", "opex", "cogs", "burn",
        ],
        "arr" => &[
            "arr",
            "annual recurring revenue",
            "recurring revenue",
            "revenue",
            "mrr",
        ],
        "mrr" => &[
            "mrr",
            "monthly recurring revenue",
            "recurring revenue",
            "revenue",
            "arr",
        ],
        "growth" => &["growth", "yoy", "cagr", "expansion"],
        _ => founder_diligence_synonyms(term),
    }
}

/// Returns concise whole-word founder data-room and venture diligence synonyms for query terms.
fn founder_diligence_synonyms(term: &str) -> &'static [&'static str] {
    match term {
        "burn" => &[
            "burn",
            "cash burn",
            "net burn",
            "gross burn",
            "burn rate",
            "monthly burn",
            "opex",
        ],
        "runway" => &[
            "runway",
            "cash runway",
            "months of cash",
            "months of runway",
            "liquidity",
            "cash balance",
        ],
        "valuation" => &[
            "valuation",
            "valuation cap",
            "pre-money",
            "post-money",
            "409a",
            "enterprise value",
        ],
        "dilution" => &[
            "dilution",
            "fully diluted",
            "ownership",
            "option pool",
            "esop",
            "pro rata",
            "anti-dilution",
        ],
        "churn" => &[
            "churn",
            "logo churn",
            "revenue churn",
            "attrition",
            "retention",
            "nrr",
            "grr",
        ],
        "nrr" => &[
            "nrr",
            "net revenue retention",
            "net dollar retention",
            "ndr",
            "net expansion",
            "expansion revenue",
            "retention",
        ],
        "grr" => &[
            "grr",
            "gross revenue retention",
            "gross retention",
            "churn",
            "retention",
        ],
        "cac" => &["cac", "customer acquisition cost", "acquisition cost"],
        "ltv" => &["ltv", "lifetime value", "clv", "ltv:cac", "unit economics"],
        "acv" => &["acv", "annual contract value", "contract value"],
        _ => &[],
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EgressConfig {
    pub allowlist: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct ScenarioEgressGuard {
    allowlist: HashSet<String>,
}

impl ScenarioEgressGuard {
    pub fn load_from_file(path: &str) -> Result<Self, String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read egress config file '{}': {}", path, e))?;
        let cfg: EgressConfig = serde_json::from_str(&content)
            .map_err(|e| format!("Failed to parse egress config JSON: {}", e))?;

        let allowlist = cfg.allowlist.into_iter().collect();
        info!(
            "Scenario_Egress_Guard initialized with allowlist: {:?}",
            allowlist
        );
        Ok(Self { allowlist })
    }

    /// Check whether a host target is allowed. Returns true if permitted.
    pub fn is_allowed(&self, host: &str) -> bool {
        let clean_host = host.split(':').next().unwrap_or(host).trim().to_lowercase();
        self.allowlist.contains(&clean_host) || self.allowlist.contains(host)
    }

    /// Guard an outbound call. Logs and returns error if blocked.
    pub fn validate_egress(&self, destination: &str) -> Result<(), String> {
        if !self.is_allowed(destination) {
            warn!(
                "Scenario_Egress_Guard BLOCKED unauthorized egress attempt to: {}",
                destination
            );
            return Err(format!(
                "Security Egress Violation: Network call to '{}' denied by Scenario_Egress_Guard allowlist.",
                destination
            ));
        }
        Ok(())
    }

    /// Reject registration of any tool requiring non-allowlisted network calls.
    pub fn validate_tool_registration(
        &self,
        tool_name: &str,
        required_endpoint: Option<&str>,
    ) -> Result<(), String> {
        if let Some(endpoint) = required_endpoint {
            if !self.is_allowed(endpoint) {
                return Err(format!(
                    "Tool registration rejected for '{}': endpoint '{}' not on egress allowlist.",
                    tool_name, endpoint
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ScenarioNamespaceGuard;

impl ScenarioNamespaceGuard {
    /// Determines permitted namespaces based on mode and user entitlements.
    /// Admin has access to all namespaces (*).
    /// Standard users get namespaces matching their business_type plus general.
    pub fn get_permitted_namespaces(
        app_mode: &str,
        domain_namespace: Option<&str>,
        user_business_type: &str,
    ) -> Vec<String> {
        if app_mode.eq_ignore_ascii_case("scenario") {
            // Scenario mode strictly isolates to domain namespace only
            if let Some(ns) = domain_namespace {
                return vec![ns.to_string()];
            }
            return vec![];
        }

        // Regular mode
        let b_type = user_business_type.trim().to_lowercase();
        if b_type == "admin" {
            return vec![
                "all".to_string(),
                "legal_docs".to_string(),
                "business_strategy".to_string(),
                "financial_records".to_string(),
                "academic_notes".to_string(),
                "general".to_string(),
            ];
        }

        let mut permitted = vec!["general".to_string()];
        match b_type.as_str() {
            "legal" => permitted.push("legal_docs".to_string()),
            "business" => permitted.push("business_strategy".to_string()),
            "finance" | "financial" => permitted.push("financial_records".to_string()),
            "researcher" | "research" => {
                permitted.push("legal_docs".to_string());
                permitted.push("business_strategy".to_string());
                permitted.push("financial_records".to_string());
                permitted.push("academic_notes".to_string());
            }
            _ => {}
        }
        permitted
    }

    /// Checks if a retrieved chunk domain/namespace is permitted under current guard rules.
    pub fn is_chunk_permitted(
        chunk_domain: Option<&str>,
        chunk_filename: Option<&str>,
        permitted_namespaces: &[String],
    ) -> bool {
        if permitted_namespaces.contains(&"all".to_string()) {
            return true;
        }
        let domain = chunk_domain.unwrap_or("general").trim().to_lowercase();
        if domain.is_empty() {
            return false;
        }
        let filename = chunk_filename.unwrap_or("").to_lowercase();

        permitted_namespaces.iter().any(|p| {
            let p_lower = p.to_lowercase();
            if p_lower == domain {
                return true;
            }

            // FIX: M2 — Require an underscore word boundary (`legal` <-> `legal_docs_india`) so
            // short prefixes like `"eco"` or `""` never accidentally match `"ecommerce"`.
            let underscore_boundary_match = p_lower.starts_with(&format!("{domain}_"))
                || domain.starts_with(&format!("{p_lower}_"));
            if underscore_boundary_match
                && (filename.is_empty() || filename.contains(&p_lower) || !p_lower.contains('_'))
            {
                return true;
            }
            false
        })
    }

    /// Generic content relevance filter delegating to [`Self::is_chunk_relevant_with_metadata`]
    /// with `section_title = None`.
    ///
    /// # Arguments
    /// * `query` - User query text.
    /// * `chunk_content` - Retrieved chunk body text.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn is_chunk_content_relevant(query: &str, chunk_content: &str) -> bool {
        Self::is_chunk_relevant_with_metadata(query, chunk_content, None)
    }

    /// Metadata-aware topical relevance filter searching both `chunk_content` and optional
    /// `section_title`.
    ///
    /// # Policy
    /// - Retains high-signal 3-character domain acronyms (`arr`, `mrr`, `roi`, `sla`, `cap`, etc.)
    ///   alongside `>= 4`-character non-stop words.
    /// - Filters out generic query meta-words (`company`, `report`, `breakdown`, `annual`, etc.)
    ///   when specific domain terms exist (falling back to the non-stop terms if all were meta-words).
    /// - Supports concise whole-word financial synonym expansion (`revenue` ↔ `sales`/`arr`/`mrr`,
    ///   `profit` ↔ `ebitda`/`margin`/`earnings`).
    /// - For short queries (`<= 4` distinct content terms): requires `min(2, terms.len())` matches.
    /// - For longer queries (`> 4` content terms): requires at least `1` match.
    ///
    /// # Arguments
    /// * `query` - User query text.
    /// * `chunk_content` - Retrieved chunk body text.
    /// * `section_title` - Optional section heading associated with the chunk.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn is_chunk_relevant_with_metadata(
        query: &str,
        chunk_content: &str,
        section_title: Option<&str>,
    ) -> bool {
        let (matches, total_terms) =
            Self::count_relevant_term_matches(query, chunk_content, section_title);
        if total_terms == 0 {
            return true;
        }
        let min_required = if total_terms <= 4 {
            2.min(total_terms)
        } else {
            1
        };
        matches >= min_required
    }

    /// Metadata-aware topical relevance filter with a calibrated neural dense semantic floor.
    ///
    /// Returns `true` immediately when `dense_semantic_score` is `Some(s)` with
    /// `s >= STRONG_DENSE_SEMANTIC_THRESHOLD` (`0.62`), allowing genuine neural semantic matches
    /// (e.g. paraphrases with zero lexical overlap) to bypass the lexical veto; otherwise
    /// delegates to [`Self::is_chunk_relevant_with_metadata`].
    ///
    /// # Arguments
    /// * `query` - User query text.
    /// * `chunk_content` - Retrieved chunk body text.
    /// * `section_title` - Optional section heading associated with the chunk.
    /// * `dense_semantic_score` - Optional raw dense cosine similarity (never a synthetic FTS5 score).
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn is_chunk_relevant_with_semantic_floor(
        query: &str,
        chunk_content: &str,
        section_title: Option<&str>,
        dense_semantic_score: Option<f32>,
    ) -> bool {
        // ARCH: ARCHITECTURE.md §3.2 — Genuine neural dense hits >= 0.62 bypass lexical veto.
        if dense_semantic_score.is_some_and(|s| s >= STRONG_DENSE_SEMANTIC_THRESHOLD) {
            return true;
        }
        Self::is_chunk_relevant_with_metadata(query, chunk_content, section_title)
    }

    /// Checks whether at least one non-stopword query term/stem (or financial synonym) matches
    /// `chunk_content` or `section_title`.
    ///
    /// Used as the minimum lexical relevance floor for Own Data local chunks so 1-chunk queries
    /// with 1 non-stopword match survive while 0-overlap out-of-corpus queries yield empty knowledge.
    ///
    /// # Arguments
    /// * `query` - User query text.
    /// * `chunk_content` - Retrieved chunk body text.
    /// * `section_title` - Optional section heading associated with the chunk.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn has_any_query_term_overlap(
        query: &str,
        chunk_content: &str,
        section_title: Option<&str>,
    ) -> bool {
        let (matches, total_terms) =
            Self::count_relevant_term_matches(query, chunk_content, section_title);
        total_terms == 0 || matches >= 1
    }

    fn count_relevant_term_matches(
        query: &str,
        chunk_content: &str,
        section_title: Option<&str>,
    ) -> (usize, usize) {
        // ARCH: ARCHITECTURE.md §3.2 — Search both chunk body and section heading so tabular/numeric
        // chunks under descriptive section titles (e.g. "Revenue Breakdown") pass topical filtering.
        let query_terms = extract_query_terms(query);
        if query_terms.is_empty() {
            return (0, 0);
        }
        let combined_lower = build_combined_lower(chunk_content, section_title);
        let matches = query_terms
            .iter()
            .filter(|term| match_query_term_or_synonym(term, &combined_lower).is_some())
            .count();

        (matches, query_terms.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_high_signal_acronym_2char_and_3char() {
        for tok in [
            "arr", "mrr", "cap", "sla", "ai", "ml", "ip", "eu", "uk", "us", "hr", "qa", "db",
        ] {
            assert!(
                is_high_signal_acronym(tok),
                "expected '{tok}' to be high-signal"
            );
        }
        for tok in ["", "a", "an", "in", "of", "to", "the", "xyz"] {
            assert!(
                !is_high_signal_acronym(tok),
                "expected '{tok}' NOT to be high-signal"
            );
        }
    }

    #[test]
    fn test_semantic_floor_threshold_and_lexical_fallback() {
        let query = "What is the indemnity cap under the agreement?";
        let zero_overlap_chunk = "Vendor liability ceiling equals twelve months of recurring fees.";

        // Lexical fallback rejects 0-overlap chunk when dense score is None or below 0.62
        assert!(
            !ScenarioNamespaceGuard::is_chunk_relevant_with_semantic_floor(
                query,
                zero_overlap_chunk,
                None,
                None
            )
        );
        assert!(
            !ScenarioNamespaceGuard::is_chunk_relevant_with_semantic_floor(
                query,
                zero_overlap_chunk,
                None,
                Some(STRONG_DENSE_SEMANTIC_THRESHOLD - 0.01)
            )
        );

        // Genuine neural dense cosine >= 0.62 bypasses lexical veto
        assert!(
            ScenarioNamespaceGuard::is_chunk_relevant_with_semantic_floor(
                query,
                zero_overlap_chunk,
                None,
                Some(STRONG_DENSE_SEMANTIC_THRESHOLD)
            )
        );
        assert!(
            ScenarioNamespaceGuard::is_chunk_relevant_with_semantic_floor(
                query,
                zero_overlap_chunk,
                None,
                Some(0.84)
            )
        );
    }

    #[test]
    fn test_extract_query_terms_and_matched_terms_order_dedup_and_cap() {
        let query = "Explain AI IP revenue cap and EU ML QA DB SLA ROI MRR NRR LTV CAC";
        let terms = extract_query_terms(query);
        assert_eq!(terms[0], "ai");
        assert_eq!(terms[1], "ip");
        assert_eq!(terms[2], "revenue");
        assert_eq!(terms[3], "cap");
        assert!(terms.contains(&"eu".to_string()));
        assert!(terms.contains(&"db".to_string()));

        // "capability" must NOT match short acronym "cap"; "arr" matches synonym of "revenue"
        let chunk = "AI IP capability in EU ML QA DB SLA ROI MRR NRR LTV CAC with strong ARR.";
        let matched = extract_matched_query_terms(query, chunk, None);
        assert_eq!(
            matched.len(),
            8,
            "matched terms must be capped at 8: {matched:?}"
        );
        assert!(!matched.contains(&"cap".to_string()));
        assert_eq!(matched[0], "ai");
        assert_eq!(matched[1], "ip");
        assert_eq!(matched[2], "arr");
        assert_eq!(matched[3], "eu");
    }

    #[test]
    fn test_founder_acronyms_retained_and_unique() {
        let mut seen = HashSet::new();
        for acronym in HIGH_SIGNAL_3CHAR_ACRONYMS {
            assert!(
                seen.insert(*acronym),
                "duplicate 3-char acronym in HIGH_SIGNAL_3CHAR_ACRONYMS: {acronym}"
            );
        }
        for tok in ["grr", "acv", "fcf", "mfn", "irr", "tam", "sam", "som"] {
            assert!(
                is_high_signal_acronym(tok),
                "expected founder acronym '{tok}' to be retained"
            );
        }
        let terms = extract_query_terms("Compare GRR, ACV, FCF, MFN, IRR, TAM, SAM, and SOM");
        for tok in ["grr", "acv", "fcf", "mfn", "irr", "tam", "sam", "som"] {
            assert!(
                terms.contains(&tok.to_string()),
                "missing extracted acronym '{tok}' in {terms:?}"
            );
        }
    }

    #[test]
    fn test_founder_financial_synonyms_matching() {
        assert_eq!(
            extract_matched_query_terms(
                "What is monthly burn?",
                "Monthly opex sits at $180K while burn rate improves.",
                None
            ),
            vec!["burn".to_string()]
        );
        assert_eq!(
            extract_matched_query_terms(
                "What is our burn?",
                "Operating expenses (opex) total $180K per month.",
                None
            ),
            vec!["opex".to_string()]
        );
        assert_eq!(
            extract_matched_query_terms(
                "What is our runway?",
                "Treasury balance provides 18 months of cash at current spend.",
                None
            ),
            vec!["months of cash".to_string()]
        );
        assert_eq!(
            extract_matched_query_terms(
                "What is cash runway?",
                "Treasury balance provides 18 months of cash at current spend.",
                None
            ),
            vec!["cash".to_string(), "months of cash".to_string()]
        );
        assert_eq!(
            extract_matched_query_terms(
                "What is NRR?",
                "Enterprise cohort achieved 124% net dollar retention.",
                None
            ),
            vec!["net dollar retention".to_string()]
        );
        assert_eq!(
            extract_matched_query_terms(
                "What is current valuation?",
                "Latest 409A appraisal sets pre-money terms and valuation cap at $20M.",
                None
            ),
            vec!["valuation".to_string()]
        );
        assert_eq!(
            extract_matched_query_terms(
                "What is SAFE valuation?",
                "Pre-money terms and 409A strike price were approved.",
                None
            ),
            vec!["pre-money".to_string()]
        );
        assert_eq!(
            extract_matched_query_terms(
                "Explain dilution impact",
                "Fully diluted cap table reserves 12% for the ESOP pool.",
                None
            ),
            vec!["fully diluted".to_string()]
        );
        assert_eq!(
            extract_matched_query_terms(
                "Check founder dilution",
                "Reserved 10% for ESOP grants post-financing.",
                None
            ),
            vec!["esop".to_string()]
        );

        // Tightened synonyms must NOT cross-match distinct metrics or generic words
        let no_matches: [String; 0] = [];
        assert_eq!(
            extract_matched_query_terms("What is CAC?", "Customer LTV is $48,000.", None),
            no_matches
        );
        assert_eq!(
            extract_matched_query_terms("What is ACV?", "ARR is $2M.", None),
            no_matches
        );
        assert_eq!(
            extract_matched_query_terms("What is NRR?", "European expansion plan starts Q4.", None),
            no_matches
        );
        assert_eq!(
            extract_matched_query_terms(
                "What is NRR?",
                "Strong expansion revenue boosted Q4 cohort net expansion.",
                None
            ),
            vec!["net expansion".to_string()]
        );
    }

    #[test]
    fn test_namespace_guard_underscore_boundary_blocks_short_prefixes_and_empty_domain() {
        assert!(!ScenarioNamespaceGuard::is_chunk_permitted(
            Some(""),
            None,
            &["ecommerce".to_string()]
        ));
        assert!(!ScenarioNamespaceGuard::is_chunk_permitted(
            Some("eco"),
            None,
            &["ecommerce".to_string()]
        ));
        assert!(ScenarioNamespaceGuard::is_chunk_permitted(
            Some("ecommerce"),
            None,
            &["ecommerce".to_string()]
        ));
        assert!(ScenarioNamespaceGuard::is_chunk_permitted(
            Some("legal"),
            None,
            &["legal_docs".to_string()]
        ));
    }
}
