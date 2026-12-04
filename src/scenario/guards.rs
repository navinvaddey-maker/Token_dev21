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
const HIGH_SIGNAL_3CHAR_ACRONYMS: &[&str] = &[
    "arr", "mrr", "nrr", "roi", "eps", "tax", "fee", "cap", "sla", "nda", "msa", "gst", "vat",
    "act", "sec", "law", "ipo", "kpi", "cac", "ltv", "gmv",
];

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

/// Returns concise whole-word financial synonyms for core finance/business query terms.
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
        let domain = chunk_domain.unwrap_or("general").to_lowercase();
        let filename = chunk_filename.unwrap_or("").to_lowercase();

        permitted_namespaces.iter().any(|p| {
            let p_lower = p.to_lowercase();
            if p_lower == domain {
                return true;
            }

            if (p_lower.starts_with(&domain) || domain.starts_with(&p_lower))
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
        let query_lower = query.to_lowercase();
        let combined_lower = match section_title.map(str::trim).filter(|s| !s.is_empty()) {
            Some(sec) => format!("{}\n{}", sec.to_lowercase(), chunk_content.to_lowercase()),
            None => chunk_content.to_lowercase(),
        };

        let base_terms: Vec<&str> = query_lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|&w| {
                let is_long_or_acronym =
                    w.chars().count() >= 4 || HIGH_SIGNAL_3CHAR_ACRONYMS.contains(&w);
                is_long_or_acronym
                    && !matches!(
                        w,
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
            })
            .collect();

        let specific_terms: Vec<&str> = base_terms
            .iter()
            .copied()
            .filter(|w| !GENERIC_QUERY_META_WORDS.contains(w))
            .collect();

        let mut query_terms = if specific_terms.is_empty() {
            base_terms
        } else {
            specific_terms
        };

        query_terms.sort_unstable();
        query_terms.dedup();

        if query_terms.is_empty() {
            return (0, 0);
        }

        let matches = query_terms
            .iter()
            .filter(|&&term| {
                let base_match = if term.chars().count() <= 3 {
                    OryxTextMatcher::contains_whole_word_or_phrase(&combined_lower, term)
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
                    return true;
                }
                financial_synonyms(term).iter().any(|&syn| {
                    OryxTextMatcher::contains_whole_word_or_phrase(&combined_lower, syn)
                })
            })
            .count();

        (matches, query_terms.len())
    }
}
