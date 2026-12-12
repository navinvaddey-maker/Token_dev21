//! Safe FTS5 BM25 lexical query builder with stopword stripping and acronym preservation.
//!
//! // ARCH: ARCHITECTURE.md §3.2 — Builds sanitized SQLite FTS5 `MATCH` expressions from
//! // natural-language user queries while preserving high-signal domain acronyms and digits
//! // and neutralizing raw FTS5 operators (`NEAR`, `NOT`, `*`).

use std::collections::HashSet;

/// Common English stopwords stripped prior to FTS5 BM25 query construction.
const STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "that", "this", "from", "what", "how", "when", "where", "which",
    "are", "was", "were", "not", "but", "can", "will", "has", "have", "had", "into", "about",
    "your", "our", "their", "they", "them", "does", "did", "been", "being", "would", "could",
    "should", "there", "here", "than", "then", "also", "just", "some", "such", "only", "each",
    "every", "very", "please",
];

/// High-signal 2-character domain acronyms retained even when shorter than 3 characters.
const DOMAIN_ACRONYMS_2CHAR: &[&str] = &[
    "ai", "ml", "ip", "eu", "uk", "us", "hr", "qa", "db", "q1", "q2", "q3", "q4", "vc", "pe", "pf",
    "it",
];

/// Stateless builder for sanitized SQLite FTS5 BM25 `MATCH` expressions.
///
/// // ARCH: ARCHITECTURE.md §3.2 — Replaces naive `len >= 3` word splitting so stopwords are
/// // excluded while critical 2-char acronyms (`ai`, `ml`, `eu`, `q1`..`q4`) and digits remain.
#[derive(Debug, Clone, Copy, Default)]
pub struct FtsQueryBuilder;

impl FtsQueryBuilder {
    /// Extracts lowercased alphanumeric tokens, stripping common English stopwords while
    /// preserving tokens with `chars().count() >= 3`, tokens containing digits, and
    /// high-signal 2-character domain acronyms (`ai`, `ml`, `ip`, `eu`, `uk`, `us`, `hr`, `qa`,
    /// `db`, `q1`..`q4`, `vc`, `pe`, `pf`, `it`).
    ///
    /// Deduplicates retained tokens while preserving original appearance order. If every extracted
    /// token of length `>= 2` was filtered as a stopword, falls back to returning those
    /// deduplicated alphanumeric tokens (`chars().count() >= 2`) so stopword-only queries do not
    /// silently collapse when fallback lexical recall is desired.
    ///
    /// # Arguments
    /// * `query` - Raw user query text.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn strip_stopwords_preserving_acronyms(query: &str) -> Vec<String> {
        let lower = query.to_ascii_lowercase();
        let raw_tokens: Vec<&str> = lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|tok| !tok.is_empty())
            .collect();

        let mut seen = HashSet::new();
        let mut retained = Vec::new();

        for &tok in &raw_tokens {
            if is_stopword(tok) {
                continue;
            }
            let char_len = tok.chars().count();
            let has_digit = tok.chars().any(|c| c.is_ascii_digit());
            let is_domain_acronym = char_len == 2 && is_two_char_acronym(tok);
            if (char_len >= 3 || has_digit || is_domain_acronym) && seen.insert(tok) {
                retained.push(tok.to_string());
            }
        }

        if !retained.is_empty() {
            return retained;
        }

        // Fallback: if all substantive tokens were stopwords, retain deduplicated alphanumeric
        // tokens with length >= 2 so stopword-only probes preserve order and safety.
        let mut fallback_seen = HashSet::new();
        let mut fallback = Vec::new();
        for &tok in &raw_tokens {
            if tok.chars().count() >= 2 && fallback_seen.insert(tok) {
                fallback.push(tok.to_string());
            }
        }
        fallback
    }

    /// Builds a safe SQLite FTS5 `MATCH` expression with each sanitized alphanumeric term
    /// wrapped in double quotes (`"term"`).
    ///
    /// Returns `None` if no valid terms remain after sanitization. When 2 or more meaningful terms
    /// exist (including the canonical 2..=6 term range), joins them with `" OR "` without raw
    /// FTS5 operators (`NEAR`, `NOT`, `*`).
    ///
    /// # Arguments
    /// * `query` - Raw user query text.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn build_bm25_match_expr(query: &str) -> Option<String> {
        let terms = Self::strip_stopwords_preserving_acronyms(query);
        if terms.is_empty() {
            return None;
        }

        let quoted: Vec<String> = terms
            .into_iter()
            .filter_map(|term| {
                let sanitized: String = term.chars().filter(|c| c.is_alphanumeric()).collect();
                if sanitized.is_empty() {
                    None
                } else {
                    Some(format!("\"{sanitized}\""))
                }
            })
            .collect();

        if quoted.is_empty() {
            None
        } else if quoted.len() == 1 {
            quoted.into_iter().next()
        } else {
            Some(quoted.join(" OR "))
        }
    }
}

/// Convenience wrapper for [`FtsQueryBuilder::strip_stopwords_preserving_acronyms`].
///
/// # Panics
/// Never.
#[must_use]
pub fn strip_stopwords_preserving_acronyms(query: &str) -> Vec<String> {
    FtsQueryBuilder::strip_stopwords_preserving_acronyms(query)
}

/// Convenience wrapper for [`FtsQueryBuilder::build_bm25_match_expr`].
///
/// # Panics
/// Never.
#[must_use]
pub fn build_bm25_match_expr(query: &str) -> Option<String> {
    FtsQueryBuilder::build_bm25_match_expr(query)
}

#[inline]
fn is_stopword(token: &str) -> bool {
    STOPWORDS.contains(&token)
}

#[inline]
fn is_two_char_acronym(token: &str) -> bool {
    DOMAIN_ACRONYMS_2CHAR.contains(&token)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_stopwords_keeps_acronyms_and_digits_in_order() {
        let terms = FtsQueryBuilder::strip_stopwords_preserving_acronyms(
            "What are the EU AI compliance rules for Q1 2026 and ML?",
        );
        assert_eq!(
            terms,
            vec!["eu", "ai", "compliance", "rules", "q1", "2026", "ml"]
        );
    }

    #[test]
    fn strip_stopwords_deduplicates_preserving_order() {
        let terms = strip_stopwords_preserving_acronyms("AI policy, ai governance, and HR policy");
        assert_eq!(terms, vec!["ai", "policy", "governance", "hr"]);
    }

    #[test]
    fn strip_stopwords_retains_single_digits_and_drops_generic_two_char_words() {
        let terms =
            FtsQueryBuilder::strip_stopwords_preserving_acronyms("Go to Section 5 on IP in US");
        assert_eq!(terms, vec!["section", "5", "ip", "us"]);
    }

    #[test]
    fn strip_stopwords_falls_back_when_all_tokens_are_stopwords() {
        let terms = FtsQueryBuilder::strip_stopwords_preserving_acronyms("What is this and that?");
        assert_eq!(terms, vec!["what", "is", "this", "and", "that"]);
    }

    #[test]
    fn build_bm25_match_expr_handles_empty_single_and_multi_term() {
        assert_eq!(FtsQueryBuilder::build_bm25_match_expr("   !@# "), None);
        assert_eq!(
            FtsQueryBuilder::build_bm25_match_expr("AI"),
            Some("\"ai\"".to_string())
        );
        assert_eq!(
            build_bm25_match_expr("What are the termination notice and liability cap?"),
            Some("\"termination\" OR \"notice\" OR \"liability\" OR \"cap\"".to_string())
        );
    }

    #[test]
    fn build_bm25_match_expr_neutralizes_fts5_operators_and_wildcards() {
        let expr = FtsQueryBuilder::build_bm25_match_expr("acme* NOT beta NEAR/3 gamma")
            .unwrap_or_default();
        assert_eq!(
            expr,
            "\"acme\" OR \"beta\" OR \"near\" OR \"3\" OR \"gamma\""
        );
        assert!(!expr.contains('*'));
        assert!(!expr.contains("NOT"));
        assert!(!expr.contains("NEAR"));
    }
}
