//! Query contextualization for underspecified follow-ups and multi-aspect query decomposition.
//!
//! // ARCH: ARCHITECTURE.md §3.2 — Resolves referential pronouns/elliptical follow-ups against the
//! // prior turn objective + active constraints (`<= 320` chars) and decomposes comparison or
//! // enumerative multi-aspect questions into up to 3 focused subqueries (or up to 4 focused
//! // subqueries for structured audit/diligence queries).

use std::collections::HashSet;

use crate::utils::chunker::OryxTextChunker;

use super::fts_query::FtsQueryBuilder;

/// Maximum character length enforced on contextualized follow-up queries.
const MAX_CONTEXTUALIZED_CHARS: usize = 320;

/// Maximum number of topic tokens extracted from `prior_objective`.
const MAX_TOPIC_TERMS: usize = 8;

/// Maximum number of short constraints appended from `active_constraints`.
const MAX_ACTIVE_CONSTRAINTS: usize = 2;

/// Maximum character length for a single constraint snippet.
const MAX_CONSTRAINT_CHARS: usize = 60;

/// Maximum number of focused subqueries emitted for standard enumerative questions.
const MAX_ENUMERATIVE_SUBQUERIES: usize = 3;

/// Maximum number of focused subqueries emitted for structured audit/diligence questions.
const MAX_AUDIT_SUBQUERIES: usize = 4;

/// Multi-word referential follow-up markers (matched case-insensitively on phrase boundaries).
const ANAPHORA_PHRASES: &[&str] = &["the same", "what about", "how about", "and what"];

/// Single-word referential pronouns/determiners (matched case-insensitively on word boundaries).
const ANAPHORA_WORDS: &[&str] = &[
    "their", "its", "it", "they", "them", "that", "those", "this",
];

/// Audit/diligence verb lead-ins paired with the canonical action prefix emitted on subqueries
/// when the lead-in spans possessives or prepositions (`"audit our "` -> `Some("our")` stripped).
const AUDIT_LEAD_INS: &[&str] = &[
    "audit our ",
    "audit the ",
    "audit ",
    "reconcile our ",
    "reconcile the ",
    "reconcile ",
    "verify our ",
    "verify the ",
    "verify ",
    "cross-check our ",
    "cross-check the ",
    "cross-check ",
    "inspect our ",
    "inspect the ",
    "inspect ",
    "flag discrepancies in ",
    "flag any ",
    "run diligence on ",
    "diligence on ",
    "review our ",
    "review the ",
];

/// Trailing generic audit/scope words stripped only from the final decomposed audit item.
const AUDIT_TAIL_SUFFIXES: &[&str] = &[
    "discrepancies",
    "inconsistencies",
    "conflicts",
    "mismatches",
    "gaps",
    "issues",
    "across the documents",
    "across documents",
    "across the docs",
    "across docs",
];

/// Generic placeholder items that must not be emitted as standalone audit subqueries.
const GENERIC_AUDIT_PLACEHOLDERS: &[&str] = &[
    "metrics",
    "kpis",
    "kpi",
    "investor kpis",
    "missing kpis",
    "missing investor kpis",
    "discrepancies",
    "inconsistencies",
    "conflicts",
    "mismatches",
    "gaps",
    "issues",
    "docs",
    "documents",
];

/// Imperative action verbs that signal sequential instructions rather than parallel audit metrics
/// when joined via comma-less `" and "` (e.g., `"Review our policy and submit feedback"`).
const IMPERATIVE_FOLLOWUP_VERBS: &[&str] = &[
    "submit",
    "send",
    "sign",
    "fix",
    "email",
    "share",
    "notify",
    "update",
    "create",
    "draft",
    "flag",
    "report",
    "retry",
    "rotate",
    "explain",
    "summarize",
    "list",
    "compare",
    "check",
    "recommend",
];

/// Common interrogative/imperative lead-ins that introduce multi-aspect enumerative lists.
const ENUMERATIVE_LEAD_INS: &[&str] = &[
    "tell me about the ",
    "tell me about ",
    "tell me the ",
    "show me the ",
    "show me ",
    "what are the ",
    "what is the ",
    "what are ",
    "what is ",
    "list the ",
    "list ",
    "describe the ",
    "describe ",
    "explain the ",
    "explain ",
    "summarize the ",
    "summarize ",
    "identify the ",
    "identify ",
    "provide the ",
    "provide ",
    "detail the ",
    "detail ",
    "find the ",
    "find ",
    "check the ",
    "check ",
];

/// Stateless query rewriter for follow-up contextualization and multi-aspect decomposition.
///
/// // ARCH: ARCHITECTURE.md §3.2 — Improves multi-turn `AskMyDocs` recall and enumerative coverage
/// // without relying on external LLM calls.
#[derive(Debug, Clone, Copy, Default)]
pub struct QueryRewriter;

impl QueryRewriter {
    /// Rewrites referential or underspecified follow-up questions by appending high-signal topic
    /// terms from `prior_objective` and up to 2 short `active_constraints`, bounded to `<= 320` chars.
    ///
    /// Returns `question.trim().to_string()` unchanged when `prior_objective` is `None`/blank or
    /// when `question` is already a long (`word_count > 8`), self-contained query with no anaphora.
    ///
    /// # Arguments
    /// * `question` - Current user turn question.
    /// * `prior_objective` - Optional prior turn objective or topic sentence.
    /// * `active_constraints` - Optional active conversation constraints (up to 2 used).
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn contextualize_followup_query(
        question: &str,
        prior_objective: Option<&str>,
        active_constraints: &[String],
    ) -> String {
        let trimmed_q = question.trim();
        if trimmed_q.is_empty() {
            return String::new();
        }

        let Some(prior_raw) = prior_objective.map(str::trim).filter(|s| !s.is_empty()) else {
            return trimmed_q.to_string();
        };

        let word_count = trimmed_q.split_whitespace().count();
        let has_anaphora = contains_anaphora_marker(trimmed_q);
        if !has_anaphora && word_count > 8 {
            return trimmed_q.to_string();
        }

        // Collect lowercase tokens already present in the current question so we avoid echoing them.
        let existing_lower: HashSet<String> = trimmed_q
            .to_ascii_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();

        // Extract high-signal topic terms via FtsQueryBuilder while preserving original token casing
        // where possible.
        let high_signal_set: HashSet<String> =
            FtsQueryBuilder::strip_stopwords_preserving_acronyms(prior_raw)
                .into_iter()
                .collect();

        let mut seen_topics = HashSet::new();
        let mut topic_terms = Vec::new();
        for raw_tok in prior_raw
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
        {
            let lower_tok = raw_tok.to_ascii_lowercase();
            if high_signal_set.contains(&lower_tok)
                && !existing_lower.contains(&lower_tok)
                && seen_topics.insert(lower_tok)
            {
                topic_terms.push(raw_tok.to_string());
                if topic_terms.len() >= MAX_TOPIC_TERMS {
                    break;
                }
            }
        }

        let mut constraint_snippets = Vec::new();
        for c in active_constraints {
            let trimmed_c = c.trim();
            if trimmed_c.is_empty() {
                continue;
            }
            let lower_c = trimmed_c.to_ascii_lowercase();
            if trimmed_q.to_ascii_lowercase().contains(&lower_c) {
                continue;
            }
            let clipped = truncate_chars_on_word_boundary(trimmed_c, MAX_CONSTRAINT_CHARS);
            if !clipped.is_empty() {
                constraint_snippets.push(clipped);
                if constraint_snippets.len() >= MAX_ACTIVE_CONSTRAINTS {
                    break;
                }
            }
        }

        if topic_terms.is_empty() && constraint_snippets.is_empty() {
            return truncate_chars_on_word_boundary(trimmed_q, MAX_CONTEXTUALIZED_CHARS);
        }

        let context_parts: Vec<String> =
            match (topic_terms.is_empty(), constraint_snippets.is_empty()) {
                (false, false) => vec![topic_terms.join(" "), constraint_snippets.join("; ")],
                (false, true) => vec![topic_terms.join(" ")],
                (true, false) => vec![constraint_snippets.join("; ")],
                (true, true) => Vec::new(),
            };
        let suffix = format!(" ({})", context_parts.join("; "));
        let combined = format!("{trimmed_q}{suffix}");
        truncate_chars_on_word_boundary(&combined, MAX_CONTEXTUALIZED_CHARS)
    }

    /// Decomposes comparative, audit/diligence, or multi-aspect enumerative questions into focused
    /// subqueries (`2..=3` for general enumerative queries, `2..=4` for structured audit/diligence
    /// queries).
    ///
    /// First delegates to [`OryxTextChunker::extract_comparison_subqueries`]. Next checks structured
    /// audit/diligence lead-ins (e.g. `"Audit our <docs> for A, B, C, and D discrepancies"`),
    /// returning up to 4 concise subqueries. Otherwise detects standard enumerative phrasing
    /// (e.g., `"What are the X, Y, and Z?"`) returning `2..=3` focused subqueries.
    ///
    /// # Arguments
    /// * `query` - Raw user query text.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn decompose_multi_aspect_query(query: &str) -> Option<Vec<String>> {
        if let Some(comp) = OryxTextChunker::extract_comparison_subqueries(query) {
            return Some(comp);
        }

        let trimmed = query.trim();
        if trimmed.is_empty() {
            return None;
        }

        if let Some(audit_subqueries) = decompose_audit_query(trimmed) {
            return Some(audit_subqueries);
        }

        let (lead_in, body_raw, trailing_qmark) = extract_enumerative_lead_in(trimmed)?;
        let items = split_enumerative_items(body_raw, MAX_ENUMERATIVE_SUBQUERIES)?;
        build_unique_subqueries(lead_in, items, trailing_qmark, MAX_ENUMERATIVE_SUBQUERIES)
    }
}

/// Convenience wrapper for [`QueryRewriter::contextualize_followup_query`].
///
/// # Panics
/// Never.
#[must_use]
pub fn contextualize_followup_query(
    question: &str,
    prior_objective: Option<&str>,
    active_constraints: &[String],
) -> String {
    QueryRewriter::contextualize_followup_query(question, prior_objective, active_constraints)
}

/// Convenience wrapper for [`QueryRewriter::decompose_multi_aspect_query`].
///
/// # Panics
/// Never.
#[must_use]
pub fn decompose_multi_aspect_query(query: &str) -> Option<Vec<String>> {
    QueryRewriter::decompose_multi_aspect_query(query)
}

fn contains_anaphora_marker(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    for phrase in ANAPHORA_PHRASES {
        if contains_ascii_phrase(&lower, phrase) {
            return true;
        }
    }
    lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|tok| ANAPHORA_WORDS.contains(&tok))
}

fn contains_ascii_phrase(haystack_lower: &str, needle_lower: &str) -> bool {
    let bytes = haystack_lower.as_bytes();
    let mut start = 0;
    while let Some(rel) = haystack_lower[start..].find(needle_lower) {
        let abs = start + rel;
        let end = abs + needle_lower.len();
        let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn truncate_chars_on_word_boundary(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut end_byte = 0;
    for (idx, (byte_idx, _)) in text.char_indices().enumerate() {
        if idx == max_chars {
            end_byte = byte_idx;
            break;
        }
    }
    let slice = if end_byte == 0 {
        text
    } else {
        &text[..end_byte]
    };
    if let Some(last_space) = slice.rfind(char::is_whitespace) {
        let candidate = slice[..last_space].trim_end();
        if !candidate.is_empty() {
            return candidate.to_string();
        }
    }
    slice.trim_end().to_string()
}

fn extract_enumerative_lead_in(trimmed: &str) -> Option<(&str, &str, bool)> {
    let trailing_qmark = trimmed.ends_with('?');
    let without_punct = trimmed.trim_end_matches(['?', '.', '!']).trim();
    let lower = without_punct.to_ascii_lowercase();

    for marker in ENUMERATIVE_LEAD_INS {
        if lower.starts_with(marker) && without_punct.len() > marker.len() {
            let lead = without_punct[..marker.len()].trim_end();
            let rest = without_punct[marker.len()..].trim();
            if !lead.is_empty() && !rest.is_empty() {
                return Some((lead, rest, trailing_qmark));
            }
        }
    }

    // Also support colon-delimited lead-ins such as "Review the contract for: A, B, and C".
    if let Some(colon_idx) = without_punct.find(':') {
        let lead = without_punct[..=colon_idx].trim();
        let rest = without_punct[colon_idx + 1..].trim();
        if lead.split_whitespace().count() >= 2 && !rest.is_empty() {
            return Some((lead, rest, trailing_qmark));
        }
    }

    None
}

fn build_unique_subqueries(
    lead_in: &str,
    items: Vec<String>,
    trailing_qmark: bool,
    max_items: usize,
) -> Option<Vec<String>> {
    if !(2..=max_items).contains(&items.len()) {
        return None;
    }

    let mut seen = HashSet::new();
    let mut subqueries = Vec::with_capacity(items.len());
    let suffix = if trailing_qmark { "?" } else { "" };

    for item in items {
        if !is_substantive_aspect(&item) {
            return None;
        }
        let key = item.to_ascii_lowercase();
        if !seen.insert(key) {
            return None;
        }
        subqueries.push(format!("{lead_in} {item}{suffix}"));
    }

    if (2..=max_items).contains(&subqueries.len()) {
        Some(subqueries)
    } else {
        None
    }
}

/// Decomposes structured founder/diligence audit queries (up to 4 items) into concise subqueries.
// FIX: G4 — Isolates the primary audit sentence (ignoring trailing instructions such as
// "Flag any missing investor KPIs."), extracts `<metrics_list>` after `" for "` when present,
// strips trailing audit noise from the final item only, and caps at `MAX_AUDIT_SUBQUERIES = 4`.
fn decompose_audit_query(trimmed: &str) -> Option<Vec<String>> {
    for sentence in split_sentences_for_audit(trimmed) {
        let trailing_qmark = sentence.ends_with('?');
        let without_punct = sentence.trim_end_matches(['?', '.', '!']).trim();
        let lower = without_punct.to_ascii_lowercase();

        for marker in AUDIT_LEAD_INS {
            if lower.starts_with(marker) && without_punct.len() > marker.len() {
                let raw_lead = without_punct[..marker.len()].trim_end();
                let verb = normalize_audit_verb(raw_lead);
                let remainder = without_punct[marker.len()..].trim();
                let items = extract_audit_items(remainder)?;
                return build_unique_subqueries(verb, items, trailing_qmark, MAX_AUDIT_SUBQUERIES);
            }
        }
    }
    None
}

fn split_sentences_for_audit(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut sentences = Vec::new();
    let mut start = 0usize;

    for (idx, ch) in text.char_indices() {
        if matches!(ch, '.' | '?' | '!') {
            let next_byte = idx + ch.len_utf8();
            let is_decimal_dot = ch == '.'
                && idx > 0
                && bytes[idx - 1].is_ascii_digit()
                && bytes.get(next_byte).is_some_and(u8::is_ascii_digit);
            let at_end_or_space = next_byte == bytes.len()
                || bytes.get(next_byte).is_some_and(u8::is_ascii_whitespace);
            if !is_decimal_dot && at_end_or_space {
                let seg = text[start..next_byte].trim();
                if !seg.is_empty() {
                    sentences.push(seg);
                }
                start = next_byte;
            }
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        sentences.push(tail);
    }
    sentences
}

fn normalize_audit_verb(raw_lead: &str) -> &str {
    let lower = raw_lead.to_ascii_lowercase();
    for suffix in [" our", " the", " in", " on", " any"] {
        if lower.ends_with(suffix) && raw_lead.len() > suffix.len() {
            return raw_lead[..raw_lead.len() - suffix.len()].trim_end();
        }
    }
    raw_lead
}

fn extract_audit_items(remainder: &str) -> Option<Vec<String>> {
    let lower = remainder.to_ascii_lowercase();
    let mut search_end = lower.len();
    let mut had_multi_item_for_rhs = false;

    // FIX: G4 (M2) — Scan `" for "` right-to-left so a document scope like
    // "Audit our report for clients for ARR, burn, and runway" binds to the metrics list.
    while let Some(for_idx) = lower[..search_end].rfind(" for ") {
        let rhs = remainder[for_idx + " for ".len()..].trim();
        if !rhs.is_empty() {
            let stripped_rhs = strip_trailing_audit_noise(rhs);
            let has_list_separator =
                stripped_rhs.contains(',') || stripped_rhs.to_ascii_lowercase().contains(" and ");
            if has_list_separator {
                had_multi_item_for_rhs = true;
                if let Some(items) = clean_audit_item_list(rhs) {
                    return Some(items);
                }
            }
        }
        search_end = for_idx;
    }

    if had_multi_item_for_rhs {
        return None;
    }

    // Also handle "<audit_lead> A, B, C, and D for discrepancies" where " for " holds trailing tail.
    let direct_body = strip_trailing_for_noise(remainder);
    clean_audit_item_list(direct_body)
}

fn strip_trailing_for_noise(text: &str) -> &str {
    let lower = text.to_ascii_lowercase();
    if let Some(for_idx) = lower.rfind(" for ") {
        let rhs = text[for_idx + " for ".len()..].trim();
        let cleaned_rhs = strip_trailing_audit_noise(rhs);
        if cleaned_rhs.is_empty() || is_generic_audit_placeholder(&cleaned_rhs) {
            return text[..for_idx].trim();
        }
    }
    text.trim()
}

fn clean_audit_item_list(body: &str) -> Option<Vec<String>> {
    let mut items = split_enumerative_items(body, MAX_AUDIT_SUBQUERIES)?;
    if !body.contains(',') && has_imperative_followup_clause(&items) {
        return None;
    }
    if let Some(last) = items.last_mut() {
        let trimmed_last = strip_trailing_audit_noise(last);
        if trimmed_last.is_empty() {
            items.pop();
        } else {
            *last = trimmed_last;
        }
    }
    if !(2..=MAX_AUDIT_SUBQUERIES).contains(&items.len()) {
        return None;
    }
    if items.iter().any(|item| is_generic_audit_placeholder(item)) {
        return None;
    }
    Some(items)
}

/// Returns `true` when any item after the first in a comma-less `" and "` split begins with an
/// imperative follow-up verb (two-step command, not a parallel audit metric list).
fn has_imperative_followup_clause(items: &[String]) -> bool {
    items.iter().skip(1).any(|item| {
        let first_word = item
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        IMPERATIVE_FOLLOWUP_VERBS.contains(&first_word.as_str())
    })
}

fn strip_trailing_audit_noise(item: &str) -> String {
    let mut current = item.trim();
    loop {
        let lower = current.to_ascii_lowercase();
        let mut changed = false;
        for &suffix in AUDIT_TAIL_SUFFIXES {
            if lower == suffix {
                return String::new();
            }
            if lower.ends_with(suffix) {
                let prefix_len = current.len() - suffix.len();
                let boundary_ok = current[..prefix_len]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_whitespace() || matches!(c, ',' | ';' | ':' | '-'));
                if boundary_ok {
                    current = current[..prefix_len]
                        .trim_end_matches(|c: char| {
                            c.is_whitespace() || matches!(c, ',' | ';' | ':')
                        })
                        .trim();
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }
    current.to_string()
}

fn is_generic_audit_placeholder(item: &str) -> bool {
    let lower = item.trim().to_ascii_lowercase();
    GENERIC_AUDIT_PLACEHOLDERS.contains(&lower.as_str())
}

fn split_enumerative_items(body: &str, max_items: usize) -> Option<Vec<String>> {
    let has_comma = body.contains(',');
    let mut raw_parts: Vec<String> = Vec::new();

    if has_comma {
        let comma_parts: Vec<&str> = body
            .split(',')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .collect();
        if comma_parts.len() < 2 {
            return None;
        }
        for (idx, part) in comma_parts.iter().enumerate() {
            let is_last = idx + 1 == comma_parts.len();
            if is_last {
                let stripped = strip_leading_conjunction(part);
                if comma_parts.len() == 2 {
                    let sub = split_on_whole_and(stripped);
                    if sub.len() > 1 {
                        raw_parts.extend(sub);
                        continue;
                    }
                }
                if !stripped.is_empty() {
                    raw_parts.push(stripped.to_string());
                }
            } else {
                raw_parts.push((*part).to_string());
            }
        }
    } else {
        raw_parts = split_on_whole_and(body);
    }

    let cleaned: Vec<String> = raw_parts
        .into_iter()
        .map(|s| {
            s.trim()
                .trim_matches(|c: char| matches!(c, ',' | ';' | ':' | '.' | '?'))
                .trim()
                .to_string()
        })
        .filter(|s| !s.is_empty())
        .collect();

    if (2..=max_items).contains(&cleaned.len()) {
        Some(cleaned)
    } else {
        None
    }
}

fn strip_leading_conjunction(part: &str) -> &str {
    let trimmed = part.trim();
    let lower = trimmed.to_ascii_lowercase();
    for prefix in ["and ", "or ", "& "] {
        if lower.starts_with(prefix) && trimmed.len() > prefix.len() {
            return trimmed[prefix.len()..].trim();
        }
    }
    trimmed
}

fn split_on_whole_and(text: &str) -> Vec<String> {
    let lower = text.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut cursor = 0;

    while let Some(rel) = lower[cursor..].find(" and ") {
        let split_at = cursor + rel;
        let segment = text[cursor..split_at].trim();
        if !segment.is_empty() {
            out.push(segment.to_string());
        }
        cursor = split_at + " and ".len();
    }
    let tail = text[cursor..].trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

fn is_substantive_aspect(item: &str) -> bool {
    let terms = FtsQueryBuilder::strip_stopwords_preserving_acronyms(item);
    !terms.is_empty() && item.chars().filter(|c| c.is_alphanumeric()).count() >= 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contextualize_returns_trimmed_when_no_prior_or_self_contained_long_query() {
        assert_eq!(
            QueryRewriter::contextualize_followup_query("  What is the SLA?  ", None, &[]),
            "What is the SLA?"
        );
        let long_self_contained =
            "What are the exact GDPR data breach notification timelines for processors in Europe?";
        assert_eq!(
            contextualize_followup_query(
                long_self_contained,
                Some("Acme vendor contract termination clauses"),
                &["2026 policy".to_string()],
            ),
            long_self_contained
        );
    }

    #[test]
    fn contextualize_expands_anaphora_and_short_followups_within_320_chars() {
        let constraints = vec![
            "EU jurisdiction".to_string(),
            "Enterprise tier only".to_string(),
            "Third ignored constraint".to_string(),
        ];
        let rewritten = QueryRewriter::contextualize_followup_query(
            "What about their termination notice?",
            Some("Acme SaaS Master Services Agreement liability and renewal"),
            &constraints,
        );
        assert!(rewritten.starts_with("What about their termination notice?"));
        assert!(rewritten.contains("Acme"));
        assert!(rewritten.contains("SaaS"));
        assert!(rewritten.contains("EU jurisdiction"));
        assert!(rewritten.contains("Enterprise tier only"));
        assert!(!rewritten.contains("Third ignored"));
        assert!(rewritten.chars().count() <= 320);

        let very_long_prior = "alpha ".repeat(100);
        let bounded = QueryRewriter::contextualize_followup_query(
            "How about it?",
            Some(&very_long_prior),
            &[],
        );
        assert!(bounded.chars().count() <= 320);
    }

    #[test]
    fn decompose_delegates_comparison_and_splits_enumerative_questions() {
        let comp =
            QueryRewriter::decompose_multi_aspect_query("Compare Section 138 and Section 420?");
        assert!(comp.is_some());
        assert_eq!(comp.unwrap_or_default().len(), 2);

        let enum3 = decompose_multi_aspect_query(
            "What are the termination notice, liability cap, and governing law?",
        );
        assert_eq!(
            enum3,
            Some(vec![
                "What are the termination notice?".to_string(),
                "What are the liability cap?".to_string(),
                "What are the governing law?".to_string(),
            ])
        );

        let enum2 = QueryRewriter::decompose_multi_aspect_query(
            "Explain the indemnification obligations and payment terms",
        );
        assert_eq!(
            enum2,
            Some(vec![
                "Explain the indemnification obligations".to_string(),
                "Explain the payment terms".to_string(),
            ])
        );

        // Single-aspect or 4+ items should not over-split.
        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query("What is the liability cap?"),
            None
        );
        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query("What are A, B, C, and D?"),
            None
        );
    }

    #[test]
    fn decompose_founder_audit_and_diligence_queries_up_to_four_subqueries() {
        let founder_preset = "Audit our pitch deck, financial model, and SAFE/term sheet for ARR, burn, runway, and valuation cap discrepancies. Flag any missing investor KPIs.";
        let preset_subqueries = QueryRewriter::decompose_multi_aspect_query(founder_preset);
        assert_eq!(
            preset_subqueries,
            Some(vec![
                "Audit ARR".to_string(),
                "Audit burn".to_string(),
                "Audit runway".to_string(),
                "Audit valuation cap".to_string(),
            ])
        );
        if let Some(subqueries) = preset_subqueries {
            for sq in &subqueries {
                assert!(
                    FtsQueryBuilder::build_bm25_match_expr(sq).is_some(),
                    "FTS5 query must be non-empty for subquery '{sq}'"
                );
            }
        }

        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query(
                "Reconcile revenue, gross margin, and cash balance across docs",
            ),
            Some(vec![
                "Reconcile revenue".to_string(),
                "Reconcile gross margin".to_string(),
                "Reconcile cash balance".to_string(),
            ])
        );

        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query(
                "Verify the SAFE valuation cap, discount rate, and pro-rata rights",
            ),
            Some(vec![
                "Verify SAFE valuation cap".to_string(),
                "Verify discount rate".to_string(),
                "Verify pro-rata rights".to_string(),
            ])
        );

        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query(
                "Cross-check Q3 ARR and MRR inconsistencies",
            ),
            Some(vec![
                "Cross-check Q3 ARR".to_string(),
                "Cross-check MRR".to_string(),
            ])
        );

        // Negative non-splitting guards
        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query("What are A, B, C, and D?"),
            None
        );
        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query("Audit our ARR"),
            None
        );
        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query(
                "Audit A, B, C, D, and E for discrepancies",
            ),
            None
        );
        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query("Explain why our runway dropped in Q3.",),
            None
        );
    }

    #[test]
    fn decompose_audit_edge_guards_and_unicode_currency() {
        // Comma-less sequential imperatives must NOT split
        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query("Review our policy and submit feedback"),
            None
        );
        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query("Inspect the logs and fix the crash"),
            None
        );

        // Single target after "for" and multi-"for" scope binding
        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query("Audit the contract for compliance"),
            None
        );
        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query(
                "Audit our report for clients for ARR, burn, and runway",
            ),
            Some(vec![
                "Audit ARR".to_string(),
                "Audit burn".to_string(),
                "Audit runway".to_string(),
            ])
        );
        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query("Inspect our API for latency, errors"),
            Some(vec![
                "Inspect latency".to_string(),
                "Inspect errors".to_string(),
            ])
        );

        // "Flag any ..." strips trailing "any" and Unicode currency symbols remain panic-free
        assert_eq!(
            QueryRewriter::decompose_multi_aspect_query("Flag any ARR and MRR discrepancies"),
            Some(vec!["Flag ARR".to_string(), "Flag MRR".to_string()])
        );
        let inr_subqueries = QueryRewriter::decompose_multi_aspect_query(
            "Audit our FY26 deck for ₹ revenue, burn, and runway",
        );
        assert_eq!(
            inr_subqueries,
            Some(vec![
                "Audit ₹ revenue".to_string(),
                "Audit burn".to_string(),
                "Audit runway".to_string(),
            ])
        );
        if let Some(subqueries) = inr_subqueries {
            for sq in &subqueries {
                assert!(FtsQueryBuilder::build_bm25_match_expr(sq).is_some());
            }
        }
    }
}
