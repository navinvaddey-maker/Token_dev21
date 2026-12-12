//! Comparison query decomposition, retrieval deduplication/diversification, and
//! adjacent-chunk context stitching helpers.
//!
//! // ARCH: ARCHITECTURE.md §2.1, §3.1, §6 — Prevents redundant/single-document-skewed
//! // retrieval results, decomposes `compare X vs Y` queries into focused subqueries, and
//! // stitches non-overlapping boundary-safe sentences from `±1` sibling chunks.

use std::collections::{HashMap, HashSet};

use super::table_chunker::is_tabular_line;
use super::OryxTextChunker;
use crate::utils::text::OryxTextMatcher;

const QUERY_STOP_WORDS: &[&str] = &[
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "between",
    "by",
    "compare",
    "difference",
    "differences",
    "for",
    "from",
    "how",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "vs",
    "versus",
    "what",
    "which",
    "with",
];

/// Detects generic comparison phrasing (`compare X and Y`, `compare X with Y`, `X vs Y`,
/// `X versus Y`, `difference(s) between X and Y`) and returns 2 focused subqueries when both
/// sides contain at least one meaningful content word.
///
/// # Panics
/// Never.
#[must_use]
pub fn extract_comparison_subqueries(query: &str) -> Option<Vec<String>> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();

    // 1. `differences between X and Y` / `difference between X and Y` / `compare X and|with Y`
    for marker in ["differences between ", "difference between ", "compare "] {
        if let Some(pos) = find_whole_phrase_offset(&lower, marker) {
            let prefix_raw = trimmed[..pos].trim();
            let rest = trimmed[pos + marker.len()..].trim();
            let split =
                split_comparison_pair(rest, &[" with ", " and ", " versus ", " vs. ", " vs "]);
            if let Some((left, right)) = split {
                return finalize_comparison_pair(prefix_raw, left, right);
            }
        }
    }

    // 2. Standalone `X vs Y` / `X vs. Y` / `X versus Y`
    if let Some((left, right)) = split_comparison_pair(trimmed, &[" versus ", " vs. ", " vs "]) {
        return finalize_comparison_pair("", left, right);
    }

    None
}

/// Deduplicates and diversifies scored retrieval items in descending score order.
///
/// Enforces:
/// - Relative score floor (`score >= top_score * relative_score_floor` when `top_score > 0.0`).
/// - Alphanumeric substring containment and Jaccard token similarity (`>= jaccard_threshold`)
///   redundancy elimination.
/// - Optional `max_per_doc` diversity cap when results span 2 or more distinct documents,
///   backfilling from deferred unique items if fewer than `top_k` unique chunks exist.
///
/// # Arguments
/// * `items` - Candidate retrieval items to rank, deduplicate, and diversify.
/// * `top_k` - Maximum number of items to return.
/// * `jaccard_threshold` - Token Jaccard threshold above which a candidate is treated as duplicate.
/// * `relative_score_floor` - Minimum fraction of the top score required to remain eligible.
/// * `max_per_doc` - Optional per-document cap active when at least 2 documents are present.
/// * `get_text` - Accessor returning chunk text for similarity/containment checks.
/// * `get_doc` - Accessor returning document identifier for diversity capping.
/// * `get_score` - Accessor returning relevance score for descending ordering.
///
/// # Panics
/// Never.
#[allow(clippy::too_many_arguments)] // Explicit Phase 1 signature contract for OryxTextChunker::deduplicate_and_diversify.
pub fn deduplicate_and_diversify<T, FText, FDoc, FScore>(
    mut items: Vec<T>,
    top_k: usize,
    jaccard_threshold: f32,
    relative_score_floor: f32,
    max_per_doc: Option<usize>,
    get_text: FText,
    get_doc: FDoc,
    get_score: FScore,
) -> Vec<T>
where
    FText: Fn(&T) -> &str,
    FDoc: Fn(&T) -> &str,
    FScore: Fn(&T) -> f32,
{
    if items.is_empty() || top_k == 0 {
        return Vec::new();
    }

    items.sort_by(|a, b| get_score(b).total_cmp(&get_score(a)));

    let top_score = get_score(&items[0]);
    let score_floor = if top_score > 0.0 && relative_score_floor > 0.0 {
        top_score * relative_score_floor
    } else {
        f32::NEG_INFINITY
    };

    let eligible: Vec<T> = items
        .into_iter()
        .filter(|item| get_score(item) >= score_floor)
        .collect();
    if eligible.is_empty() {
        return Vec::new();
    }

    let distinct_docs: HashSet<String> = eligible
        .iter()
        .map(|item| get_doc(item).to_string())
        .collect();
    let active_doc_cap = if distinct_docs.len() >= 2 {
        max_per_doc.filter(|&cap| cap > 0)
    } else {
        None
    };

    let mut kept: Vec<T> = Vec::with_capacity(top_k.min(eligible.len()));
    let mut kept_signatures: Vec<(String, Vec<String>)> = Vec::new();
    let mut deferred: Vec<(T, String, Vec<String>)> = Vec::new();
    let mut doc_counts: HashMap<String, usize> = HashMap::new();

    for item in eligible {
        let text = get_text(&item);
        let norm = normalize_alnum(text);
        let tokens = tokenize_dedup_words(text);

        if is_redundant_against_kept(&norm, &tokens, &kept_signatures, jaccard_threshold) {
            continue;
        }

        let doc_key = get_doc(&item).to_string();
        let current_count = *doc_counts.get(&doc_key).unwrap_or(&0);
        if active_doc_cap.is_some_and(|cap| current_count >= cap) {
            deferred.push((item, norm, tokens));
            continue;
        }

        *doc_counts.entry(doc_key).or_insert(0) += 1;
        kept_signatures.push((norm, tokens));
        kept.push(item);
        if kept.len() >= top_k {
            return kept;
        }
    }

    // Backfill from deferred high-scoring unique candidates only when < top_k unique items exist.
    for (item, norm, tokens) in deferred {
        if kept.len() >= top_k {
            break;
        }
        if is_redundant_against_kept(&norm, &tokens, &kept_signatures, jaccard_threshold) {
            continue;
        }
        kept_signatures.push((norm, tokens));
        kept.push(item);
    }

    kept
}

/// Stitches non-overlapping boundary-safe sentences/rows from adjacent `prev` (`chunk_index - 1`)
/// and `next` (`chunk_index + 1`) sibling chunks around `primary` within `max_words`.
///
/// Deduplicates overlapping sentences already contained in `primary` so boundary provisos and
/// exceptions are preserved without repeating overlap windows.
///
/// # Panics
/// Never.
#[must_use]
pub fn stitch_adjacent_context(
    primary: &str,
    prev: Option<&str>,
    next: Option<&str>,
    max_words: usize,
) -> String {
    let mut combined = primary.trim().to_string();
    let mut current_words = combined.split_whitespace().count();
    if current_words >= max_words {
        return combined;
    }
    let mut combined_norm = normalize_alnum(&combined);

    let extract_pieces = |raw: &str| -> Vec<String> {
        let mut pieces = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if is_tabular_line(line) {
                pieces.push(trimmed.to_string());
            } else {
                pieces.extend(OryxTextChunker::split_sentences_boundary_safe(trimmed));
            }
        }
        pieces
    };

    if let Some(next_text) = next {
        for piece in extract_pieces(next_text) {
            let key = normalize_alnum(&piece);
            if key.is_empty() || combined_norm.contains(&key) {
                continue;
            }
            let wc = piece.split_whitespace().count();
            if current_words.saturating_add(wc) > max_words {
                break;
            }
            combined.push('\n');
            combined.push_str(&piece);
            combined_norm.push_str(&key);
            current_words = current_words.saturating_add(wc);
        }
    }

    if let Some(prev_text) = prev {
        let mut prefix_pieces = Vec::new();
        for piece in extract_pieces(prev_text).into_iter().rev() {
            let key = normalize_alnum(&piece);
            if key.is_empty() || combined_norm.contains(&key) {
                continue;
            }
            let wc = piece.split_whitespace().count();
            if current_words.saturating_add(wc) > max_words {
                break;
            }
            combined_norm.push_str(&key);
            current_words = current_words.saturating_add(wc);
            prefix_pieces.push(piece);
        }
        if !prefix_pieces.is_empty() {
            prefix_pieces.reverse();
            combined = format!("{}\n{}", prefix_pieces.join("\n"), combined);
        }
    }

    combined
}

fn find_whole_phrase_offset(haystack_lower: &str, phrase_lower: &str) -> Option<usize> {
    let mut start = 0usize;
    while let Some(rel) = haystack_lower[start..].find(phrase_lower) {
        let abs = start + rel;
        let left_ok = abs == 0
            || !haystack_lower[..abs]
                .chars()
                .next_back()
                .is_some_and(char::is_alphanumeric);
        if left_ok {
            return Some(abs);
        }
        start = abs + 1;
        while start < haystack_lower.len() && !haystack_lower.is_char_boundary(start) {
            start += 1;
        }
    }
    None
}

fn split_comparison_pair<'a>(input: &'a str, separators: &[&str]) -> Option<(&'a str, &'a str)> {
    let lower = input.to_ascii_lowercase();
    for sep in separators {
        if let Some(pos) = lower.find(sep) {
            let left = input[..pos].trim();
            let right = input[pos + sep.len()..].trim();
            if !left.is_empty() && !right.is_empty() {
                return Some((left, right));
            }
        }
    }
    None
}

fn finalize_comparison_pair(
    prefix_raw: &str,
    left_raw: &str,
    right_raw: &str,
) -> Option<Vec<String>> {
    let left_clean = clean_comparison_side(left_raw);
    let right_clean = clean_comparison_side(right_raw);

    if !has_meaningful_content_word(&left_clean) || !has_meaningful_content_word(&right_clean) {
        return None;
    }
    if left_clean.eq_ignore_ascii_case(&right_clean) {
        return None;
    }

    let prefix_clean = clean_comparison_prefix(prefix_raw);
    let q1 = if prefix_clean.is_empty() {
        left_clean
    } else {
        format!("{prefix_clean} {left_clean}")
    };
    let q2 = if prefix_clean.is_empty() {
        right_clean
    } else {
        format!("{prefix_clean} {right_clean}")
    };

    Some(vec![q1, q2])
}

fn clean_comparison_side(raw: &str) -> String {
    raw.trim()
        .trim_end_matches(&['?', '.', '!', ',', ';', ':'][..])
        .trim()
        .to_string()
}

fn clean_comparison_prefix(prefix_raw: &str) -> String {
    let trimmed = prefix_raw
        .trim()
        .trim_end_matches(&[',', ':', '-', ';'][..])
        .trim();
    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "" | "what is"
            | "what is the"
            | "what are"
            | "what are the"
            | "explain"
            | "explain the"
            | "please"
            | "please explain"
            | "please compare"
            | "can you"
            | "could you"
            | "show"
            | "show the"
    ) {
        String::new()
    } else {
        trimmed.to_string()
    }
}

fn has_meaningful_content_word(text: &str) -> bool {
    OryxTextMatcher::tokenize_alphanumeric_words(text)
        .into_iter()
        .any(|w| w.len() >= 2 && !QUERY_STOP_WORDS.contains(&w.as_str()))
}

fn normalize_alnum(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn tokenize_dedup_words(text: &str) -> Vec<String> {
    OryxTextMatcher::tokenize_alphanumeric_words(text)
        .into_iter()
        .filter(|w| w.len() >= 2)
        .collect()
}

fn is_redundant_against_kept(
    cand_norm: &str,
    cand_tokens: &[String],
    kept_signatures: &[(String, Vec<String>)],
    jaccard_threshold: f32,
) -> bool {
    for (kept_norm, kept_tokens) in kept_signatures {
        if !cand_norm.is_empty() && kept_norm.contains(cand_norm) {
            return true;
        }
        if OryxTextMatcher::compute_jaccard_token_similarity(cand_tokens, kept_tokens)
            >= jaccard_threshold
        {
            return true;
        }
    }
    false
}
