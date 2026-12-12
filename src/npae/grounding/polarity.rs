//! Deterministic negation-flip and asymmetric entity-role-swap verification (`GAP-42`).
//!
//! // ARCH: ARCHITECTURE.md §5 (GAP-42), §7.2 (Layer 4) — Catches subtle logical inversions
//! // between a generated claim and its cited `[F#]` facts that lexical overlap alone misses:
//! // 1. Negation polarity flips (`"Seller is liable"` vs `"Seller is not liable"`).
//! // 2. Asymmetric directional predicate role swaps (`"Buyer pays Seller $1M"` vs
//! //    `"Seller pays Buyer $1M"`).

use std::collections::HashSet;

use crate::utils::chunker::OryxTextChunker;
use crate::utils::text::OryxTextMatcher;

/// Classification of deterministic polarity or role-reversal contradiction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolarityConflictKind {
    /// Claim and its best-matching cited fact share core content tokens (`>= 2`) while
    /// carrying opposite negation polarity.
    NegationFlip,
    /// Claim reverses the subject and object entities of an asymmetric directional predicate
    /// relative to the cited fact.
    EntityRoleSwap,
}

/// Detected polarity or entity-role conflict between a claim and its cited `[F#]` facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolarityConflict {
    /// Kind of polarity contradiction detected.
    pub kind: PolarityConflictKind,
    /// Human-readable diagnostic explanation identifying the conflicting tokens or roles.
    pub detail: String,
}

/// Stateless deterministic polarity and entity-role verifier.
#[derive(Debug, Clone, Copy, Default)]
pub struct PolarityVerifier;

const NEGATION_CUES: &[&str] = &[
    "not",
    "no",
    "never",
    "none",
    "neither",
    "nor",
    "without",
    "cannot",
    "can't",
    "won't",
    "doesn't",
    "don't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "prohibited",
    "excluded",
    "exempt",
    "uncapped",
    "unlimited",
    "waived",
];

const CONTRAST_GUARD_MARKERS: &[&str] = &["however", "except"];

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "any", "all", "are", "as", "at", "be", "been", "being", "between", "both",
    "by", "can", "could", "did", "do", "does", "during", "each", "every", "for", "from", "had",
    "has", "have", "he", "her", "hers", "him", "his", "if", "in", "into", "is", "it", "its", "may",
    "might", "more", "most", "must", "of", "on", "only", "or", "other", "our", "out", "over",
    "shall", "she", "should", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "under", "until", "upon", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "will", "with", "would", "you",
    "your",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PredicateFamily {
    Pay,
    Indemnify,
    Owe,
    Transfer,
    Grant,
    License,
    Reimburse,
    LiableTo,
}

/// Ordered longest-first within multi-word predicates so `"shall pay"` matches before `"pays"`.
const DIRECTIONAL_PREDICATES: &[(&str, PredicateFamily)] = &[
    ("shall indemnify", PredicateFamily::Indemnify),
    ("shall pay", PredicateFamily::Pay),
    ("transfers to", PredicateFamily::Transfer),
    ("licenses to", PredicateFamily::License),
    ("grants to", PredicateFamily::Grant),
    ("liable to", PredicateFamily::LiableTo),
    ("indemnifies", PredicateFamily::Indemnify),
    ("reimburses", PredicateFamily::Reimburse),
    ("pays", PredicateFamily::Pay),
    ("owes", PredicateFamily::Owe),
];

impl PolarityVerifier {
    /// Checks whether `claim` and its best-matching cited fact share core content tokens
    /// (`>= 2` overlapping non-stopword content terms) while having opposite negation polarity.
    ///
    /// Avoids false positives when both `claim` and the best-matching fact are negated, when
    /// both are affirmative, or when both `claim` and the best-matching fact explicitly carry a
    /// contrast/exception marker (`"however"`, `"except"`).
    ///
    /// # Arguments
    /// * `claim` - Claim text or table-row answer produced by a downstream LLM.
    /// * `cited_facts` - Fact strings corresponding to the `[F#]` citations on `claim`.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn detect_negation_flip(claim: &str, cited_facts: &[&str]) -> Option<PolarityConflict> {
        let claim_trimmed = claim.trim();
        if claim_trimmed.is_empty() || cited_facts.is_empty() {
            return None;
        }

        let claim_content = extract_core_content_tokens(claim_trimmed);
        if claim_content.len() < 2 {
            return None;
        }

        // Select the best-matching cited fact by shared core content token count, breaking ties
        // by Jaccard similarity.
        let mut best_match: Option<(usize, f32, &str)> = None;
        for &fact in cited_facts {
            let fact_content = extract_core_content_tokens(fact);
            if fact_content.len() < 2 {
                continue;
            }
            let shared_count = claim_content.intersection(&fact_content).count();
            if shared_count < 2 {
                continue;
            }
            let union_count = claim_content.union(&fact_content).count();
            #[allow(clippy::cast_precision_loss)]
            let jaccard = if union_count == 0 {
                0.0
            } else {
                shared_count as f32 / union_count as f32
            };
            let is_better = match best_match {
                None => true,
                Some((best_shared, best_jacc, _)) => {
                    shared_count > best_shared
                        || (shared_count == best_shared && jaccard.total_cmp(&best_jacc).is_gt())
                }
            };
            if is_better {
                best_match = Some((shared_count, jaccard, fact));
            }
        }

        let (shared_count, _, best_fact) = best_match?;

        // FIX: M-3 — Only suppress polarity flips when BOTH the claim and the best-matching cited
        // fact contain a contrast/exception marker, preventing `"however ..."` bypasses.
        let claim_lower = claim_trimmed.to_ascii_lowercase();
        let fact_lower = best_fact.to_ascii_lowercase();
        let claim_has_contrast = CONTRAST_GUARD_MARKERS
            .iter()
            .any(|m| OryxTextMatcher::contains_whole_word_or_phrase(&claim_lower, m));
        let fact_has_contrast = CONTRAST_GUARD_MARKERS
            .iter()
            .any(|m| OryxTextMatcher::contains_whole_word_or_phrase(&fact_lower, m));
        if claim_has_contrast && fact_has_contrast {
            return None;
        }

        let claim_negated = has_negation_cue(claim_trimmed);
        let fact_negated = has_negation_cue(best_fact);

        if claim_negated == fact_negated {
            return None;
        }

        let fact_content = extract_core_content_tokens(best_fact);
        let mut shared_terms: Vec<&str> = claim_content
            .intersection(&fact_content)
            .map(String::as_str)
            .collect();
        shared_terms.sort_unstable();

        Some(PolarityConflict {
            kind: PolarityConflictKind::NegationFlip,
            detail: format!(
                "negation polarity mismatch (claim_negated={claim_negated}, fact_negated={fact_negated}) across {shared_count} shared terms [{}]",
                shared_terms.join(", ")
            ),
        })
    }

    /// Checks asymmetric directional predicates (`pays`, `shall pay`, `indemnifies`,
    /// `shall indemnify`, `owes`, `transfers to`, `grants to`, `licenses to`, `reimburses`,
    /// `liable to`) by comparing subject-side entities before the verb against object-side
    /// entities after the verb in `claim` vs its best-matching cited fact.
    ///
    /// Flags [`PolarityConflictKind::EntityRoleSwap`] when subject and object entities are
    /// reversed (e.g. `"Buyer pays Seller $1M"` vs `"Seller pays Buyer $1M"`).
    ///
    /// # Arguments
    /// * `claim` - Claim text or table-row answer produced by a downstream LLM.
    /// * `cited_facts` - Fact strings corresponding to the `[F#]` citations on `claim`.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn detect_entity_role_swap(claim: &str, cited_facts: &[&str]) -> Option<PolarityConflict> {
        let claim_clauses = extract_directional_clauses(claim);
        if claim_clauses.is_empty() || cited_facts.is_empty() {
            return None;
        }

        let fact_clauses: Vec<DirectionalClause> = cited_facts
            .iter()
            .flat_map(|fact| extract_directional_clauses(fact))
            .collect();
        if fact_clauses.is_empty() {
            return None;
        }

        for c_clause in &claim_clauses {
            // Find the best-matching fact clauses sharing the same predicate family.
            let mut best_score = 0usize;
            let mut same_family_matches: Vec<&DirectionalClause> = Vec::new();

            for f_clause in &fact_clauses {
                if f_clause.family != c_clause.family {
                    continue;
                }
                let total_overlap = count_total_entity_overlap(c_clause, f_clause);
                if total_overlap == 0 {
                    continue;
                }
                if total_overlap > best_score {
                    best_score = total_overlap;
                    same_family_matches.clear();
                    same_family_matches.push(f_clause);
                } else if total_overlap == best_score {
                    same_family_matches.push(f_clause);
                }
            }

            if same_family_matches.is_empty() {
                continue;
            }

            // If any equally best-matching clause supports the exact same subject/object alignment,
            // do not flag a swap.
            let has_aligned_support = same_family_matches
                .iter()
                .any(|f| is_role_aligned(c_clause, f));
            if has_aligned_support {
                continue;
            }

            for f_clause in same_family_matches {
                if let Some(detail) = detect_swapped_roles(c_clause, f_clause) {
                    return Some(PolarityConflict {
                        kind: PolarityConflictKind::EntityRoleSwap,
                        detail,
                    });
                }
            }
        }

        None
    }
}

/// Free-function alias for [`PolarityVerifier::detect_negation_flip`].
///
/// # Panics
/// Never.
#[inline]
#[must_use]
pub fn detect_negation_flip(claim: &str, cited_facts: &[&str]) -> Option<PolarityConflict> {
    PolarityVerifier::detect_negation_flip(claim, cited_facts)
}

/// Free-function alias for [`PolarityVerifier::detect_entity_role_swap`].
///
/// # Panics
/// Never.
#[inline]
#[must_use]
pub fn detect_entity_role_swap(claim: &str, cited_facts: &[&str]) -> Option<PolarityConflict> {
    PolarityVerifier::detect_entity_role_swap(claim, cited_facts)
}

#[derive(Debug, Clone)]
struct DirectionalClause {
    predicate: &'static str,
    family: PredicateFamily,
    subj_tokens: HashSet<String>,
    obj_tokens: HashSet<String>,
}

fn extract_polarity_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'' && c != '’')
        .map(|raw| raw.trim_matches(|c: char| c == '\'' || c == '’' || c == '-'))
        .filter(|t| !t.is_empty())
        .map(|t| t.replace('’', "'").to_ascii_lowercase())
        .collect()
}

fn has_negation_cue(text: &str) -> bool {
    let is_trim_edge = |c: char| c == '\'' || c == '’' || c == '-';
    let is_sep = |c: char| !c.is_alphanumeric() && c != '-' && c != '\'' && c != '’';

    let mut seg_start: Option<usize> = None;
    let check_segment = |start: usize, end: usize| -> bool {
        let raw = &text[start..end];
        let trimmed_start = raw.trim_start_matches(is_trim_edge);
        let trimmed = trimmed_start.trim_end_matches(is_trim_edge);
        if trimmed.is_empty() {
            return false;
        }
        let tok_end = start + (raw.len() - trimmed_start.len()) + trimmed.len();
        let norm = trimmed.replace('’', "'").to_ascii_lowercase();

        // FIX: M-3 — Do not treat ordinal/citation abbreviations like `"No. 138"` or
        // `"Reg. No. 5"` (`"no."` + whitespace + ASCII digit) as negation cues.
        if norm == "no" {
            let after = &text[tok_end..];
            if let Some(after_dot) = after.strip_prefix('.') {
                let after_ws = after_dot.trim_start_matches(char::is_whitespace);
                let had_ws = after_ws.len() < after_dot.len();
                if had_ws && after_ws.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                    return false;
                }
            }
        }

        NEGATION_CUES.contains(&norm.as_str())
    };

    for (idx, ch) in text.char_indices() {
        if is_sep(ch) {
            if let Some(start) = seg_start.take() {
                if check_segment(start, idx) {
                    return true;
                }
            }
        } else if seg_start.is_none() {
            seg_start = Some(idx);
        }
    }
    if let Some(start) = seg_start {
        if check_segment(start, text.len()) {
            return true;
        }
    }
    false
}

fn extract_core_content_tokens(text: &str) -> HashSet<String> {
    extract_polarity_tokens(text)
        .into_iter()
        .filter(|tok| {
            tok.len() >= 2
                && !STOPWORDS.contains(&tok.as_str())
                && !NEGATION_CUES.contains(&tok.as_str())
        })
        .collect()
}

fn extract_entity_tokens(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '-')
        .map(|raw| raw.trim_matches('-'))
        .filter(|t| !t.is_empty())
        .filter_map(|raw| {
            let lower = raw.to_ascii_lowercase();
            // Keep uppercase single-letter entity tags (`Party A`, `Party B`) while filtering
            // lowercase single-letter articles (`a`) and standard stopwords.
            let is_single_upper_tag = raw.len() == 1 && raw.chars().all(|c| c.is_ascii_uppercase());
            if !is_single_upper_tag && (lower.len() < 2 || STOPWORDS.contains(&lower.as_str())) {
                return None;
            }
            Some(lower)
        })
        .collect()
}

fn extract_directional_clauses(text: &str) -> Vec<DirectionalClause> {
    let mut clauses = Vec::new();
    for sentence in OryxTextChunker::split_sentences_boundary_safe(text) {
        for raw_sub in sentence.split(';') {
            let sub = raw_sub.trim();
            if sub.is_empty() {
                continue;
            }
            let sub_lower = sub.to_ascii_lowercase();
            for &(pred, family) in DIRECTIONAL_PREDICATES {
                if let Some(pos) = find_whole_phrase_position(&sub_lower, pred) {
                    let subj_raw = &sub[..pos];
                    let obj_raw = &sub[pos + pred.len()..];
                    let subj_tokens = extract_entity_tokens(subj_raw);
                    let obj_tokens = extract_entity_tokens(obj_raw);
                    if !subj_tokens.is_empty() && !obj_tokens.is_empty() {
                        clauses.push(DirectionalClause {
                            predicate: pred,
                            family,
                            subj_tokens,
                            obj_tokens,
                        });
                    }
                    break;
                }
            }
        }
    }
    clauses
}

fn find_whole_phrase_position(haystack_lower: &str, needle: &str) -> Option<usize> {
    let bytes = haystack_lower.as_bytes();
    let n_bytes = needle.as_bytes();
    if n_bytes.is_empty() || n_bytes.len() > bytes.len() {
        return None;
    }
    let is_word_char = |b: u8| b.is_ascii_alphanumeric();
    let mut start = 0usize;
    while let Some(rel) = haystack_lower[start..].find(needle) {
        let abs = start + rel;
        let end = abs + n_bytes.len();
        let left_ok = abs == 0 || !is_word_char(bytes[abs - 1]);
        let right_ok = end == bytes.len() || !is_word_char(bytes[end]);
        if left_ok && right_ok {
            return Some(abs);
        }
        start = abs + 1;
        while start < haystack_lower.len() && !haystack_lower.is_char_boundary(start) {
            start += 1;
        }
    }
    None
}

fn distinct_side_tokens(primary: &HashSet<String>, opposite: &HashSet<String>) -> HashSet<String> {
    primary.difference(opposite).cloned().collect()
}

fn count_total_entity_overlap(a: &DirectionalClause, b: &DirectionalClause) -> usize {
    let a_all: HashSet<&String> = a.subj_tokens.union(&a.obj_tokens).collect();
    let b_all: HashSet<&String> = b.subj_tokens.union(&b.obj_tokens).collect();
    a_all.intersection(&b_all).count()
}

fn is_role_aligned(claim: &DirectionalClause, fact: &DirectionalClause) -> bool {
    let c_subj = distinct_side_tokens(&claim.subj_tokens, &claim.obj_tokens);
    let c_obj = distinct_side_tokens(&claim.obj_tokens, &claim.subj_tokens);
    let f_subj = distinct_side_tokens(&fact.subj_tokens, &fact.obj_tokens);
    let f_obj = distinct_side_tokens(&fact.obj_tokens, &fact.subj_tokens);

    let aligned_subj = c_subj.intersection(&f_subj).count();
    let aligned_obj = c_obj.intersection(&f_obj).count();
    let swap_s2o = c_subj.intersection(&f_obj).count();
    let swap_o2s = c_obj.intersection(&f_subj).count();

    aligned_subj > 0 && aligned_obj > 0 && (aligned_subj + aligned_obj) >= (swap_s2o + swap_o2s)
}

fn detect_swapped_roles(claim: &DirectionalClause, fact: &DirectionalClause) -> Option<String> {
    let c_subj = distinct_side_tokens(&claim.subj_tokens, &claim.obj_tokens);
    let c_obj = distinct_side_tokens(&claim.obj_tokens, &claim.subj_tokens);
    let f_subj = distinct_side_tokens(&fact.subj_tokens, &fact.obj_tokens);
    let f_obj = distinct_side_tokens(&fact.obj_tokens, &fact.subj_tokens);

    let aligned_subj = c_subj.intersection(&f_subj).count();
    let swap_s2o: Vec<&str> = c_subj.intersection(&f_obj).map(String::as_str).collect();
    let swap_o2s: Vec<&str> = c_obj.intersection(&f_subj).map(String::as_str).collect();

    // FIX: Compare swapped entity overlap against `aligned_subj` rather than `aligned_subj + aligned_obj`,
    // because trailing non-entity object phrases (e.g. `"$1M on closing"`, `"exclusive rights"`)
    // remain on the object side in both clauses even when subject and recipient entities are swapped.
    if swap_s2o.len() > aligned_subj && swap_o2s.len() > aligned_subj {
        let mut s2o_sorted = swap_s2o;
        let mut o2s_sorted = swap_o2s;
        s2o_sorted.sort_unstable();
        o2s_sorted.sort_unstable();
        Some(format!(
            "entity role reversal across `{}` vs `{}`: claim subject [{}] appears as fact object, and claim object [{}] appears as fact subject",
            claim.predicate,
            fact.predicate,
            s2o_sorted.join(", "),
            o2s_sorted.join(", ")
        ))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_negation_flip_flags_opposite_polarity() {
        let conflict = PolarityVerifier::detect_negation_flip(
            "Seller is liable for consequential damages.",
            &["Seller is not liable for consequential damages under this agreement."],
        );
        assert!(conflict.is_some());
        if let Some(c) = conflict {
            assert_eq!(c.kind, PolarityConflictKind::NegationFlip);
        }

        let contraction_conflict = PolarityVerifier::detect_negation_flip(
            "Buyer can terminate the license for convenience.",
            &["Buyer can't terminate the license for convenience during the initial term."],
        );
        assert!(contraction_conflict.is_some());

        let uncapped_conflict = PolarityVerifier::detect_negation_flip(
            "Indemnification liability cap is $500,000.",
            &["Indemnification liability cap is unlimited for IP claims."],
        );
        assert!(uncapped_conflict.is_some());
    }

    #[test]
    fn test_detect_negation_flip_avoids_false_positives() {
        // Both negated -> no flip.
        assert_eq!(
            PolarityVerifier::detect_negation_flip(
                "Seller is not liable for consequential damages.",
                &["Seller shall never be liable for consequential damages."],
            ),
            None
        );

        // Both affirmative -> no flip.
        assert_eq!(
            PolarityVerifier::detect_negation_flip(
                "Seller shall indemnify Buyer for IP claims.",
                &["Seller shall indemnify Buyer against third-party IP claims."],
            ),
            None
        );

        // Explicit contrast in BOTH claim and best-matching fact ("however" / "except") -> suppressed.
        assert_eq!(
            PolarityVerifier::detect_negation_flip(
                "Seller is liable for direct damages; however, consequential damages are excluded.",
                &["Seller is liable for direct damages, except consequential damages."],
            ),
            None
        );
        assert_eq!(
            PolarityVerifier::detect_negation_flip(
                "Damages are covered except consequential damages which are not included.",
                &["Direct damages are covered; however, consequential damages are omitted."],
            ),
            None
        );

        // "No. <digit>" abbreviations ("No. 138", "Reg. No. 5") are NOT negation cues.
        assert_eq!(
            PolarityVerifier::detect_negation_flip(
                "Regulation No. 138 applies to municipal bond disclosures.",
                &["Regulation 138 applies to municipal bond disclosures."],
            ),
            None
        );
        assert_eq!(
            PolarityVerifier::detect_negation_flip(
                "Reg. No. 5 governs quarterly filings.",
                &["Rule 5 governs quarterly filings."],
            ),
            None
        );

        // Unrelated high-overlap check: best-matching fact matches polarity; unrelated fact does not trigger.
        assert_eq!(
            PolarityVerifier::detect_negation_flip(
                "Buyer pays annual maintenance fees.",
                &[
                    "Buyer pays annual maintenance fees on January 1.",
                    "Seller does not pay installation fees."
                ],
            ),
            None
        );
    }

    #[test]
    fn test_detect_negation_flip_rejects_ungrounded_however_bypass_and_flags_no_dot_with_not() {
        // Appending "however ..." to a flipped claim must NOT suppress verification when the
        // cited fact has no contrast/exception marker.
        let bypass_attempt = PolarityVerifier::detect_negation_flip(
            "Seller is liable for consequential damages; however, please review.",
            &["Seller is not liable for consequential damages under this agreement."],
        );
        assert!(
            matches!(
                bypass_attempt,
                Some(PolarityConflict {
                    kind: PolarityConflictKind::NegationFlip,
                    ..
                })
            ),
            "Appending 'however ...' without fact-side contrast must not bypass negation detection"
        );

        // "No. 5" ignored as negation cue, while genuine "not" still triggers NegationFlip.
        let genuine_flip = PolarityVerifier::detect_negation_flip(
            "Reg. No. 5 does not govern quarterly filings.",
            &["Reg. No. 5 governs quarterly filings."],
        );
        assert!(matches!(
            genuine_flip,
            Some(PolarityConflict {
                kind: PolarityConflictKind::NegationFlip,
                ..
            })
        ));
    }

    #[test]
    fn test_detect_entity_role_swap_flags_reversed_parties() {
        let conflict = PolarityVerifier::detect_entity_role_swap(
            "Buyer pays Seller $1M on closing.",
            &["Seller pays Buyer $1M on closing."],
        );
        assert!(conflict.is_some());
        if let Some(c) = conflict {
            assert_eq!(c.kind, PolarityConflictKind::EntityRoleSwap);
        }

        let party_ab_conflict = PolarityVerifier::detect_entity_role_swap(
            "Party A shall indemnify Party B for breach.",
            &["Party B indemnifies Party A for breach."],
        );
        assert!(party_ab_conflict.is_some());

        let transfers_conflict = PolarityVerifier::detect_entity_role_swap(
            "Licensor grants to Licensee exclusive rights.",
            &["Licensee grants to Licensor exclusive rights."],
        );
        assert!(transfers_conflict.is_some());
    }

    #[test]
    fn test_detect_entity_role_swap_avoids_false_positives() {
        // Same direction, different amount -> no entity swap.
        assert_eq!(
            PolarityVerifier::detect_entity_role_swap(
                "Buyer pays Seller $2M on closing.",
                &["Buyer shall pay Seller $1M on closing."],
            ),
            None
        );

        // Distinct predicates (Buyer pays Seller vs Seller indemnifies Buyer) -> no swap.
        assert_eq!(
            PolarityVerifier::detect_entity_role_swap(
                "Buyer pays Seller $1M.",
                &["Seller indemnifies Buyer for IP claims."],
            ),
            None
        );
    }
}
