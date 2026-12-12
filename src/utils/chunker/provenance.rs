//! Domain-agnostic source provenance and verification status classification.
//!
//! // ARCH: ARCHITECTURE.md §2.1, §3.1, §6 — Infers [`SourceReliability`] and
//! // [`VerificationStatus`] from filename authority markers and unambiguous formal
//! // content phrases without falsely stamping casual prose as `Primary`/`Verified`.

use crate::rag::types::{SourceReliability, VerificationStatus};
use crate::utils::text::OryxTextMatcher;

/// Strong authoritative cues allowed when inspecting the source filename/path.
const FILE_PRIMARY_PROVENANCE_HINTS: &[&str] = &[
    "act",
    "statute",
    "code",
    "contract",
    "agreement",
    "msa",
    "nda",
    "10-k",
    "10-q",
    "audited",
    "filing",
    "rfc",
    "spec",
    "judgment",
    "order",
    "executed",
    "signed",
    "policy",
    "textbook",
    "syllabus",
];

/// Unambiguous formal markers required when inferring `Primary` provenance from chunk body
/// content alone, avoiding false positives on generic English words (`"act"`, `"code"`,
/// `"policy"`, `"order"`).
const CONTENT_PRIMARY_PROVENANCE_HINTS: &[&str] = &[
    "hereby agrees",
    "executed on",
    "audited financial",
    "form 10-k",
    "form 10-q",
    "pursuant to section",
    "enacted by",
    "witnesseth",
    "indemnification",
    "governing law",
    "rfc ",
];

/// Secondary/derivative document cues (summaries, notes, drafts, decks, commentary).
const SECONDARY_PROVENANCE_HINTS: &[&str] = &[
    "summary",
    "notes",
    "commentary",
    "guide",
    "draft",
    "review",
    "deck",
    "slides",
    "memo",
    "blog",
    "overview",
    "digest",
];

/// Stateless source provenance classifier.
#[derive(Debug, Clone, Copy, Default)]
pub struct OryxProvenanceClassifier;

impl OryxProvenanceClassifier {
    /// Infers generic, domain-agnostic [`SourceReliability`] and [`VerificationStatus`] from
    /// filename and chunk content cues.
    ///
    /// Filename cues recognize authoritative document naming (`act`, `statute`, `contract`,
    /// `agreement`, `msa`, `nda`, `10-k`, `10-q`, `audited`, `filing`, `rfc`, `spec`,
    /// `judgment`, `order`, `executed`, `signed`, `policy`, `code`), while content-only primary
    /// classification requires unambiguous formal phrases so casual prose such as
    /// `"we need to act on our code policy"` is not falsely marked `Primary`/`Verified`.
    ///
    /// # Arguments
    /// * `source_file` - Filename or relative path of the originating document.
    /// * `content` - Normalized chunk body text.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn infer_source_provenance(
        source_file: &str,
        content: &str,
    ) -> (SourceReliability, VerificationStatus) {
        let file_lower = source_file.to_ascii_lowercase();
        let content_lower = content.to_ascii_lowercase();

        let pending_verification = content_lower.contains("[verify]")
            || content_lower.contains("verify:")
            || OryxTextMatcher::contains_whole_word_or_phrase(&content_lower, "pending appeal")
            || OryxTextMatcher::contains_whole_word_or_phrase(&content_lower, "under appeal")
            || OryxTextMatcher::contains_whole_word_or_phrase(
                &content_lower,
                "subject to verification",
            )
            || OryxTextMatcher::contains_whole_word_or_phrase(&content_lower, "unverified")
            || OryxTextMatcher::contains_whole_word_or_phrase(&content_lower, "tbd")
            || OryxTextMatcher::contains_whole_word_or_phrase(&content_lower, "draft");

        let file_has_secondary = SECONDARY_PROVENANCE_HINTS
            .iter()
            .any(|hint| OryxTextMatcher::contains_whole_word_or_phrase(&file_lower, hint));
        let file_has_primary = FILE_PRIMARY_PROVENANCE_HINTS
            .iter()
            .any(|hint| OryxTextMatcher::contains_whole_word_or_phrase(&file_lower, hint));

        let content_has_secondary = SECONDARY_PROVENANCE_HINTS
            .iter()
            .any(|hint| OryxTextMatcher::contains_whole_word_or_phrase(&content_lower, hint));
        let content_has_primary = CONTENT_PRIMARY_PROVENANCE_HINTS
            .iter()
            .any(|hint| matches_content_primary_hint(&content_lower, hint));

        // Secondary hints in the filename (e.g. `contract_summary.pdf`) take precedence over
        // primary topic words in the filename; otherwise primary cues establish Primary reliability.
        let reliability = if file_has_secondary {
            SourceReliability::Secondary
        } else if file_has_primary {
            SourceReliability::Primary
        } else if content_has_secondary && !content_has_primary {
            SourceReliability::Secondary
        } else if content_has_primary {
            SourceReliability::Primary
        } else if content_has_secondary {
            SourceReliability::Secondary
        } else {
            SourceReliability::Unverified
        };

        let verification = if pending_verification {
            VerificationStatus::PendingVerification
        } else if reliability == SourceReliability::Primary {
            VerificationStatus::Verified
        } else {
            VerificationStatus::Unverified
        };

        (reliability, verification)
    }
}

/// Free-function alias for [`OryxProvenanceClassifier::infer_source_provenance`].
///
/// # Panics
/// Never.
#[inline]
#[must_use]
pub fn infer_source_provenance(
    source_file: &str,
    content: &str,
) -> (SourceReliability, VerificationStatus) {
    OryxProvenanceClassifier::infer_source_provenance(source_file, content)
}

/// Matches a formal content primary marker on word/phrase boundaries, preserving trailing
/// space significance for `"rfc "`.
fn matches_content_primary_hint(content_lower: &str, hint: &str) -> bool {
    if hint.ends_with(' ') {
        let mut start = 0usize;
        while let Some(rel_idx) = content_lower[start..].find(hint) {
            let abs_idx = start + rel_idx;
            let left_ok =
                abs_idx == 0 || !content_lower.as_bytes()[abs_idx - 1].is_ascii_alphanumeric();
            if left_ok {
                return true;
            }
            start = abs_idx + 1;
            while start < content_lower.len() && !content_lower.is_char_boundary(start) {
                start += 1;
            }
        }
        false
    } else {
        OryxTextMatcher::contains_whole_word_or_phrase(content_lower, hint)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_casual_prose_with_generic_words_is_not_stamped_primary() {
        let (rel, ver) = infer_source_provenance(
            "team_update.txt",
            "We need to act on our code policy and order new laptops.",
        );
        assert_eq!(rel, SourceReliability::Unverified);
        assert_eq!(ver, VerificationStatus::Unverified);
    }

    #[test]
    fn test_unambiguous_formal_content_markers_infer_primary_verified() {
        for sample in [
            "The Seller hereby agrees to deliver all schedules at closing.",
            "This agreement was executed on January 15, 2026.",
            "See the audited financial statements attached hereto.",
            "Disclosed in Form 10-K for fiscal year 2025.",
            "Pursuant to Section 4.2, Seller shall notify Buyer.",
            "Enacted by the General Assembly in regular session.",
            "WITNESSETH: In consideration of the mutual covenants herein.",
            "Indemnification obligations survive termination for three years.",
            "Governing law shall be the State of Delaware.",
            "Clients MUST comply with RFC 9110 header semantics.",
        ] {
            let (rel, ver) = infer_source_provenance("upload_01.txt", sample);
            assert_eq!(rel, SourceReliability::Primary, "sample={sample}");
            assert_eq!(ver, VerificationStatus::Verified, "sample={sample}");
        }
    }

    #[test]
    fn test_filename_hints_and_secondary_override() {
        assert_eq!(
            infer_source_provenance("statute_act.pdf", "Plain clause text."),
            (SourceReliability::Primary, VerificationStatus::Verified)
        );
        assert_eq!(
            infer_source_provenance("contract_summary.docx", "Draft overview [VERIFY]."),
            (
                SourceReliability::Secondary,
                VerificationStatus::PendingVerification
            )
        );
    }
}
