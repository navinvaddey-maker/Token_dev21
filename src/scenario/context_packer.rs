//! Document-flow context packing and discourse/exception-pair preservation.
//!
//! // ARCH: ARCHITECTURE.md §2.1, §3.1 — Eliminates Lost-in-the-Middle fragmentation by
//! // grouping retrieved chunks by originating document (highest-scoring document first) and
//! // sorting chunks inside each document in natural `(page_number, chunk_index)` reading order,
//! // while preventing sentence pruning from severing leading clauses from subsequent
//! // `however` / `except` / `unless` / `provided that` carve-outs.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::types::RagChunk;

/// Discourse, exception, and carve-out markers that materially qualify an immediately
/// preceding sentence and must be preserved alongside it.
const DISCOURSE_EXCEPTION_MARKERS: &[&str] = &[
    "however",
    "except",
    "unless",
    "provided that",
    "subject to",
    "notwithstanding",
    "excluding",
    "but ",
    "conversely",
    "in contrast",
    "nevertheless",
    "on the other hand",
    "save for",
];

/// Stateless context ordering and exception-pair preservation utility for Scenario & Ask RAG.
#[derive(Debug, Clone, Copy, Default)]
pub struct ContextPacker;

impl ContextPacker {
    /// Groups `chunks` by originating document (`document_id` or `source_file`), orders document
    /// groups by their highest-scoring chunk descending, and orders chunks within each document
    /// ascending by `(page_number, chunk_index)` to preserve natural reading order.
    ///
    /// # Arguments
    /// * `chunks` - Retrieved [`RagChunk`] items to reorder for LLM prompt assembly.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn order_chunks_by_document_flow(chunks: Vec<RagChunk>) -> Vec<RagChunk> {
        if chunks.len() <= 1 {
            return chunks;
        }

        struct DocGroup {
            first_seen: usize,
            max_score: f32,
            items: Vec<(usize, RagChunk)>,
        }

        let mut groups: HashMap<String, DocGroup> = HashMap::new();
        for (orig_idx, chunk) in chunks.into_iter().enumerate() {
            let doc_key = resolve_document_group_key(&chunk, orig_idx);
            let score = chunk
                .metadata
                .as_ref()
                .and_then(|m| m.similarity_score)
                .filter(|s| !s.is_nan())
                .unwrap_or(0.0);

            let entry = groups.entry(doc_key).or_insert_with(|| DocGroup {
                first_seen: orig_idx,
                max_score: score,
                items: Vec::new(),
            });
            if score.total_cmp(&entry.max_score).is_gt() {
                entry.max_score = score;
            }
            entry.items.push((orig_idx, chunk));
        }

        let mut ordered_groups: Vec<DocGroup> = groups.into_values().collect();
        ordered_groups.sort_by(|a, b| {
            b.max_score
                .total_cmp(&a.max_score)
                .then_with(|| a.first_seen.cmp(&b.first_seen))
        });

        let mut result = Vec::with_capacity(ordered_groups.iter().map(|g| g.items.len()).sum());
        for mut group in ordered_groups {
            group.items.sort_by(|(idx_a, a), (idx_b, b)| {
                let key_a = intra_doc_sort_key(a, *idx_a);
                let key_b = intra_doc_sort_key(b, *idx_b);
                key_a.cmp(&key_b)
            });
            for (_, chunk) in group.items {
                result.push(chunk);
            }
        }
        result
    }

    /// Returns sorted sentence indices containing every valid index in `selected_indices` plus
    /// `idx + 1` whenever `sentences[idx + 1]` begins with a discourse, exception, or carve-out
    /// marker (`however`, `except`, `unless`, `provided that`, `subject to`, `notwithstanding`,
    /// `excluding`, `but `, `conversely`, `in contrast`, `nevertheless`, `on the other hand`,
    /// `save for`).
    ///
    /// # Arguments
    /// * `sentences` - Ordered slice of boundary-safe sentences from a chunk or passage.
    /// * `selected_indices` - Indices initially selected by salience or lexical scoring.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn preserve_discourse_exception_pairs(
        sentences: &[String],
        selected_indices: &HashSet<usize>,
    ) -> Vec<usize> {
        let mut out: BTreeSet<usize> = BTreeSet::new();
        for &idx in selected_indices {
            if idx < sentences.len() {
                out.insert(idx);
                if let Some(next_sent) = sentences.get(idx + 1) {
                    if starts_with_discourse_exception_marker(next_sent) {
                        out.insert(idx + 1);
                    }
                }
            }
        }
        out.into_iter().collect()
    }
}

/// Free-function alias for [`ContextPacker::order_chunks_by_document_flow`].
///
/// # Panics
/// Never.
#[inline]
#[must_use]
pub fn order_chunks_by_document_flow(chunks: Vec<RagChunk>) -> Vec<RagChunk> {
    ContextPacker::order_chunks_by_document_flow(chunks)
}

/// Free-function alias for [`ContextPacker::preserve_discourse_exception_pairs`].
///
/// # Panics
/// Never.
#[inline]
#[must_use]
pub fn preserve_discourse_exception_pairs(
    sentences: &[String],
    selected_indices: &HashSet<usize>,
) -> Vec<usize> {
    ContextPacker::preserve_discourse_exception_pairs(sentences, selected_indices)
}

fn resolve_document_group_key(chunk: &RagChunk, fallback_idx: usize) -> String {
    if let Some(meta) = chunk.metadata.as_ref() {
        if let Some(doc_id) = meta
            .document_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return format!("doc:{doc_id}");
        }
        let source = meta.source_file.trim();
        if !source.is_empty() {
            return format!("src:{source}");
        }
    }
    format!("anon:{fallback_idx}")
}

fn intra_doc_sort_key(chunk: &RagChunk, orig_idx: usize) -> (u32, i64, usize) {
    match chunk.metadata.as_ref() {
        Some(meta) => (
            meta.page_number.unwrap_or(u32::MAX),
            meta.chunk_index.unwrap_or(i64::MAX),
            orig_idx,
        ),
        None => (u32::MAX, i64::MAX, orig_idx),
    }
}

fn starts_with_discourse_exception_marker(sentence: &str) -> bool {
    let trimmed_lower = sentence
        .trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, '"' | '\'' | '(' | '[' | '“' | '‘')
        })
        .to_ascii_lowercase();
    if trimmed_lower.is_empty() {
        return false;
    }
    for marker in DISCOURSE_EXCEPTION_MARKERS {
        if marker.ends_with(' ') {
            let bare = marker.trim_end();
            if trimmed_lower.starts_with(marker)
                || trimmed_lower == bare
                || trimmed_lower.starts_with(&format!("{bare},"))
                || trimmed_lower.starts_with(&format!("{bare};"))
            {
                return true;
            }
        } else if let Some(rest) = trimmed_lower.strip_prefix(marker) {
            if rest.chars().next().is_none_or(|c| !c.is_alphanumeric()) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ChunkMetadata;

    fn make_chunk(
        doc_id: Option<&str>,
        source_file: &str,
        page_number: Option<u32>,
        chunk_index: Option<i64>,
        score: f32,
        content: &str,
    ) -> RagChunk {
        RagChunk {
            domain_tag: "legal".to_string(),
            content: content.to_string(),
            metadata: Some(ChunkMetadata {
                page_number,
                source_file: source_file.to_string(),
                similarity_score: Some(score),
                chunk_index,
                document_id: doc_id.map(str::to_string),
                ..ChunkMetadata::default()
            }),
        }
    }

    #[test]
    fn test_order_chunks_by_document_flow_groups_and_sorts_naturally() {
        let chunks = vec![
            make_chunk(Some("doc_b"), "b.pdf", Some(5), Some(8), 0.72, "b p5 c8"),
            make_chunk(Some("doc_a"), "a.pdf", Some(3), Some(4), 0.65, "a p3 c4"),
            make_chunk(Some("doc_b"), "b.pdf", Some(1), Some(2), 0.91, "b p1 c2"),
            make_chunk(Some("doc_a"), "a.pdf", Some(2), Some(3), 0.80, "a p2 c3"),
            make_chunk(Some("doc_b"), "b.pdf", Some(5), Some(7), 0.55, "b p5 c7"),
        ];

        let ordered = ContextPacker::order_chunks_by_document_flow(chunks);
        let contents: Vec<&str> = ordered.iter().map(|c| c.content.as_str()).collect();
        // `doc_b` has max score 0.91 > `doc_a` 0.80, so `doc_b` comes first in natural
        // (page, chunk_index) order, followed by `doc_a` in natural (page, chunk_index) order.
        assert_eq!(
            contents,
            vec!["b p1 c2", "b p5 c7", "b p5 c8", "a p2 c3", "a p3 c4"]
        );
    }

    #[test]
    fn test_order_chunks_by_document_flow_falls_back_to_source_file() {
        let chunks = vec![
            make_chunk(None, "msa.pdf", Some(4), Some(5), 0.60, "page 4"),
            make_chunk(None, "addendum.pdf", Some(1), Some(0), 0.70, "addendum"),
            make_chunk(None, "msa.pdf", Some(1), Some(1), 0.88, "page 1"),
        ];
        let ordered = ContextPacker::order_chunks_by_document_flow(chunks);
        let contents: Vec<&str> = ordered.iter().map(|c| c.content.as_str()).collect();
        assert_eq!(contents, vec!["page 1", "page 4", "addendum"]);
    }

    #[test]
    fn test_preserve_discourse_exception_pairs_pulls_in_carve_outs() {
        let sentences = vec![
            "Seller shall indemnify Buyer for all third-party claims.".to_string(),
            "However, indemnification excludes losses caused by Buyer negligence.".to_string(),
            "Notice shall be delivered in writing.".to_string(),
            "Unless otherwise agreed, fees are due within thirty days.".to_string(),
            "Button colors are defined in Appendix B.".to_string(),
            "But late payments incur 1.5% monthly interest.".to_string(),
        ];

        let mut selected = HashSet::new();
        selected.insert(0);
        selected.insert(2);
        selected.insert(4);

        let result = ContextPacker::preserve_discourse_exception_pairs(&sentences, &selected);
        // 0 -> pulls in 1 ("However..."); 2 -> pulls in 3 ("Unless..."); 4 -> pulls in 5 ("But ...")
        assert_eq!(result, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_preserve_discourse_exception_pairs_avoids_word_prefix_false_positives() {
        let sentences = vec![
            "First statement.".to_string(),
            "Butter and buttons are excluded from scope.".to_string(),
            "Second statement.".to_string(),
            "Exceptional circumstances do not apply here.".to_string(),
            "Third statement.".to_string(),
            "Provided that Buyer gives 10 days notice, cure applies.".to_string(),
        ];
        let mut selected = HashSet::new();
        selected.insert(0);
        selected.insert(2);
        selected.insert(4);

        let result = ContextPacker::preserve_discourse_exception_pairs(&sentences, &selected);
        // "Butter..." does not match "but "; "Exceptional..." does not match "except";
        // "Provided that..." DOES match!
        assert_eq!(result, vec![0, 2, 4, 5]);
    }
}
