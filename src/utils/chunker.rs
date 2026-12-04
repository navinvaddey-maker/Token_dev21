//! Generic boundary-aware document chunking, provenance inference, comparison query
//! decomposition, and MMR/Jaccard result diversification (`OryxTextChunker`).
//!
//! // ARCH: ARCHITECTURE.md §2.1, §3.1, §6 — Shared across Cloud RAG (`src/rag/ingest.rs`,
//! // `src/rag/store.rs`, `src/rag/retriever.rs`) and Own Data Local RAG (`src/rag/local.rs`)
//! // to eliminate mid-sentence/mid-citation cuts, preserve tables and section headings,
//! // infer source reliability/verification provenance, and prevent redundant/skewed retrieval.

use std::collections::{HashMap, HashSet};

use crate::rag::types::{SourceReliability, VerificationStatus};
use crate::utils::text::OryxTextMatcher;

/// Configurable sizing and filtering bounds for [`OryxTextChunker::chunk_pages`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkingOptions {
    /// Target word budget per chunk (calibrated for `all-MiniLM-L6-v2` ~256/512 token window).
    pub target_words: usize,
    /// Hard upper word budget before forcing a boundary flush (unless a single sentence exceeds it).
    pub max_words: usize,
    /// Maximum trailing words carried as sentence-aligned overlap into the next chunk on a page.
    pub overlap_words: usize,
    /// Threshold below which page-header/footer/separator boilerplate stubs are dropped.
    pub min_chunk_words: usize,
}

impl Default for ChunkingOptions {
    fn default() -> Self {
        Self {
            target_words: 200,
            max_words: 260,
            overlap_words: 32,
            min_chunk_words: 12,
        }
    }
}

/// Output chunk draft produced by [`OryxTextChunker::chunk_pages`] prior to embedding/persistence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkDraft {
    /// 1-based page number from the input `pages` slice.
    pub page_number: u32,
    /// Sequential 0-based chunk index across the entire document.
    pub chunk_index: usize,
    /// Normalized boundary-aligned chunk content (preserving table/paragraph newlines).
    pub content: String,
    /// Active section heading detected on or before this chunk, if any.
    pub section_title: Option<String>,
    /// Inclusive UTF-8 byte offset within the originating page string.
    pub char_offset_start: usize,
    /// Exclusive UTF-8 byte offset within the originating page string.
    pub char_offset_end: usize,
    /// Whitespace word count of `content`.
    pub word_count: usize,
    /// Automatically inferred source reliability tier.
    pub source_reliability: SourceReliability,
    /// Automatically inferred verification status.
    pub verification_status: VerificationStatus,
}

/// Stateless boundary-aware chunking, provenance, comparison splitting, and diversification utility.
#[derive(Debug, Clone, Copy, Default)]
pub struct OryxTextChunker;

/// Internal atomic unit (prose sentence or table row) carrying exact page byte offsets.
#[derive(Debug, Clone)]
struct AtomicUnit {
    text: String,
    word_count: usize,
    section_title: Option<String>,
    byte_start: usize,
    byte_end: usize,
    paragraph_id: usize,
    is_table_row: bool,
}

/// A word token extracted from a raw line along with its byte span in the source page string.
#[derive(Debug, Clone, Copy)]
struct LineWord<'a> {
    text: &'a str,
    byte_start: usize,
    byte_end: usize,
}

const ABBREVIATIONS_WITH_DOT: &[&str] = &[
    "sec.", "art.", "no.", "v.", "vs.", "rs.", "dr.", "mr.", "mrs.", "ms.", "inc.", "ltd.",
    "corp.", "co.", "vol.", "ch.", "p.", "pp.", "e.g.", "i.e.", "etc.", "u.s.", "u.k.", "fig.",
    "eq.", "ref.", "cl.", "para.", "sub.",
];

const PRIMARY_PROVENANCE_HINTS: &[&str] = &[
    "act",
    "statute",
    "code",
    "contract",
    "agreement",
    "msa",
    "nda",
    "policy",
    "audited",
    "10-k",
    "10-q",
    "filing",
    "spec",
    "rfc",
    "textbook",
    "syllabus",
    "executed",
    "signed",
    "judgment",
    "order",
];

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

const TITLE_CASE_SMALL_WORDS: &[&str] = &[
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "per",
    "the", "to", "via", "vs", "with",
];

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

impl OryxTextChunker {
    /// Splits extracted document `pages` into boundary-aware [`ChunkDraft`] records while
    /// preserving paragraphs, sentences, citations, tabular rows, active section titles, exact
    /// page offsets, and inferred source provenance.
    ///
    /// # Arguments
    /// * `pages` - Extracted per-page text strings (1-based page numbers correspond to `idx + 1`).
    /// * `source_file` - Filename or relative path used for provenance heuristics.
    /// * `opts` - Word-budget, overlap, and boilerplate filtering bounds.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn chunk_pages(
        pages: &[String],
        source_file: &str,
        opts: &ChunkingOptions,
    ) -> Vec<ChunkDraft> {
        let target_words = opts.target_words.max(1);
        let max_words = opts.max_words.max(target_words);
        let min_chunk_words = opts.min_chunk_words;

        let mut drafts = Vec::new();
        let mut active_section: Option<String> = None;

        for (page_idx, page_text) in pages.iter().enumerate() {
            if page_text.trim().is_empty() {
                continue;
            }
            let page_number = u32::try_from(page_idx.saturating_add(1)).unwrap_or(u32::MAX);
            let units = parse_page_into_units(page_text, &mut active_section);
            if units.is_empty() {
                continue;
            }

            let mut page_chunks = pack_units_into_chunks(
                &units,
                page_number,
                source_file,
                &ChunkingOptions {
                    target_words,
                    max_words,
                    overlap_words: opts.overlap_words,
                    min_chunk_words,
                },
            );
            drafts.append(&mut page_chunks);
        }

        for (idx, draft) in drafts.iter_mut().enumerate() {
            draft.chunk_index = idx;
        }
        drafts
    }

    /// Infers generic, domain-agnostic [`SourceReliability`] and [`VerificationStatus`] from
    /// filename and chunk content cues.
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
        let file_has_primary = PRIMARY_PROVENANCE_HINTS
            .iter()
            .any(|hint| OryxTextMatcher::contains_whole_word_or_phrase(&file_lower, hint));

        let content_has_secondary = SECONDARY_PROVENANCE_HINTS
            .iter()
            .any(|hint| OryxTextMatcher::contains_whole_word_or_phrase(&content_lower, hint));
        let content_has_primary = PRIMARY_PROVENANCE_HINTS
            .iter()
            .any(|hint| OryxTextMatcher::contains_whole_word_or_phrase(&content_lower, hint));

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
        if let Some((left, right)) = split_comparison_pair(trimmed, &[" versus ", " vs. ", " vs "])
        {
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

    /// Splits `text` into boundary-safe sentences while respecting decimals (`$4.2M`, `99.95%`),
    /// common legal/technical abbreviations (`Sec.`, `Art.`, `No.`, `v.`, `Rs.`, `Dr.`, `e.g.`,
    /// `i.e.`, `et al.`, etc.), numbered prefixes (`1.`, `(a)`), and line breaks.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn split_sentences_boundary_safe(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        for raw_line in text.lines() {
            let trimmed_line = raw_line.trim();
            if trimmed_line.is_empty() {
                continue;
            }
            let tokens: Vec<&str> = trimmed_line.split_whitespace().collect();
            let mut start = 0usize;
            for idx in 0..tokens.len() {
                let prev = idx.checked_sub(1).and_then(|p| tokens.get(p).copied());
                let has_next = idx + 1 < tokens.len();
                if is_sentence_terminal(tokens[idx], prev, has_next) {
                    let sentence = tokens[start..=idx].join(" ");
                    if !sentence.is_empty() {
                        out.push(sentence);
                    }
                    start = idx + 1;
                }
            }
            if start < tokens.len() {
                let tail = tokens[start..].join(" ");
                if !tail.is_empty() {
                    out.push(tail);
                }
            }
        }
        out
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
                    pieces.extend(Self::split_sentences_boundary_safe(trimmed));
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

    /// Formats a zero-LLM contextual provenance header around `content` strictly for embedding
    /// generation while keeping stored chunk text clean for display and `[F#]` citations.
    ///
    /// Produces `[Doc: <name> | Section: <sec> | Page: <p> | Date: <date>]\n<content>`,
    /// omitting any `None`, empty, or whitespace-only fields (and non-positive page numbers).
    /// Returns `content.to_string()` unchanged when no provenance metadata is present.
    ///
    /// // ARCH: ARCHITECTURE.md §3.1 — Contextual chunk headers improve dense retrieval recall
    /// // without polluting user-facing citations.
    ///
    /// # Arguments
    /// * `source_name` - Document filename or relative path.
    /// * `section_title` - Optional active section heading detected during chunking.
    /// * `page_number` - Optional 1-based page number.
    /// * `effective_date` - Optional document effective date string (e.g. `"2026-01-15"`).
    /// * `content` - Clean raw chunk body text.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn format_contextual_embedding_text(
        source_name: &str,
        section_title: Option<&str>,
        page_number: Option<i64>,
        effective_date: Option<&str>,
        content: &str,
    ) -> String {
        let mut parts: Vec<String> = Vec::with_capacity(4);
        let clean_source = source_name.trim();
        if !clean_source.is_empty() {
            parts.push(format!("Doc: {clean_source}"));
        }
        if let Some(sec) = section_title.map(str::trim).filter(|s| !s.is_empty()) {
            parts.push(format!("Section: {sec}"));
        }
        if let Some(page) = page_number.filter(|&p| p > 0) {
            parts.push(format!("Page: {page}"));
        }
        if let Some(date) = effective_date.map(str::trim).filter(|s| !s.is_empty()) {
            parts.push(format!("Date: {date}"));
        }
        if parts.is_empty() {
            content.to_string()
        } else {
            format!("[{}]\n{}", parts.join(" | "), content)
        }
    }
}

/// Parses a single page string into atomic prose sentences and table-row units while tracking
/// raw line headings and exact UTF-8 byte offsets.
fn parse_page_into_units(page_text: &str, active_section: &mut Option<String>) -> Vec<AtomicUnit> {
    let mut units = Vec::new();
    let mut para_words: Vec<LineWord<'_>> = Vec::new();
    let mut para_section: Option<String> = active_section.clone();
    let mut paragraph_id = 0usize;

    let mut byte_cursor = 0usize;
    for raw_segment in page_text.split('\n') {
        let seg_start = byte_cursor;
        let seg_end = seg_start + raw_segment.len();
        byte_cursor = (seg_end + 1).min(page_text.len());

        let line = raw_segment.strip_suffix('\r').unwrap_or(raw_segment);
        let line_trimmed = line.trim();
        if line_trimmed.is_empty() {
            flush_paragraph_words(
                &mut para_words,
                para_section.as_deref(),
                &mut paragraph_id,
                &mut units,
            );
            continue;
        }

        if let Some(heading) = detect_heading_from_raw_line(line) {
            flush_paragraph_words(
                &mut para_words,
                para_section.as_deref(),
                &mut paragraph_id,
                &mut units,
            );
            *active_section = Some(heading);
            para_section.clone_from(active_section);
            // Include the heading line itself in units so heading keywords remain searchable.
            let leading_ws = line.len() - line.trim_start().len();
            let trailing_ws = line.len() - line.trim_end().len();
            let clean_start = seg_start + leading_ws;
            let clean_end = (seg_start + line.len()).saturating_sub(trailing_ws);
            let collapsed_heading = line_trimmed
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            let wc = collapsed_heading.split_whitespace().count();
            units.push(AtomicUnit {
                text: collapsed_heading,
                word_count: wc,
                section_title: active_section.clone(),
                byte_start: clean_start,
                byte_end: clean_end.max(clean_start),
                paragraph_id,
                is_table_row: false,
            });
            paragraph_id += 1;
            continue;
        }

        if is_tabular_line(line) {
            flush_paragraph_words(
                &mut para_words,
                para_section.as_deref(),
                &mut paragraph_id,
                &mut units,
            );
            let leading_ws = line.len() - line.trim_start().len();
            let trailing_ws = line.len() - line.trim_end().len();
            let clean_start = seg_start + leading_ws;
            let clean_end = (seg_start + line.len()).saturating_sub(trailing_ws);
            let normalized_row = normalize_table_row(line_trimmed);
            let wc = normalized_row.split_whitespace().count();
            if wc > 0 {
                units.push(AtomicUnit {
                    text: normalized_row,
                    word_count: wc,
                    section_title: active_section.clone(),
                    byte_start: clean_start,
                    byte_end: clean_end.max(clean_start),
                    paragraph_id,
                    is_table_row: true,
                });
            }
            continue;
        }

        if para_words.is_empty() {
            para_section.clone_from(active_section);
        }
        collect_line_words(line, seg_start, &mut para_words);
    }

    flush_paragraph_words(
        &mut para_words,
        para_section.as_deref(),
        &mut paragraph_id,
        &mut units,
    );
    units
}

fn collect_line_words<'a>(line: &'a str, line_byte_start: usize, out: &mut Vec<LineWord<'a>>) {
    let mut word_start: Option<usize> = None;
    for (rel_idx, ch) in line.char_indices() {
        if ch.is_whitespace() {
            if let Some(start) = word_start.take() {
                out.push(LineWord {
                    text: &line[start..rel_idx],
                    byte_start: line_byte_start + start,
                    byte_end: line_byte_start + rel_idx,
                });
            }
        } else if word_start.is_none() {
            word_start = Some(rel_idx);
        }
    }
    if let Some(start) = word_start {
        out.push(LineWord {
            text: &line[start..],
            byte_start: line_byte_start + start,
            byte_end: line_byte_start + line.len(),
        });
    }
}

fn flush_paragraph_words(
    para_words: &mut Vec<LineWord<'_>>,
    section_title: Option<&str>,
    paragraph_id: &mut usize,
    units: &mut Vec<AtomicUnit>,
) {
    if para_words.is_empty() {
        return;
    }

    let mut sent_start = 0usize;
    let total = para_words.len();

    for idx in 0..total {
        let prev = if idx > 0 {
            Some(para_words[idx - 1].text)
        } else {
            None
        };
        let has_next = idx + 1 < total;
        if is_sentence_terminal(para_words[idx].text, prev, has_next) {
            emit_sentence_unit(
                &para_words[sent_start..=idx],
                section_title,
                *paragraph_id,
                units,
            );
            sent_start = idx + 1;
        }
    }

    if sent_start < total {
        emit_sentence_unit(
            &para_words[sent_start..total],
            section_title,
            *paragraph_id,
            units,
        );
    }

    para_words.clear();
    *paragraph_id += 1;
}

fn emit_sentence_unit(
    words: &[LineWord<'_>],
    section_title: Option<&str>,
    paragraph_id: usize,
    units: &mut Vec<AtomicUnit>,
) {
    let (Some(first), Some(last)) = (words.first(), words.last()) else {
        return;
    };
    let text = words.iter().map(|w| w.text).collect::<Vec<_>>().join(" ");
    units.push(AtomicUnit {
        text,
        word_count: words.len(),
        section_title: section_title.map(str::to_string),
        byte_start: first.byte_start,
        byte_end: last.byte_end,
        paragraph_id,
        is_table_row: false,
    });
}

fn is_sentence_terminal(tok: &str, prev_tok: Option<&str>, has_next: bool) -> bool {
    if !has_next {
        return true;
    }
    let core = tok.trim_end_matches(&['"', '\'', ')', ']', '”', '’'][..]);
    if core.is_empty() {
        return false;
    }
    if core.ends_with('!') || core.ends_with('?') {
        return true;
    }
    if !core.ends_with('.') {
        return false;
    }
    // Ellipsis `...` does not force a split mid-sentence.
    if core.ends_with("..") {
        return false;
    }

    let stripped = core
        .trim_start_matches(&['(', '[', '"', '\'', '“', '‘'][..])
        .to_ascii_lowercase();

    // Known citation / title / legal / technical abbreviations.
    if ABBREVIATIONS_WITH_DOT.contains(&stripped.as_str()) {
        return false;
    }
    if stripped == "al."
        && prev_tok.is_some_and(|p| {
            p.trim_matches(|c: char| !c.is_alphabetic())
                .eq_ignore_ascii_case("et")
        })
    {
        return false;
    }

    // Numbered list / section prefixes such as `1.`, `2.`, `1.2.`, `(a).`, `i.`, `ii.`.
    let without_dot = &stripped[..stripped.len() - 1];
    if !without_dot.is_empty()
        && without_dot.len() <= 8
        && without_dot.chars().all(|c| c.is_ascii_digit() || c == '.')
    {
        return false;
    }
    if matches!(
        without_dot,
        "a" | "b" | "c" | "d" | "e" | "i" | "ii" | "iii" | "iv" | "v" | "vi"
    ) {
        return false;
    }

    // Multi-dot alphabetic initialisms such as `a.m.`, `p.m.`, `ph.d.`, `n.b.`, `u.s.`.
    // Currency/quantity decimals ending a sentence like `$4.2M.` still terminate the sentence.
    if without_dot.contains('.')
        && without_dot
            .chars()
            .all(|c| c.is_ascii_alphabetic() || c == '.')
    {
        return false;
    }

    true
}

fn detect_heading_from_raw_line(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.len() < 2 || trimmed.len() >= 90 || is_tabular_line(line) {
        return None;
    }
    if is_page_header_footer_or_separator(trimmed) {
        return None;
    }

    // 1. Markdown `#` heading
    if trimmed.starts_with('#') {
        let stripped = trimmed.trim_start_matches('#').trim();
        if !stripped.is_empty() && stripped.len() < 90 {
            return Some(stripped.split_whitespace().collect::<Vec<_>>().join(" "));
        }
        return None;
    }

    // Reject sentence-like lines ending in terminal sentence punctuation.
    if trimmed.ends_with('.')
        || trimmed.ends_with(',')
        || trimmed.ends_with(';')
        || trimmed.ends_with('?')
        || trimmed.ends_with('!')
    {
        return None;
    }

    if !trimmed.chars().any(char::is_alphabetic) {
        return None;
    }

    let lower = trimmed.to_ascii_lowercase();
    let normalized = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");

    // 2. Explicit structural prefix (`Section ...`, `Article ...`, `Chapter ...`, `Part ...`)
    if ["section ", "article ", "chapter ", "part "]
        .iter()
        .any(|p| lower.starts_with(p))
    {
        return Some(normalized);
    }

    // 3. Numbered heading (`1.2 Title`, `2.1 Indemnification`)
    let mut words = normalized.split_whitespace();
    if let Some(first_word) = words.next() {
        let is_section_num = first_word.contains('.')
            && first_word.len() <= 10
            && first_word.chars().all(|c| c.is_ascii_digit() || c == '.')
            && first_word.chars().any(|c| c.is_ascii_digit());
        if is_section_num && normalized.split_whitespace().count() <= 12 {
            return Some(normalized);
        }
    }

    // 4. Short ALL CAPS or Title Case heading
    let alpha_chars: Vec<char> = normalized.chars().filter(|c| c.is_alphabetic()).collect();
    if alpha_chars.len() >= 3 && alpha_chars.iter().all(|c| c.is_uppercase()) {
        return Some(normalized);
    }

    let word_list: Vec<&str> = normalized.split_whitespace().collect();
    if !word_list.is_empty() && word_list.len() <= 9 {
        let starts_upper = word_list[0].chars().next().is_some_and(char::is_uppercase);
        let all_significant_title_case = word_list.iter().all(|w| {
            let clean = w.trim_matches(|c: char| !c.is_alphanumeric());
            if clean.is_empty() {
                return true;
            }
            if TITLE_CASE_SMALL_WORDS.contains(&clean.to_ascii_lowercase().as_str()) {
                return true;
            }
            clean
                .chars()
                .next()
                .is_some_and(|c| c.is_uppercase() || c.is_ascii_digit())
        });
        if starts_upper && all_significant_title_case && word_list.len() >= 2 {
            return Some(normalized);
        }
    }

    None
}

fn is_tabular_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.matches('|').count() >= 2 || trimmed.contains(" | ") {
        return true;
    }
    if trimmed.contains('\t') && trimmed.split('\t').filter(|s| !s.trim().is_empty()).count() >= 2 {
        return true;
    }
    // Multi-space column-aligned row: >= 2 non-empty segments separated by 3+ consecutive spaces.
    if trimmed.len() >= 8 {
        let cols: Vec<&str> = trimmed
            .split("   ")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if cols.len() >= 2 {
            return true;
        }
    }
    false
}

fn normalize_table_row(trimmed_line: &str) -> String {
    if trimmed_line.contains('\t') {
        trimmed_line
            .split('\t')
            .map(|cell| cell.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect::<Vec<_>>()
            .join("\t")
    } else if trimmed_line.contains('|') {
        trimmed_line
            .split('|')
            .map(|cell| cell.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect::<Vec<_>>()
            .join(" | ")
            .trim()
            .to_string()
    } else {
        trimmed_line
            .split("   ")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|col| col.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect::<Vec<_>>()
            .join(" | ")
    }
}

fn pack_units_into_chunks(
    units: &[AtomicUnit],
    page_number: u32,
    source_file: &str,
    opts: &ChunkingOptions,
) -> Vec<ChunkDraft> {
    let target_words = opts.target_words;
    let max_words = opts.max_words;
    let overlap_words = opts.overlap_words;
    let min_chunk_words = opts.min_chunk_words;
    let mut chunks = Vec::new();
    let mut idx = 0usize;
    let mut prev_tail_start: Option<usize> = None;

    while idx < units.len() {
        let mut current_units: Vec<&AtomicUnit> = Vec::new();
        let mut current_words = 0usize;

        // Carry complete trailing sentences from the previous chunk as overlap when safe.
        if let Some(overlap_start) = prev_tail_start {
            let chunk_section = units[idx].section_title.as_deref();
            for prev_unit in &units[overlap_start..idx] {
                if prev_unit.section_title.as_deref() == chunk_section && !prev_unit.is_table_row {
                    current_words += prev_unit.word_count;
                    current_units.push(prev_unit);
                }
            }
        }

        let start_idx = idx;
        while idx < units.len() {
            let unit = &units[idx];
            let has_primary = idx > start_idx;
            let section_changed = has_primary
                && current_units
                    .last()
                    .is_some_and(|last| last.section_title != unit.section_title);

            if has_primary && section_changed && current_words >= min_chunk_words {
                break;
            }
            if has_primary
                && (current_words + unit.word_count > max_words
                    || (current_words >= min_chunk_words
                        && current_words + unit.word_count > target_words))
            {
                break;
            }

            current_words += unit.word_count;
            current_units.push(unit);
            idx += 1;
        }

        // Compute sentence-aligned overlap window for the next chunk on this page.
        prev_tail_start = if idx < units.len() && overlap_words > 0 {
            let overlap_cap = overlap_words.min(current_words / 2);
            let mut acc = 0usize;
            let mut tail_start = idx;
            for rev_idx in (start_idx..idx).rev() {
                let u = &units[rev_idx];
                if u.is_table_row || acc + u.word_count > overlap_cap {
                    break;
                }
                acc += u.word_count;
                tail_start = rev_idx;
            }
            if tail_start < idx && tail_start > start_idx {
                Some(tail_start)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(draft) =
            build_chunk_draft(&current_units, page_number, source_file, min_chunk_words)
        {
            chunks.push(draft);
        }
    }

    chunks
}

fn build_chunk_draft(
    units: &[&AtomicUnit],
    page_number: u32,
    source_file: &str,
    min_chunk_words: usize,
) -> Option<ChunkDraft> {
    if units.is_empty() {
        return None;
    }

    let mut content = String::new();
    let mut prev_para_id: Option<usize> = None;
    let mut prev_is_table = false;

    for u in units {
        if !content.is_empty() {
            if u.is_table_row && prev_is_table {
                content.push('\n');
            } else if prev_para_id == Some(u.paragraph_id) {
                content.push(' ');
            } else {
                content.push('\n');
            }
        }
        content.push_str(&u.text);
        prev_para_id = Some(u.paragraph_id);
        prev_is_table = u.is_table_row;
    }

    let trimmed = content.trim().to_string();
    let word_count = trimmed.split_whitespace().count();
    if word_count == 0 {
        return None;
    }
    if word_count < min_chunk_words && is_page_header_footer_or_separator(&trimmed) {
        return None;
    }

    let section_title = units.iter().rev().find_map(|u| u.section_title.clone());
    let char_offset_start = units.iter().map(|u| u.byte_start).min().unwrap_or(0);
    let char_offset_end = units.iter().map(|u| u.byte_end).max().unwrap_or(0);
    let (source_reliability, verification_status) =
        OryxTextChunker::infer_source_provenance(source_file, &trimmed);

    Some(ChunkDraft {
        page_number,
        chunk_index: 0,
        content: trimmed,
        section_title,
        char_offset_start,
        char_offset_end,
        word_count,
        source_reliability,
        verification_status,
    })
}

fn is_page_header_footer_or_separator(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    if !trimmed.chars().any(char::is_alphanumeric) {
        return true;
    }
    if trimmed
        .chars()
        .all(|c| c.is_ascii_digit() || c.is_whitespace() || matches!(c, '-' | '/' | '.' | '|'))
    {
        return true;
    }

    let lower = trimmed.to_ascii_lowercase();
    let compact: Vec<&str> = lower.split_whitespace().collect();
    // Matches `"page 4"`, `"page 4 of 12"`, `"p. 4"`, `"pp. 4"`
    if compact.len() <= 5 {
        if let Some(first) = compact.first() {
            if matches!(*first, "page" | "p." | "pp.")
                && compact.get(1).is_some_and(|w| {
                    w.trim_matches(|c: char| !c.is_ascii_digit())
                        .chars()
                        .all(|c| c.is_ascii_digit())
                        && !w.is_empty()
                })
            {
                let rest_ok = compact[2..]
                    .iter()
                    .all(|w| *w == "of" || *w == "/" || w.chars().all(|c| c.is_ascii_digit()));
                if rest_ok {
                    return true;
                }
            }
        }
        if compact.len() == 3
            && matches!(compact[1], "of" | "/")
            && compact[0].chars().all(|c| c.is_ascii_digit())
            && compact[2].chars().all(|c| c.is_ascii_digit())
        {
            return true;
        }
    }

    false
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunk_pages_preserves_sentences_citations_and_decimals() {
        let p1 = concat!(
            "1.2 Liability & Indemnification\n",
            "Under Sec. 138 and Art. 21, e.g. Smith v. State (Rs. 50,000), revenue hit $4.2M at 99.95% SLA. ",
            "Dr. Patel noted Acme Corp. and Beta Ltd. maintained compliance in Fig. 2 and Eq. 1. ",
            "1. Notice must be sent within 30 days. ",
            "(a) Payment is due in 15 days from receipt."
        );
        let opts = ChunkingOptions {
            target_words: 22,
            max_words: 35,
            overlap_words: 8,
            min_chunk_words: 5,
        };
        let chunks = OryxTextChunker::chunk_pages(&[p1.to_string()], "statute_act.pdf", &opts);
        assert!(!chunks.is_empty());

        // Ensure no chunk splits inside `$4.2M`, `99.95%`, `Sec. 138`, or `Smith v. State`.
        let joined: String = chunks
            .iter()
            .map(|c| c.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("$4.2M"));
        assert!(joined.contains("99.95%"));
        assert!(joined.contains("Sec. 138"));
        assert!(joined.contains("Smith v. State"));
        assert!(joined.contains("Rs. 50,000"));
        assert_eq!(
            chunks[0].section_title.as_deref(),
            Some("1.2 Liability & Indemnification")
        );
        assert_eq!(chunks[0].source_reliability, SourceReliability::Primary);
        assert_eq!(chunks[0].verification_status, VerificationStatus::Verified);

        // Offsets remain valid UTF-8 bounds in the original page text.
        for c in &chunks {
            assert!(c.char_offset_start <= c.char_offset_end);
            assert!(c.char_offset_end <= p1.len());
            assert!(p1.is_char_boundary(c.char_offset_start));
            assert!(p1.is_char_boundary(c.char_offset_end));
        }
    }

    #[test]
    fn test_chunk_pages_preserves_tables_and_drops_boilerplate_stubs() {
        let pages = vec![
            "Page 4 of 12".to_string(),
            "---".to_string(),
            "# Pricing Schedule\n| Tier | Cap | Fee |\n| Gold | $100k | 1.5% |\n| Silver | $50k | 2.0% |"
                .to_string(),
            "Termination requires thirty days prior written notice.".to_string(),
        ];
        let chunks = OryxTextChunker::chunk_pages(
            &pages,
            "pricing_summary.docx",
            &ChunkingOptions::default(),
        );
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0]
            .content
            .contains("| Tier | Cap | Fee |\n| Gold | $100k | 1.5% |"));
        assert_eq!(chunks[0].page_number, 3);
        assert_eq!(chunks[0].section_title.as_deref(), Some("Pricing Schedule"));
        assert_eq!(chunks[0].source_reliability, SourceReliability::Secondary);
        assert_eq!(chunks[1].page_number, 4);
        assert!(chunks[1]
            .content
            .contains("Termination requires thirty days"));
    }

    #[test]
    fn test_infer_source_provenance_tiers() {
        let (rel1, ver1) = OryxTextChunker::infer_source_provenance(
            "executed_msa_2026.pdf",
            "The supplier cap equals twelve months of fees.",
        );
        assert_eq!(rel1, SourceReliability::Primary);
        assert_eq!(ver1, VerificationStatus::Verified);

        let (rel2, ver2) = OryxTextChunker::infer_source_provenance(
            "contract_summary.docx",
            "Draft overview of the contract cap [VERIFY].",
        );
        assert_eq!(rel2, SourceReliability::Secondary);
        assert_eq!(ver2, VerificationStatus::PendingVerification);

        let (rel3, ver3) = OryxTextChunker::infer_source_provenance(
            "notes.pdf",
            "General observations without statutory citations.",
        );
        assert_eq!(rel3, SourceReliability::Secondary);
        assert_eq!(ver3, VerificationStatus::Unverified);

        let (rel4, ver4) = OryxTextChunker::infer_source_provenance(
            "upload_01.pdf",
            "Quarterly metrics remained flat across regions.",
        );
        assert_eq!(rel4, SourceReliability::Unverified);
        assert_eq!(ver4, VerificationStatus::Unverified);
    }

    #[test]
    fn test_extract_comparison_subqueries() {
        assert_eq!(
            OryxTextChunker::extract_comparison_subqueries("Compare Section 138 and Section 420?"),
            Some(vec!["Section 138".to_string(), "Section 420".to_string()])
        );
        assert_eq!(
            OryxTextChunker::extract_comparison_subqueries("Acme Corp vs Beta Inc"),
            Some(vec!["Acme Corp".to_string(), "Beta Inc".to_string()])
        );
        assert_eq!(
            OryxTextChunker::extract_comparison_subqueries(
                "What is the difference between Gold Tier and Silver Tier?"
            ),
            Some(vec!["Gold Tier".to_string(), "Silver Tier".to_string()])
        );
        assert_eq!(
            OryxTextChunker::extract_comparison_subqueries("Smith v. State liability"),
            None
        );
        assert_eq!(
            OryxTextChunker::extract_comparison_subqueries("Compare the and a"),
            None
        );
    }

    #[test]
    fn test_deduplicate_and_diversify_enforces_floor_jaccard_and_doc_cap() {
        #[derive(Debug)]
        struct Item {
            id: &'static str,
            doc: &'static str,
            score: f32,
            text: &'static str,
        }

        let items = vec![
            Item {
                id: "a1",
                doc: "doc_a",
                score: 0.95,
                text: "Indemnification cap is twelve months of fees paid.",
            },
            Item {
                id: "a1_dup",
                doc: "doc_a",
                score: 0.92,
                text: "Indemnification cap is twelve months of fees.",
            },
            Item {
                id: "a2",
                doc: "doc_a",
                score: 0.88,
                text: "Confidentiality survival lasts five years post termination.",
            },
            Item {
                id: "a3",
                doc: "doc_a",
                score: 0.85,
                text: "Governing law is Delaware state law.",
            },
            Item {
                id: "b1",
                doc: "doc_b",
                score: 0.70,
                text: "Service uptime SLA guarantees 99.95% monthly availability.",
            },
            Item {
                id: "b_low",
                doc: "doc_b",
                score: 0.10,
                text: "Unrelated low score snippet.",
            },
        ];

        let out = OryxTextChunker::deduplicate_and_diversify(
            items,
            3,
            0.78,
            0.25,
            Some(2),
            |i| i.text,
            |i| i.doc,
            |i| i.score,
        );
        let ids: Vec<&str> = out.iter().map(|i| i.id).collect();
        // `a1_dup` dropped (Jaccard / containment), `a3` deferred due to max_per_doc=2, `b1` promoted!
        assert_eq!(ids, vec!["a1", "a2", "b1"]);
    }

    #[test]
    fn test_split_sentences_boundary_safe_and_stitch_adjacent_context() {
        let sents = OryxTextChunker::split_sentences_boundary_safe(
            "Under Sec. 138 and Art. 21, e.g. Smith v. State, cap is $4.2M. Next sentence applies at 99.95% SLA.",
        );
        assert_eq!(
            sents,
            vec![
                "Under Sec. 138 and Art. 21, e.g. Smith v. State, cap is $4.2M.".to_string(),
                "Next sentence applies at 99.95% SLA.".to_string(),
            ]
        );

        let stitched = OryxTextChunker::stitch_adjacent_context(
            "Primary clause applies for 30 days.",
            Some("Earlier context before primary. Primary clause applies for 30 days."),
            Some("Primary clause applies for 30 days. Proviso: Cap is $100k under Sec. 138."),
            40,
        );
        assert!(stitched.contains("Earlier context before primary."));
        assert!(stitched.contains("Proviso: Cap is $100k under Sec. 138."));
        assert_eq!(
            stitched
                .matches("Primary clause applies for 30 days.")
                .count(),
            1
        );
    }

    #[test]
    fn test_format_contextual_embedding_text_omits_empty_and_preserves_clean_body() {
        let full = OryxTextChunker::format_contextual_embedding_text(
            "msa_2026.pdf",
            Some("2.1 Indemnification"),
            Some(4),
            Some("2026-01-15"),
            "Liability cap is $1M.",
        );
        assert_eq!(
            full,
            "[Doc: msa_2026.pdf | Section: 2.1 Indemnification | Page: 4 | Date: 2026-01-15]\nLiability cap is $1M."
        );

        let partial = OryxTextChunker::format_contextual_embedding_text(
            "notes.md",
            Some("   "),
            Some(2),
            None,
            "Notice period is 30 days.",
        );
        assert_eq!(
            partial,
            "[Doc: notes.md | Page: 2]\nNotice period is 30 days."
        );

        let none_meta = OryxTextChunker::format_contextual_embedding_text(
            "   ",
            None,
            None,
            Some(""),
            "Raw content only.",
        );
        assert_eq!(none_meta, "Raw content only.");
    }
}
