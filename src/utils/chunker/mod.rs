//! Generic boundary-aware document chunking, table sticky-header preservation,
//! provenance inference, comparison query decomposition, and MMR/Jaccard result
//! diversification (`OryxTextChunker`).
//!
//! // ARCH: ARCHITECTURE.md §2.1, §3.1, §6 — Shared across Cloud RAG (`src/rag/ingest.rs`,
//! // `src/rag/store.rs`, `src/rag/retriever.rs`) and Own Data Local RAG (`src/rag/local.rs`)
//! // to eliminate mid-sentence/mid-citation cuts, preserve tables and section headings,
//! // carry cross-page prose overlap, infer source reliability/verification provenance, and
//! // prevent redundant/skewed retrieval.

pub mod diversify;
pub mod provenance;
pub mod table_chunker;

use std::collections::HashMap;

pub use provenance::OryxProvenanceClassifier;
pub use table_chunker::OryxTableChunker;

use crate::rag::types::{SourceReliability, VerificationStatus};
use table_chunker::{is_tabular_line, normalize_table_row};

/// Configurable sizing and filtering bounds for [`OryxTextChunker::chunk_pages`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkingOptions {
    /// Target word budget per chunk (calibrated to stay safely under `all-MiniLM-L6-v2`'s
    /// 256 WordPiece limit even with contextual provenance headers prepended).
    pub target_words: usize,
    /// Hard upper word budget before forcing a boundary flush (unless a single sentence exceeds it).
    pub max_words: usize,
    /// Maximum trailing words carried as sentence-aligned overlap into the next chunk or page.
    pub overlap_words: usize,
    /// Threshold below which page-header/footer/separator boilerplate stubs are dropped.
    pub min_chunk_words: usize,
}

impl Default for ChunkingOptions {
    fn default() -> Self {
        Self {
            target_words: 140,
            max_words: 170,
            overlap_words: 28,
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

/// Internal atomic unit (prose sentence, heading, or table row) carrying exact page byte offsets.
#[derive(Debug, Clone)]
struct AtomicUnit {
    text: String,
    word_count: usize,
    section_title: Option<String>,
    byte_start: usize,
    byte_end: usize,
    paragraph_id: usize,
    is_table_row: bool,
    is_heading: bool,
    table_block_id: Option<usize>,
    is_cross_page_overlap: bool,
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

const TITLE_CASE_SMALL_WORDS: &[&str] = &[
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "per",
    "the", "to", "via", "vs", "with",
];

impl OryxTextChunker {
    /// Splits extracted document `pages` into boundary-aware [`ChunkDraft`] records while
    /// preserving paragraphs, sentences, citations, tabular rows (with sticky headers across
    /// split chunks), active section titles, cross-page prose overlap under the same section,
    /// exact page offsets, and inferred source provenance.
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
        let mut prev_page_tail: Vec<AtomicUnit> = Vec::new();
        let mut prev_page_end_section: Option<String> = None;

        for (page_idx, page_text) in pages.iter().enumerate() {
            if page_text.trim().is_empty() {
                continue;
            }
            let page_number = u32::try_from(page_idx.saturating_add(1)).unwrap_or(u32::MAX);
            let units = parse_page_into_units(page_text, &mut active_section);
            if units.is_empty() {
                continue;
            }

            if is_boilerplate_page(&units, min_chunk_words) {
                continue;
            }

            // Carry trailing prose sentence(s) across page breaks when both pages share the same
            // `active_section` and the next page does not open with a new heading or table.
            let carry_over: Vec<AtomicUnit> = if opts.overlap_words > 0
                && !prev_page_tail.is_empty()
                && units.first().is_some_and(|first| {
                    !first.is_heading
                        && !first.is_table_row
                        && first.section_title == prev_page_end_section
                }) {
                prev_page_tail.clone()
            } else {
                Vec::new()
            };

            let effective_opts = ChunkingOptions {
                target_words,
                max_words,
                overlap_words: opts.overlap_words,
                min_chunk_words,
            };

            let mut page_chunks = pack_units_into_chunks(
                &units,
                &carry_over,
                page_number,
                source_file,
                &effective_opts,
            );

            if !page_chunks.is_empty() && opts.overlap_words > 0 {
                prev_page_tail =
                    collect_cross_page_tail(&units, active_section.as_deref(), opts.overlap_words);
                prev_page_end_section.clone_from(&active_section);
            } else if !page_chunks.is_empty() {
                prev_page_tail.clear();
                prev_page_end_section.clone_from(&active_section);
            }

            drafts.append(&mut page_chunks);
        }

        for (idx, draft) in drafts.iter_mut().enumerate() {
            draft.chunk_index = idx;
        }
        drafts
    }

    /// Infers generic, domain-agnostic [`SourceReliability`] and [`VerificationStatus`] from
    /// filename and chunk content cues via [`OryxProvenanceClassifier`].
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn infer_source_provenance(
        source_file: &str,
        content: &str,
    ) -> (SourceReliability, VerificationStatus) {
        OryxProvenanceClassifier::infer_source_provenance(source_file, content)
    }

    /// Detects generic comparison phrasing (`compare X and Y`, `compare X with Y`, `X vs Y`,
    /// `X versus Y`, `difference(s) between X and Y`) and returns 2 focused subqueries when both
    /// sides contain at least one meaningful content word.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn extract_comparison_subqueries(query: &str) -> Option<Vec<String>> {
        diversify::extract_comparison_subqueries(query)
    }

    /// Deduplicates and diversifies scored retrieval items in descending score order.
    ///
    /// Delegates to [`diversify::deduplicate_and_diversify`].
    ///
    /// # Panics
    /// Never.
    #[allow(clippy::too_many_arguments)] // Explicit Phase 1 signature contract for OryxTextChunker::deduplicate_and_diversify.
    pub fn deduplicate_and_diversify<T, FText, FDoc, FScore>(
        items: Vec<T>,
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
        diversify::deduplicate_and_diversify(
            items,
            top_k,
            jaccard_threshold,
            relative_score_floor,
            max_per_doc,
            get_text,
            get_doc,
            get_score,
        )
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
    /// # Panics
    /// Never.
    #[must_use]
    pub fn stitch_adjacent_context(
        primary: &str,
        prev: Option<&str>,
        next: Option<&str>,
        max_words: usize,
    ) -> String {
        diversify::stitch_adjacent_context(primary, prev, next, max_words)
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

/// Checks whether a parsed page contains only boilerplate header/footer/separator stubs.
fn is_boilerplate_page(units: &[AtomicUnit], min_chunk_words: usize) -> bool {
    let total_words: usize = units.iter().map(|u| u.word_count).sum();
    if total_words >= min_chunk_words {
        return false;
    }
    let joined: String = units
        .iter()
        .map(|u| u.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    is_page_header_footer_or_separator(&joined)
}

/// Collects trailing prose sentence(s) from the end of a page up to `overlap_words`
/// under `active_section` for cross-page carry-over.
fn collect_cross_page_tail(
    units: &[AtomicUnit],
    active_section: Option<&str>,
    overlap_words: usize,
) -> Vec<AtomicUnit> {
    let mut tail = Vec::new();
    let mut acc = 0usize;
    for u in units.iter().rev() {
        if u.is_table_row || u.is_heading || u.section_title.as_deref() != active_section {
            break;
        }
        if acc.saturating_add(u.word_count) > overlap_words {
            break;
        }
        acc = acc.saturating_add(u.word_count);
        let mut cloned = u.clone();
        cloned.paragraph_id = usize::MAX;
        cloned.is_cross_page_overlap = true;
        tail.push(cloned);
    }
    tail.reverse();
    tail
}

/// Parses a single page string into atomic prose sentences, headings, and table-row units
/// while tracking active section headings, table block IDs, and exact UTF-8 byte offsets.
fn parse_page_into_units(page_text: &str, active_section: &mut Option<String>) -> Vec<AtomicUnit> {
    let mut units = Vec::new();
    let mut para_words: Vec<LineWord<'_>> = Vec::new();
    let mut para_section: Option<String> = active_section.clone();
    let mut paragraph_id = 0usize;
    let mut current_table_block_id = 0usize;
    let mut in_table_block = false;

    let mut byte_cursor = 0usize;
    for raw_segment in page_text.split('\n') {
        let seg_start = byte_cursor;
        let seg_end = seg_start + raw_segment.len();
        byte_cursor = (seg_end + 1).min(page_text.len());

        let line = raw_segment.strip_suffix('\r').unwrap_or(raw_segment);
        let line_trimmed = line.trim();
        if line_trimmed.is_empty() {
            in_table_block = false;
            flush_paragraph_words(
                &mut para_words,
                para_section.as_deref(),
                &mut paragraph_id,
                &mut units,
            );
            continue;
        }

        if let Some(heading) = detect_heading_from_raw_line(line) {
            in_table_block = false;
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
                is_heading: true,
                table_block_id: None,
                is_cross_page_overlap: false,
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
            if !in_table_block {
                current_table_block_id += 1;
                in_table_block = true;
            }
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
                    is_heading: false,
                    table_block_id: Some(current_table_block_id),
                    is_cross_page_overlap: false,
                });
            }
            continue;
        }

        in_table_block = false;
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
        is_heading: false,
        table_block_id: None,
        is_cross_page_overlap: false,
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

/// Computes the unit index of the sticky header row for every `table_block_id` present in `units`.
fn compute_table_block_header_indices(units: &[AtomicUnit]) -> HashMap<usize, usize> {
    let mut block_indices: HashMap<usize, Vec<usize>> = HashMap::new();
    for (idx, u) in units.iter().enumerate() {
        if let Some(block_id) = u.table_block_id {
            block_indices.entry(block_id).or_default().push(idx);
        }
    }

    let mut headers = HashMap::new();
    for (block_id, indices) in block_indices {
        let rows: Vec<&str> = indices.iter().map(|&i| units[i].text.as_str()).collect();
        if let Some(rel_idx) = OryxTableChunker::select_sticky_header_index(&rows) {
            if let Some(&abs_idx) = indices.get(rel_idx) {
                headers.insert(block_id, abs_idx);
            }
        }
    }
    headers
}

fn pack_units_into_chunks(
    units: &[AtomicUnit],
    cross_page_overlap: &[AtomicUnit],
    page_number: u32,
    source_file: &str,
    opts: &ChunkingOptions,
) -> Vec<ChunkDraft> {
    let target_words = opts.target_words;
    let max_words = opts.max_words;
    let overlap_words = opts.overlap_words;
    let min_chunk_words = opts.min_chunk_words;
    let table_headers = compute_table_block_header_indices(units);
    let mut chunks = Vec::new();
    let mut idx = 0usize;
    let mut prev_tail_start: Option<usize> = None;

    while idx < units.len() {
        let mut current_units: Vec<(&AtomicUnit, bool)> = Vec::new();
        let mut current_words = 0usize;

        // Prepend cross-page overlap only to the very first chunk on the page.
        if idx == 0 && !cross_page_overlap.is_empty() {
            for overlap_unit in cross_page_overlap {
                current_words += overlap_unit.word_count;
                current_units.push((overlap_unit, true));
            }
        }

        // Carry complete trailing sentences from the previous chunk on this page when safe.
        if let Some(overlap_start) = prev_tail_start {
            let chunk_section = units[idx].section_title.as_deref();
            for prev_unit in &units[overlap_start..idx] {
                if prev_unit.section_title.as_deref() == chunk_section
                    && !prev_unit.is_table_row
                    && !prev_unit.is_heading
                {
                    current_words += prev_unit.word_count;
                    current_units.push((prev_unit, false));
                }
            }
        }

        // Sticky table header: when a table block splits across chunk boundaries, prepend
        // the table block's header row so continuation chunks keep column headers.
        if units[idx].is_table_row {
            if let Some(block_id) = units[idx].table_block_id {
                if let Some(&header_idx) = table_headers.get(&block_id) {
                    if header_idx < idx {
                        let header_unit = &units[header_idx];
                        current_words += header_unit.word_count;
                        current_units.push((header_unit, true));
                    }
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
                    .is_some_and(|(last, _)| last.section_title != unit.section_title);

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
            current_units.push((unit, false));
            idx += 1;
        }

        // Compute sentence-aligned overlap window for the next chunk on this page.
        prev_tail_start = if idx < units.len() && overlap_words > 0 {
            let overlap_cap = overlap_words.min(current_words / 2);
            let mut acc = 0usize;
            let mut tail_start = idx;
            for rev_idx in (start_idx..idx).rev() {
                let u = &units[rev_idx];
                if u.is_table_row || u.is_heading || acc + u.word_count > overlap_cap {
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
    units: &[(&AtomicUnit, bool)],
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

    for (u, _) in units {
        if !content.is_empty() {
            if u.is_table_row && prev_is_table {
                content.push('\n');
            } else if prev_para_id == Some(u.paragraph_id) && !u.is_cross_page_overlap {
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

    let section_title = units
        .iter()
        .rev()
        .find_map(|(u, _)| u.section_title.clone());
    // Exclude cross-page overlap and duplicated sticky-header prefixes when calculating
    // page-local UTF-8 byte offsets so spans stay strictly within the current page string.
    let char_offset_start = units
        .iter()
        .filter(|(u, is_synthetic)| !*is_synthetic && !u.is_cross_page_overlap)
        .map(|(u, _)| u.byte_start)
        .min()
        .unwrap_or(0);
    let char_offset_end = units
        .iter()
        .filter(|(u, is_synthetic)| !*is_synthetic && !u.is_cross_page_overlap)
        .map(|(u, _)| u.byte_end)
        .max()
        .unwrap_or(0);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunking_options_default_track_a_safe_window() {
        let opts = ChunkingOptions::default();
        assert_eq!(opts.target_words, 140);
        assert_eq!(opts.max_words, 170);
        assert_eq!(opts.overlap_words, 28);
        assert_eq!(opts.min_chunk_words, 12);
    }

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
    fn test_chunk_pages_sticky_table_header_on_split() {
        let p1 = concat!(
            "# Fee Schedule\n",
            "| Tier | Monthly Cap | Overage Fee |\n",
            "|---|---|---|\n",
            "| Alpha | $10,000 | 1.25% |\n",
            "| Beta | $25,000 | 1.50% |\n",
            "| Gamma | $50,000 | 1.75% |\n",
            "| Delta | $75,000 | 2.00% |\n",
            "| Epsilon | $100,000 | 2.25% |"
        );
        let opts = ChunkingOptions {
            target_words: 18,
            max_words: 24,
            overlap_words: 6,
            min_chunk_words: 5,
        };
        let chunks = OryxTextChunker::chunk_pages(&[p1.to_string()], "pricing.pdf", &opts);
        assert!(
            chunks.len() >= 2,
            "table should split across multiple chunks"
        );
        for (idx, chunk) in chunks.iter().enumerate() {
            assert!(
                chunk
                    .content
                    .contains("| Tier | Monthly Cap | Overage Fee |"),
                "chunk {idx} missing sticky header: {}",
                chunk.content
            );
        }
    }

    #[test]
    fn test_chunk_pages_cross_page_overlap_carry_over_and_heading_reset() {
        let p1 = concat!(
            "# 1. Indemnification\n",
            "The Seller shall indemnify Buyer against third-party intellectual property claims. ",
            "This obligation survives termination for thirty-six months."
        );
        let p2 = "However, aggregate liability under this section shall not exceed twelve months of fees.";
        let p3 = "# 2. Governing Law\nThis Agreement is governed by Delaware law.";

        let opts = ChunkingOptions {
            target_words: 60,
            max_words: 80,
            overlap_words: 15,
            min_chunk_words: 5,
        };
        let chunks = OryxTextChunker::chunk_pages(
            &[p1.to_string(), p2.to_string(), p3.to_string()],
            "executed_msa.pdf",
            &opts,
        );
        assert_eq!(chunks.len(), 3);
        // Page 2 shares `active_section` ("1. Indemnification") and has no new heading, so
        // Page 1's trailing sentence carries over.
        assert!(
            chunks[1]
                .content
                .contains("This obligation survives termination for thirty-six months."),
            "page 2 should carry cross-page overlap: {}",
            chunks[1].content
        );
        assert!(chunks[1]
            .content
            .contains("aggregate liability under this section"));
        // Byte offsets on Page 2 remain strictly within `p2` bounds.
        assert!(chunks[1].char_offset_end <= p2.len());
        assert!(p2.is_char_boundary(chunks[1].char_offset_start));
        assert!(p2.is_char_boundary(chunks[1].char_offset_end));

        // Page 3 opens with `# 2. Governing Law`, so Page 2's sentence must NOT carry over.
        assert!(!chunks[2]
            .content
            .contains("aggregate liability under this section"));
        assert_eq!(chunks[2].section_title.as_deref(), Some("2. Governing Law"));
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
            "We need to act on our code policy quarterly.",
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
