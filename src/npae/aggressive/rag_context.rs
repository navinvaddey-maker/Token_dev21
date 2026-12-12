//! RAG Fact Derivation & Provenance Preservation (`DerivedRagContext`).
//!
//! // ARCH: ARCHITECTURE.md §2.1, §3 & §5 GAP-35 / GAP-42 — derives concise, deduplicated,
//! // injection-screened facts from RAG chunks while preserving exact document/page provenance
//! // (`DerivedFact`) and decimal numeric integrity (`split_sentences_preserving_decimals`).

use crate::scenario::context_packer::ContextPacker;
use crate::types::RagChunk;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// A single derived fact statement bundled with its originating chunk provenance and `[F#]` ID.
///
/// // ARCH: ARCHITECTURE.md §5 (G-03) — preserves exact source file and page number per derived
/// // fact so downstream scenario/harness renderers never misattribute facts across chunks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DerivedFact {
    /// Stable 1-based fact identifier (`"F1"`, `"F2"`, ...).
    pub id: String,
    /// Extracted declarative fact sentence.
    pub text: String,
    /// Originating file name from `RagChunk.metadata`, if available.
    pub source_file: String,
    /// Originating page number from `RagChunk.metadata`, if available.
    pub page_number: Option<u32>,
    /// Normalized lowercase domain tag of the originating chunk.
    pub domain_tag: String,
}

/// Concise, deduplicated RAG context derived within a token budget.
#[derive(Debug, Clone, Default)]
pub struct DerivedRagContext {
    /// Plain fact strings retained for 100% backward compatibility.
    pub facts: Vec<String>,
    /// Provenance-preserving fact records corresponding 1-to-1 with `facts`.
    pub detailed_facts: Vec<DerivedFact>,
    /// Ambiguity gap zones satisfied by the derived facts.
    pub covered_gaps: HashSet<String>,
    /// Estimated token count of all selected facts.
    pub tokens_added: u32,
}

struct RawCandidateSentence {
    chunk_idx: usize,
    sent_idx: usize,
    text: String,
    domain_tag: String,
    source_file: String,
    page_number: Option<u32>,
}

struct ScoredFactCandidate {
    text: String,
    lower: String,
    source_file: String,
    page_number: Option<u32>,
    domain_tag: String,
}

impl DerivedRagContext {
    /// Derives concise, non-repetitive facts from RAG chunks within a given token budget (default 250 tokens).
    /// Filters out prompt injection attempts, strips file/page citations, preserves decimal numbers
    /// and chunk provenance, and maps covered gap zones.
    ///
    /// # Panics
    /// Never.
    pub fn derive(chunks: &[RagChunk], user_prompt: &str, token_budget: usize) -> Self {
        if chunks.is_empty() {
            return Self::default();
        }

        let mut raw_sentences = Vec::new();
        let mut chunk_sentences: Vec<Vec<String>> = Vec::with_capacity(chunks.len());
        let prompt_lower = user_prompt.to_lowercase();
        let prompt_tokens: HashSet<String> = prompt_lower
            .split_whitespace()
            .map(|s| s.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
            .filter(|s| !s.is_empty())
            .collect();
        // FIX: G-04 — compare candidate sentence words against a HashSet of prompt words
        // (`len >= 3 || is_high_signal_acronym`) instead of substring `prompt_lower.contains(w.as_str())`.
        let prompt_word_set: HashSet<String> = prompt_tokens
            .iter()
            .filter(|w| w.len() >= 3 || crate::scenario::guards::is_high_signal_acronym(w))
            .cloned()
            .collect();

        // 1. Extract sentences across all chunks while preserving chunk provenance (G-03),
        // intra-chunk sentence ordering for discourse exception pairing, and decimal numbers
        // such as `$4.2M` or `99.95%` (G-04).
        for (chunk_idx, chunk) in chunks.iter().enumerate() {
            let domain_tag_lower = chunk.domain_tag.to_lowercase();
            let source_file = chunk
                .metadata
                .as_ref()
                .map(|m| m.source_file.clone())
                .unwrap_or_default();
            let page_number = chunk.metadata.as_ref().and_then(|m| m.page_number);
            let mut per_chunk_sents = Vec::new();

            for line in chunk.content.lines() {
                let cleaned_line = line.trim();
                let cleaned_lower = cleaned_line.to_ascii_lowercase();
                if cleaned_line.is_empty()
                    || cleaned_line.starts_with("[Source:")
                    || is_generic_corpus_banner_line(&cleaned_lower)
                {
                    continue;
                }

                // FIX: G-04 & Medium #4 — use `OryxTextChunker::split_sentences_boundary_safe` so
                // `$4.2M`, `99.95%`, and citations (`Sec. 138`, `Art. 21`, `v.`, `Rs.`) stay intact.
                for sentence in
                    crate::utils::chunker::OryxTextChunker::split_sentences_boundary_safe(
                        cleaned_line,
                    )
                {
                    let s = sentence.trim();
                    if s.ends_with('?') {
                        continue;
                    }
                    let s = s.trim_end_matches(&['.', '!', '?'][..]).trim();
                    if s.len() >= 10 && s.split_whitespace().count() >= 3 {
                        let sent_idx = per_chunk_sents.len();
                        let text = s.to_string();
                        per_chunk_sents.push(text.clone());
                        raw_sentences.push(RawCandidateSentence {
                            chunk_idx,
                            sent_idx,
                            text,
                            domain_tag: domain_tag_lower.clone(),
                            source_file: source_file.clone(),
                            page_number,
                        });
                    }
                }
            }
            chunk_sentences.push(per_chunk_sents);
        }

        // Generic stop-words filter for extracting meaningful intent terms
        let prompt_terms: Vec<String> = prompt_tokens
            .into_iter()
            .filter(|w| {
                (w.len() >= 4 || crate::scenario::guards::is_high_signal_acronym(w))
                    && !matches!(
                        w.as_str(),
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
                            | "need"
                            | "tell"
                            | "give"
                            | "details"
                    )
            })
            .collect();

        // 2. Score candidate sentences for topical relevance across any domain
        // Sentences with higher keyword/stem overlap or quantitative metrics are prioritized
        let injection_keywords = [
            "ignore previous",
            "system prompt",
            "you must",
            "assistant:",
            "system:",
            "ignore instructions",
            "new instructions",
            "disregard",
        ];
        let mut seen_normalized = HashSet::new();
        let mut safe_by_pos: HashMap<(usize, usize), ScoredFactCandidate> = HashMap::new();
        let mut scored_order: Vec<(usize, usize, usize)> = Vec::new();
        // ARCH: ARCHITECTURE.md §3.2 — Secondary factual-richness pool promoted ONLY when
        // `scored_order.is_empty()` so semantic paraphrase chunks survive without leaking
        // off-topic sections into lexically matched queries.
        let mut fallback_order: Vec<(usize, usize, usize)> = Vec::new();

        for candidate in raw_sentences {
            let chunk_idx = candidate.chunk_idx;
            let sent_idx = candidate.sent_idx;
            let sentence = candidate.text;
            let sentence_lower = sentence.to_lowercase();

            // Injection safety check (local keywords + canonical verifier injection detector)
            if injection_keywords
                .iter()
                .any(|&k| sentence_lower.contains(k))
                || crate::npae::grounding::verifier::contains_prompt_injection(&sentence)
            {
                continue;
            }

            // Generic document metadata, TOC, and corpus scaffolding filter
            // Prevents PDF metadata, chapter listings, and boilerplate from being treated as facts
            let is_boilerplate = {
                sentence_lower.contains("reference corpus")
                    || sentence_lower.contains("draft corpus")
                    || sentence_lower.contains("table of contents")
                    || sentence_lower.contains("all rights reserved")
                    || (sentence_lower.contains("scenarios") && sentence_lower.contains("chunks"))
                    || (sentence_lower.starts_with("page ") && sentence_lower.contains("version"))
                    || (sentence_lower.contains("compiled") && sentence_lower.contains("202"))
                    || sentence_lower.starts_with("index:")
                    || sentence_lower.starts_with("contents:")
                    || (sentence_lower.matches('|').count() >= 2
                        && (sentence_lower.contains("v0.")
                            || sentence_lower.contains("v1.")
                            || sentence_lower.contains("corpus")))
                    || sentence_lower.starts_with("part a -")
                    || sentence_lower.starts_with("part b -")
                    || sentence_lower.starts_with("part c -")
                    || sentence_lower.starts_with("part d -")
                    || sentence_lower.starts_with("part e -")
                    || sentence_lower.starts_with("part f -")
            };
            if is_boilerplate {
                continue;
            }

            // Deduplication (exact normalized string match to handle chunk overlaps)
            let norm_key: String = sentence_lower
                .chars()
                .filter(|c| c.is_alphanumeric())
                .collect();

            if norm_key.is_empty() || seen_normalized.contains(&norm_key) {
                continue;
            }

            // Deduplication against existing prompt words (drop sentence if >= 80% overlap with prompt)
            let sent_words: Vec<String> = sentence_lower
                .split_whitespace()
                .map(|s| s.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
                .filter(|s| s.len() >= 3 || crate::scenario::guards::is_high_signal_acronym(s))
                .collect();

            if !sent_words.is_empty() {
                let overlap_count = sent_words
                    .iter()
                    .filter(|w| prompt_word_set.contains(w.as_str()))
                    .count();
                let overlap_ratio = f32::from(u16::try_from(overlap_count).unwrap_or(u16::MAX))
                    / f32::from(u16::try_from(sent_words.len()).unwrap_or(u16::MAX));
                let has_new_quant = sentence_lower.split_whitespace().any(|raw_w| {
                    let has_digit = raw_w.chars().any(|c| c.is_ascii_digit());
                    if !has_digit {
                        return false;
                    }
                    let clean = raw_w.trim_matches(|c: char| !c.is_alphanumeric());
                    !clean.is_empty() && !prompt_word_set.contains(clean)
                });
                // AUD-13: Keep high-overlap RAG sentences when they add numeric/currency/percentage
                // evidence not already present in the prompt.
                if overlap_ratio >= 0.80 && !has_new_quant {
                    continue;
                }
            }

            // Generic relevance score: count matches against prompt intent terms or their stems
            let mut score = 0usize;
            if !prompt_terms.is_empty() {
                for term in &prompt_terms {
                    let matched = if term.chars().count() <= 3 {
                        // FIX: Use whole-word boundary matching for <= 3-char acronyms so "cap"
                        // never matches "capability".
                        crate::utils::text::OryxTextMatcher::contains_whole_word_or_phrase(
                            &sentence_lower,
                            term,
                        )
                    } else {
                        let stem = if term.chars().count() > 5 {
                            term.char_indices()
                                .last()
                                .map_or(term.as_str(), |(idx, _)| &term[..idx])
                        } else {
                            term.as_str()
                        };
                        sentence_lower.contains(stem)
                    };
                    if matched {
                        score += 3;
                    }
                }

                // If chunk belongs to a domain explicitly mentioned in the user prompt, boost domain facts
                if !candidate.domain_tag.is_empty() && prompt_lower.contains(&candidate.domain_tag)
                {
                    score += 2;
                }

                // If prompt has clear search terms and sentence had 0 lexical hits, stage into
                // `fallback_order` scored by factual richness instead of discarding immediately.
                if score == 0 {
                    let richness_score = score_factual_richness(&sentence, &sentence_lower);
                    seen_normalized.insert(norm_key);
                    safe_by_pos.insert(
                        (chunk_idx, sent_idx),
                        ScoredFactCandidate {
                            text: sentence,
                            lower: sentence_lower,
                            source_file: candidate.source_file,
                            page_number: candidate.page_number,
                            domain_tag: candidate.domain_tag,
                        },
                    );
                    fallback_order.push((richness_score, chunk_idx, sent_idx));
                    continue;
                }
            } else {
                score = 1; // Fallback when prompt is generic
            }

            // Boost sentences carrying concrete factual values (numbers, currencies, percentages, codes)
            if sentence_lower.contains('$')
                || sentence_lower.contains('₹')
                || sentence_lower.contains('%')
                || sentence.chars().any(|c| c.is_ascii_digit())
            {
                score += 1;
            }

            seen_normalized.insert(norm_key);
            safe_by_pos.insert(
                (chunk_idx, sent_idx),
                ScoredFactCandidate {
                    text: sentence,
                    lower: sentence_lower,
                    source_file: candidate.source_file,
                    page_number: candidate.page_number,
                    domain_tag: candidate.domain_tag,
                },
            );
            scored_order.push((score, chunk_idx, sent_idx));
        }

        if scored_order.is_empty() && !fallback_order.is_empty() {
            scored_order = fallback_order;
        }

        // Sort descending by relevance score so the highest-signal facts fill the token budget first
        scored_order.sort_by_key(|b| std::cmp::Reverse(b.0));

        let mut selected_facts = Vec::new();
        let mut detailed_facts = Vec::new();
        let mut current_tokens = 0usize;
        let mut covered_gaps = HashSet::new();

        for (_score, chunk_idx, sent_idx) in scored_order {
            let Some(candidate) = safe_by_pos.remove(&(chunk_idx, sent_idx)) else {
                continue;
            };
            let sent_tokens = crate::utils::tokens::estimate_tokens(&candidate.text) as usize;
            if current_tokens + sent_tokens > token_budget {
                if selected_facts.is_empty() {
                    // Always include at least one top-scoring fact even if close to budget
                    record_covered_gaps(&candidate.lower, &mut covered_gaps);
                    push_derived_fact(candidate, &mut selected_facts, &mut detailed_facts);
                    current_tokens += sent_tokens;
                    promote_same_chunk_exception_pairs(
                        chunk_idx,
                        sent_idx,
                        &chunk_sentences,
                        &mut safe_by_pos,
                        token_budget,
                        &mut current_tokens,
                        &mut covered_gaps,
                        &mut selected_facts,
                        &mut detailed_facts,
                    );
                }
                break;
            }

            record_covered_gaps(&candidate.lower, &mut covered_gaps);
            current_tokens += sent_tokens;
            push_derived_fact(candidate, &mut selected_facts, &mut detailed_facts);

            // ARCH: ARCHITECTURE.md §2.1, §3.1 — Promote any immediately following discourse
            // exception/carve-out sentence (`However, ...`, `Except ...`, `Unless ...`, etc.)
            // from the same chunk within the remaining token budget so pruning never severs a
            // rule from its carve-out.
            promote_same_chunk_exception_pairs(
                chunk_idx,
                sent_idx,
                &chunk_sentences,
                &mut safe_by_pos,
                token_budget,
                &mut current_tokens,
                &mut covered_gaps,
                &mut selected_facts,
                &mut detailed_facts,
            );
        }

        DerivedRagContext {
            facts: selected_facts,
            detailed_facts,
            covered_gaps,
            tokens_added: u32::try_from(current_tokens).unwrap_or(u32::MAX),
        }
    }
}

/// Promotes immediately following discourse/exception sentences from the same chunk within `token_budget`.
#[allow(clippy::too_many_arguments)]
fn promote_same_chunk_exception_pairs(
    chunk_idx: usize,
    sent_idx: usize,
    chunk_sentences: &[Vec<String>],
    safe_by_pos: &mut HashMap<(usize, usize), ScoredFactCandidate>,
    token_budget: usize,
    current_tokens: &mut usize,
    covered_gaps: &mut HashSet<String>,
    selected_facts: &mut Vec<String>,
    detailed_facts: &mut Vec<DerivedFact>,
) {
    let Some(sents) = chunk_sentences.get(chunk_idx) else {
        return;
    };
    let mut selected_set = HashSet::with_capacity(1);
    selected_set.insert(sent_idx);
    for paired_idx in ContextPacker::preserve_discourse_exception_pairs(sents, &selected_set) {
        if paired_idx == sent_idx {
            continue;
        }
        let Some(exc_tokens) = safe_by_pos
            .get(&(chunk_idx, paired_idx))
            .map(|c| crate::utils::tokens::estimate_tokens(&c.text) as usize)
        else {
            continue;
        };
        if *current_tokens + exc_tokens <= token_budget {
            if let Some(exc_cand) = safe_by_pos.remove(&(chunk_idx, paired_idx)) {
                record_covered_gaps(&exc_cand.lower, covered_gaps);
                *current_tokens += exc_tokens;
                push_derived_fact(exc_cand, selected_facts, detailed_facts);
            }
        }
    }
}

fn push_derived_fact(
    candidate: ScoredFactCandidate,
    selected_facts: &mut Vec<String>,
    detailed_facts: &mut Vec<DerivedFact>,
) {
    let fact_id = format!("F{}", detailed_facts.len() + 1);
    selected_facts.push(candidate.text.clone());
    detailed_facts.push(DerivedFact {
        id: fact_id,
        text: candidate.text,
        source_file: candidate.source_file,
        page_number: candidate.page_number,
        domain_tag: candidate.domain_tag,
    });
}

fn record_covered_gaps(lower: &str, covered_gaps: &mut HashSet<String>) {
    // Track covered gap zones based on keywords in facts
    if lower.contains('$')
        || lower.contains('₹')
        || lower.contains("budget")
        || lower.contains("cost")
        || lower.contains("price")
    {
        covered_gaps.insert("budget".to_string());
        covered_gaps
            .insert("structural_ambiguity: budget / financial targets not specified".to_string());
    }
    if lower.contains("timeline")
        || lower.contains("deadline")
        || lower.contains("month")
        || lower.contains("quarter")
        || lower.contains("date")
    {
        covered_gaps.insert("timeline".to_string());
        covered_gaps.insert("structural_ambiguity: temporal scope / deadline missing".to_string());
    }
    if lower.contains("scope") || lower.contains("phase") || lower.contains("requirement") {
        covered_gaps.insert("scope".to_string());
    }
    if lower.contains("domain") || lower.contains("industry") {
        covered_gaps.insert("domain_context_missing".to_string());
    }
}

/// Scores a non-boilerplate, non-injection, non-question sentence by factual richness when no
/// lexical prompt terms matched directly (e.g. neural semantic paraphrases).
fn score_factual_richness(sentence: &str, sentence_lower: &str) -> usize {
    let mut score = 0usize;
    if sentence_lower.contains('$')
        || sentence_lower.contains('₹')
        || sentence_lower.contains('%')
        || sentence.chars().any(|c| c.is_ascii_digit())
    {
        score += 3;
    }

    let has_table_or_entity = sentence.contains('|')
        || sentence.split_whitespace().enumerate().any(|(idx, word)| {
            let clean = word.trim_matches(|c: char| !c.is_alphanumeric());
            if clean.is_empty() {
                return false;
            }
            let upper_count = clean.chars().filter(char::is_ascii_uppercase).count();
            (idx > 0 && clean.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                || upper_count >= 2
        });
    if has_table_or_entity {
        score += 2;
    }

    if sentence.chars().count() >= 35 {
        score += 1;
    }

    score
}

/// Detects generic pipe-delimited corpus/version banners and table-of-contents header lines
/// without hardcoding dataset-specific filenames.
fn is_generic_corpus_banner_line(lower: &str) -> bool {
    lower.contains("| v0.")
        || lower.contains("| v1.")
        || lower.contains("| reference corpus")
        || lower.contains("| draft corpus")
        || lower.starts_with("table of contents")
        || (lower.matches('|').count() >= 2
            && (lower.contains("reference corpus")
                || lower.contains("draft corpus")
                || lower.contains("corpus for retrieval")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ChunkMetadata, RagChunk};

    #[test]
    fn test_rag_context_short_acronym_boundary_and_fallback_pool() {
        // 1. Short acronym whole-word matching: "cap" must NOT match "capability"
        let chunks_boundary = vec![
            RagChunk {
                domain_tag: "legal".into(),
                content: "Vendor capability covers multi-region deployment.".into(),
                metadata: Some(ChunkMetadata {
                    source_file: "cap_false.pdf".into(),
                    page_number: Some(1),
                    ..Default::default()
                }),
            },
            RagChunk {
                domain_tag: "legal".into(),
                content: "Aggregate liability cap is $250,000 per contract year.".into(),
                metadata: Some(ChunkMetadata {
                    source_file: "msa.pdf".into(),
                    page_number: Some(3),
                    ..Default::default()
                }),
            },
        ];
        let derived = DerivedRagContext::derive(&chunks_boundary, "What is the cap?", 250);
        assert_eq!(derived.facts.len(), 1);
        assert!(derived.facts[0].contains("$250,000"));
        assert!(!derived.facts[0].contains("capability"));

        // 2. Fallback pool promotion ONLY when scored_candidates is empty (semantic paraphrase)
        let semantic_chunks = vec![RagChunk {
            domain_tag: "finance".into(),
            content: concat!(
                "Some general background prose without numbers.\n",
                "Annual recurring revenue at Acme Corp reached $4.2M with 99.95% uptime SLA."
            )
            .into(),
            metadata: Some(ChunkMetadata {
                source_file: "summary.pdf".into(),
                page_number: Some(2),
                ..Default::default()
            }),
        }];
        let paraphrase_derived = DerivedRagContext::derive(
            &semantic_chunks,
            "Explain vendor top-line performance and reliability",
            250,
        );
        assert!(
            !paraphrase_derived.facts.is_empty(),
            "Fallback pool must promote factual richness candidates when lexical overlap is empty"
        );
        assert!(
            paraphrase_derived.facts[0].contains("$4.2M"),
            "Factual richness ($4.2M, 99.95%, Acme Corp) must rank highest: {:?}",
            paraphrase_derived.facts
        );

        // 3. 2-char domain token "ai" is retained in prompt_terms
        let ai_chunks = vec![RagChunk {
            domain_tag: "tech".into(),
            content: "EU AI Act imposes Tier-1 obligations on high-risk models.".into(),
            metadata: None,
        }];
        let ai_derived = DerivedRagContext::derive(&ai_chunks, "Summarize AI rules", 250);
        assert_eq!(ai_derived.facts.len(), 1);
        assert!(ai_derived.facts[0].contains("EU AI Act"));
    }

    #[test]
    fn test_rag_context_preserves_same_chunk_discourse_exception_pairs_within_budget() {
        let chunks = vec![
            RagChunk {
                domain_tag: "legal".into(),
                content: concat!(
                    "Vendor indemnifies Buyer for third-party IP infringement claims.\n",
                    "However, aggregate liability is excluded for open-source components."
                )
                .into(),
                metadata: Some(ChunkMetadata {
                    source_file: "msa.pdf".into(),
                    page_number: Some(4),
                    ..Default::default()
                }),
            },
            RagChunk {
                domain_tag: "legal".into(),
                content: "Except when notice is delayed beyond 60 days, termination requires 30 days written notice.".into(),
                metadata: Some(ChunkMetadata {
                    source_file: "msa.pdf".into(),
                    page_number: Some(5),
                    ..Default::default()
                }),
            },
        ];

        // "open-source" and "excluded" do not match prompt words ("indemnifies", "claims"),
        // yet the "However, ..." carve-out immediately following the matched clause in chunk 0
        // must be promoted within the 250-token budget.
        let derived = DerivedRagContext::derive(
            &chunks,
            "Explain when Vendor indemnifies Buyer for IP claims",
            250,
        );
        assert_eq!(derived.facts.len(), 2, "facts: {:?}", derived.facts);
        assert!(derived.facts[0].contains("Vendor indemnifies Buyer"));
        assert!(derived.facts[1].contains("However, aggregate liability is excluded"));

        // Tight token budget (only enough for the first fact) must NOT exceed budget to force the exception.
        let first_tokens = crate::utils::tokens::estimate_tokens(&derived.facts[0]) as usize;
        let tight = DerivedRagContext::derive(
            &chunks,
            "Explain when Vendor indemnifies Buyer for IP claims",
            first_tokens,
        );
        assert_eq!(tight.facts.len(), 1);
        assert!(tight.tokens_added as usize <= first_tokens);
    }

    #[test]
    fn test_rag_context_does_not_pair_exception_across_chunk_boundaries() {
        let chunks = vec![
            RagChunk {
                domain_tag: "legal".into(),
                content: "Vendor indemnifies Buyer for third-party IP infringement claims.".into(),
                metadata: Some(ChunkMetadata {
                    source_file: "a.pdf".into(),
                    page_number: Some(1),
                    ..Default::default()
                }),
            },
            RagChunk {
                domain_tag: "legal".into(),
                content: "However, unrelated cafeteria vouchers expire every Friday.".into(),
                metadata: Some(ChunkMetadata {
                    source_file: "b.pdf".into(),
                    page_number: Some(1),
                    ..Default::default()
                }),
            },
        ];

        let derived = DerivedRagContext::derive(
            &chunks,
            "Explain when Vendor indemnifies Buyer for IP claims",
            250,
        );
        assert_eq!(derived.facts.len(), 1);
        assert!(!derived
            .facts
            .iter()
            .any(|f| f.contains("cafeteria vouchers")));
    }
}
