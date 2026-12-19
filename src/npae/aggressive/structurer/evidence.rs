//! Grounding Fact Collection, Provenance-Tagged `EvidenceBundle` & Conflict Detection.
//!
//! // ARCH: ARCHITECTURE.md §5 GAP-42, §6.6 & §7.2 Layer 4 — extracts, sanitizes, and numbers
//! // `[F1]..[Fn]` grounding facts and `<requested_items>`, packs provenance-tagged evidence within
//! // `PromptBudget`, and detects deterministic numeric/KPI conflicts across compatible periods.

use std::collections::{HashMap, HashSet};

use super::ingest::split_raw_input;
use crate::npae::aggressive::rag_context::DerivedRagContext;
use crate::npae::grounding::verifier::{
    contains_prompt_injection, sanitize_untrusted_fact, split_sentences_preserving_decimals,
    NumberedFact,
};
use crate::npae::schema::types::StructuredPrompt;

/// Collects, sanitizes, and numbers `[F1]..[Fn]` grounding facts from user `Context: [...]`,
/// inline retrieved knowledge blocks, `DerivedRagContext`, and declarative statements in the prompt.
///
/// // ARCH: ARCHITECTURE.md §5 GAP-42 & §7.2 Layer 4 — untrusted text is screened for prompt
/// // injection and XML-escaped before entering `<facts trust="untrusted">`.
///
/// # Panics
/// Never.
#[must_use]
pub fn collect_grounding_facts(
    prompt: &StructuredPrompt,
    raw_input: &str,
    derived_rag: Option<&DerivedRagContext>,
) -> Vec<NumberedFact> {
    let (context_opt, rag_opt, user_prompt) = split_raw_input(raw_input);
    let mut seen_keys: HashSet<String> = HashSet::new();
    let mut facts: Vec<NumberedFact> = Vec::new();

    let mut push_candidate = |candidate: &str| {
        let trimmed = candidate.trim().trim_end_matches('.');
        if trimmed.len() < 4
            || trimmed.starts_with("[Source:")
            || contains_prompt_injection(trimmed)
        {
            return;
        }
        let norm_key: String = trimmed
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect();
        if norm_key.is_empty() || !seen_keys.insert(norm_key) {
            return;
        }
        let next_num = facts.len() + 1;
        facts.push(NumberedFact {
            id: format!("F{next_num}"),
            text: sanitize_untrusted_fact(trimmed),
        });
    };

    if let Some(ref ctx) = context_opt {
        for clause in split_sentences_preserving_decimals(ctx) {
            push_candidate(&clause);
        }
    }

    if let Some(ref rag_block) = rag_opt {
        for clause in split_sentences_preserving_decimals(rag_block) {
            push_candidate(&clause);
        }
    }

    if let Some(rag) = derived_rag {
        for fact in &rag.facts {
            push_candidate(fact);
        }
    } else if let Some(idx) = prompt.context.background.find("Known facts: ") {
        if let Some(rest) = prompt.context.background.get(idx + "Known facts: ".len()..) {
            for fact in rest.split(';') {
                push_candidate(fact);
            }
        }
    }

    for sentence in split_sentences_preserving_decimals(&user_prompt) {
        if let Some(decl_fact) = extract_declarative_user_fact(&sentence) {
            push_candidate(decl_fact);
        }
    }

    facts
}

const HARNESS_TASK_STARTERS: &[&str] = &[
    "analyze",
    "analyse",
    "build",
    "create",
    "write",
    "draft",
    "explain",
    "describe",
    "compare",
    "evaluate",
    "summarize",
    "summarise",
    "list",
    "find",
    "show",
    "tell",
    "give",
    "provide",
    "calculate",
    "compute",
    "extract",
    "identify",
    "check",
    "verify",
    "review",
    "plan",
    "design",
    "generate",
    "recommend",
    "suggest",
    "help",
    "please",
    "report",
    "state",
    "what",
    "which",
    "who",
    "whom",
    "whose",
    "when",
    "where",
    "why",
    "how",
    "is",
    "are",
    "was",
    "were",
    "do",
    "does",
    "did",
    "can",
    "could",
    "should",
    "would",
    "will",
];

pub(crate) fn extract_declarative_user_fact(sentence: &str) -> Option<&str> {
    let trimmed = sentence.trim();
    if trimmed.ends_with('?') || trimmed.split_whitespace().count() < 3 {
        return None;
    }

    let lower = trimmed.to_lowercase();
    // FIX: G-12 — Reject hypothetical or conditional clauses so speculative premises are never
    // promoted into self-licensing `[F#]` grounding facts.
    for cond_prefix in [
        "if ",
        "suppose ",
        "assuming ",
        "what if ",
        "when ",
        "unless ",
    ] {
        if lower.starts_with(cond_prefix) {
            return None;
        }
    }

    for prefix in ["fact:", "facts:", "context:", "data:", "record:"] {
        if lower.starts_with(prefix) {
            let rest = trimmed.get(prefix.len()..)?.trim();
            if rest.split_whitespace().count() >= 2 {
                return Some(rest);
            }
        }
    }

    let ask_phrases = [
        "what is",
        "what are",
        "what was",
        "what were",
        "how much",
        "how many",
        "tell me",
        "give me",
        "show me",
        "find the",
    ];
    if ask_phrases.iter().any(|p| lower.contains(p)) {
        return None;
    }

    let first_word = lower
        .split(|c: char| !c.is_alphabetic())
        .find(|s| !s.is_empty())?;
    if HARNESS_TASK_STARTERS.contains(&first_word) {
        return None;
    }

    let has_digit = trimmed.chars().any(|c| c.is_ascii_digit());
    let padded = format!(" {lower} ");
    let has_state_verb = [
        " is ",
        " are ",
        " was ",
        " were ",
        " has ",
        " have ",
        " had ",
        " equals ",
        " totaled ",
        " costs ",
        " includes ",
        " contains ",
        " given ",
    ]
    .iter()
    .any(|v| padded.contains(v));

    if has_digit || has_state_verb {
        Some(trimmed)
    } else {
        None
    }
}

/// Derives concise, ordered items for `<requested_items>` from the user's question/task
/// and explicit required inclusions.
///
/// # Panics
/// Never.
#[must_use]
pub fn derive_requested_items(prompt: &StructuredPrompt, raw_input: &str) -> Vec<String> {
    let (_, _, user_prompt) = split_raw_input(raw_input);
    let mut items: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let sentences = split_sentences_preserving_decimals(&user_prompt);
    for sentence in &sentences {
        if extract_declarative_user_fact(sentence).is_some() && sentences.len() > 1 {
            continue;
        }
        // FIX: Trailing negative formatting/topic constraints (e.g. `no json`, `without tables`)
        // belong in `<constraints>`, not as separate rows in `<requested_items>`, once primary
        // requested items have already been extracted.
        let s_low = sentence.trim().to_lowercase();
        if !items.is_empty()
            && (s_low.starts_with("no ")
                || s_low.starts_with("without ")
                || s_low.starts_with("avoid ")
                || s_low.starts_with("exclude "))
        {
            continue;
        }
        if let Some(enumerated) = split_enumerated_ask(sentence) {
            for part in enumerated {
                push_requested_item(&mut items, &mut seen, &part);
            }
        } else {
            push_requested_item(&mut items, &mut seen, sentence);
        }
    }

    if items.is_empty() {
        for inc in &prompt.constraints.required_inclusions {
            if inc.split_whitespace().count() <= 12 {
                push_requested_item(&mut items, &mut seen, inc);
            }
        }
    }

    if items.is_empty() {
        for sc in prompt.success_criteria.iter().take(3) {
            push_requested_item(&mut items, &mut seen, sc);
        }
    }

    if items.is_empty() && !user_prompt.trim().is_empty() {
        push_requested_item(&mut items, &mut seen, &user_prompt);
    }

    items
}

fn push_requested_item(items: &mut Vec<String>, seen: &mut HashSet<String>, raw_item: &str) {
    if items.len() >= 6 {
        return;
    }
    let cleaned = raw_item
        .trim()
        .trim_end_matches(&['?', '.', ';', ':'][..])
        .trim();
    if cleaned.is_empty() {
        return;
    }
    let key = cleaned.to_lowercase();
    if seen.insert(key) {
        items.push(cleaned.to_string());
    }
}

fn split_enumerated_ask(sentence: &str) -> Option<Vec<String>> {
    let trimmed = sentence.trim().trim_end_matches('?').trim();
    let lower = trimmed.to_lowercase();
    let prefixes = [
        "what is ",
        "what are ",
        "what was ",
        "what were ",
        "report ",
        "extract ",
        "list ",
        "provide ",
        "state ",
        "find ",
        "give me ",
        "tell me ",
    ];

    let mut tail: Option<&str> = None;
    for prefix in prefixes {
        if let Some(pos) = lower.find(prefix) {
            if pos <= 12 {
                tail = trimmed.get(pos + prefix.len()..);
                break;
            }
        }
    }
    let body = tail?.trim();
    if !body.contains(',') && !body.to_lowercase().contains(" and ") {
        return None;
    }

    let normalized = body
        .replace(", and ", " | ")
        .replace(" and ", " | ")
        .replace(',', " | ");
    let mut parts = Vec::new();
    for raw_part in normalized.split('|') {
        let mut p = raw_part.trim();
        for determiner in ["our ", "the ", "their ", "my ", "its "] {
            if p.len() > determiner.len() && p.to_lowercase().starts_with(determiner) {
                if let Some(stripped) = p.get(determiner.len()..) {
                    p = stripped.trim();
                }
                break;
            }
        }
        let wc = p.split_whitespace().count();
        if (1..=8).contains(&wc) {
            parts.push(p.to_string());
        } else {
            return None;
        }
    }

    if parts.len() >= 2 {
        Some(parts)
    } else {
        None
    }
}

// --- Phase 3: Provenance-Tagged EvidenceBundle, Conflict Detection & Token-Budgeted Packing ---

/// Mandatory provenance tag for every untrusted evidence item entering the prompt.
///
/// // ARCH: ARCHITECTURE.md §6.6 & §7.2 — engine-inferred template defaults are intentionally
/// // excluded from this enum so they can never masquerade as `[F#]` grounding facts.
#[derive(Debug, Clone, PartialEq)]
pub enum Provenance {
    /// Stated verbatim by the user in the raw prompt or `Context: [...]` block.
    UserVerbatim,
    /// Retrieved from a Cloud RAG or Local Own-Data RAG document chunk.
    RagDocument {
        source_file: String,
        page_number: Option<u32>,
        score: f32,
    },
    /// Supplied from a structured external source (database row, CSV/Markdown table, API record).
    StructuredRecord {
        source_id: String,
        record_key: String,
    },
}

impl Provenance {
    /// Formats a concise, XML-escaped source label suitable for inline `[F#]` rendering.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn format_label(&self) -> String {
        match self {
            Self::UserVerbatim => String::new(),
            Self::RagDocument {
                source_file,
                page_number,
                ..
            } => match page_number {
                Some(p) if !source_file.is_empty() => {
                    format!(" (Source: {}, p.{p})", sanitize_untrusted_fact(source_file))
                }
                _ if !source_file.is_empty() => {
                    format!(" (Source: {})", sanitize_untrusted_fact(source_file))
                }
                _ => String::new(),
            },
            Self::StructuredRecord {
                source_id,
                record_key,
            } => {
                let s = sanitize_untrusted_fact(source_id);
                let k = sanitize_untrusted_fact(record_key);
                if k.is_empty() {
                    format!(" (Record: {s})")
                } else {
                    format!(" (Record: {s}/{k})")
                }
            }
        }
    }

    /// Priority tier used during token-budgeted packing (lower = higher priority).
    #[inline]
    fn priority_tier(&self) -> u8 {
        match self {
            Self::UserVerbatim => 0,
            Self::StructuredRecord { .. } => 1,
            Self::RagDocument { .. } => 2,
        }
    }
}

/// Typed payload kind for an [`EvidenceItem`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvidenceKind {
    /// Free-text declarative fact sentence.
    Fact,
    /// Structured key-value pair (e.g. user profile attribute, config field, API metric).
    KeyValue { key: String },
    /// Structured table row with column headers for compact, lossless tabular rendering.
    TableRow {
        table_name: String,
        columns: Vec<String>,
    },
}

/// A single sanitized, provenance-tagged evidence entry ready for token-budgeted packing.
#[derive(Debug, Clone, PartialEq)]
pub struct EvidenceItem {
    /// Stable 1-based identifier assigned during packing (`"F1"`, `"F2"`, ...).
    pub id: String,
    /// Typed evidence kind (`Fact`, `KeyValue`, or `TableRow`).
    pub kind: EvidenceKind,
    /// Sanitized, XML-escaped textual representation of the evidence.
    pub text: String,
    /// Origin and trust provenance of the datum.
    pub provenance: Provenance,
    /// Relevance score in `[0.0, 1.0]` used to rank items within the same provenance tier.
    pub relevance_score: f32,
}

/// A deterministic numeric/metric contradiction detected between two packed evidence items.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvidenceConflict {
    /// First conflicting fact ID (e.g. `"F1"`).
    pub left_id: String,
    /// Second conflicting fact ID (e.g. `"F3"`).
    pub right_id: String,
    /// Shared domain terms linking the two items.
    pub shared_terms: Vec<String>,
    /// Human-readable description of the numeric/date discrepancy.
    pub reason: String,
}

/// Explicit token and item-count budget for packing an [`EvidenceBundle`].
///
/// // ARCH: ARCHITECTURE.md §6.6 — replaces ad-hoc length cutoffs with deterministic token packing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptBudget {
    /// Maximum estimated tokens allowed for the rendered evidence block.
    pub max_evidence_tokens: u32,
    /// Hard cap on the number of packed evidence items.
    pub max_items: usize,
}

impl Default for PromptBudget {
    fn default() -> Self {
        Self {
            max_evidence_tokens: 600,
            max_items: 24,
        }
    }
}

/// Result of packing an [`EvidenceBundle`] against a [`PromptBudget`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PackedEvidence {
    /// Selected, deduplicated, provenance-tagged evidence items with `[F1]..[Fn]` IDs.
    pub items: Vec<EvidenceItem>,
    /// Deterministic numeric/date contradictions detected among `items`.
    pub conflicts: Vec<EvidenceConflict>,
    /// Estimated tokens consumed by `items`.
    pub tokens_used: u32,
    /// Number of valid, unique evidence items omitted due to `PromptBudget` limits.
    pub omitted_count: usize,
}

impl PackedEvidence {
    /// Converts packed evidence items into legacy [`NumberedFact`] records for backward compatibility.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn to_numbered_facts(&self) -> Vec<NumberedFact> {
        self.items
            .iter()
            .map(|item| NumberedFact {
                id: item.id.clone(),
                text: item.text.clone(),
            })
            .collect()
    }
}

/// Multi-source, injection-screened evidence collector supporting facts, key-value records,
/// and structured table rows with mandatory [`Provenance`].
///
/// // ARCH: ARCHITECTURE.md §6.6 & §7.2 — scales data ingestion safely without hallucination.
#[derive(Debug, Clone, Default)]
pub struct EvidenceBundle {
    items: Vec<EvidenceItem>,
}

impl EvidenceBundle {
    /// Creates an empty `EvidenceBundle`.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn new() -> Self {
        Self { items: Vec::new() }
    }

    /// Builds an `EvidenceBundle` from the standard pipeline inputs (`StructuredPrompt`, `raw_input`,
    /// and optional `DerivedRagContext`), preserving full `source_file` and `page_number` provenance
    /// from `DerivedRagContext::detailed_facts`.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn from_inputs(
        prompt: &StructuredPrompt,
        raw_input: &str,
        derived_rag: Option<&DerivedRagContext>,
    ) -> Self {
        let mut bundle = Self::new();
        let (context_opt, rag_opt, user_prompt) = split_raw_input(raw_input);

        if let Some(ref ctx) = context_opt {
            for clause in split_sentences_preserving_decimals(ctx) {
                bundle.push_fact(&clause, Provenance::UserVerbatim, 1.0);
            }
        }

        if let Some(ref rag_block) = rag_opt {
            for clause in split_sentences_preserving_decimals(rag_block) {
                bundle.push_fact(
                    &clause,
                    Provenance::RagDocument {
                        source_file: String::new(),
                        page_number: None,
                        score: 0.85,
                    },
                    0.85,
                );
            }
        }

        if let Some(rag) = derived_rag {
            if !rag.detailed_facts.is_empty() {
                for (idx, fact) in rag.detailed_facts.iter().enumerate() {
                    let score = (0.95 - (idx as f32 * 0.02)).max(0.50);
                    bundle.push_fact(
                        &fact.text,
                        Provenance::RagDocument {
                            source_file: fact.source_file.clone(),
                            page_number: fact.page_number,
                            score,
                        },
                        score,
                    );
                }
            } else {
                for (idx, fact) in rag.facts.iter().enumerate() {
                    let score = (0.95 - (idx as f32 * 0.02)).max(0.50);
                    bundle.push_fact(
                        fact,
                        Provenance::RagDocument {
                            source_file: String::new(),
                            page_number: None,
                            score,
                        },
                        score,
                    );
                }
            }
        } else if let Some(idx) = prompt.context.background.find("Known facts: ") {
            if let Some(rest) = prompt.context.background.get(idx + "Known facts: ".len()..) {
                for fact in rest.split(';') {
                    bundle.push_fact(
                        fact,
                        Provenance::RagDocument {
                            source_file: String::new(),
                            page_number: None,
                            score: 0.75,
                        },
                        0.75,
                    );
                }
            }
        }

        for sentence in split_sentences_preserving_decimals(&user_prompt) {
            if let Some(decl_fact) = extract_declarative_user_fact(&sentence) {
                bundle.push_fact(decl_fact, Provenance::UserVerbatim, 0.95);
            }
        }

        bundle
    }

    /// Adds a declarative fact sentence after screening for prompt injection and XML-escaping.
    ///
    /// Returns `true` if the fact was accepted, or `false` if rejected (empty, too short, or injection).
    ///
    /// # Panics
    /// Never.
    pub fn push_fact(&mut self, text: &str, provenance: Provenance, relevance_score: f32) -> bool {
        let trimmed = text.trim().trim_end_matches('.');
        if trimmed.len() < 4
            || trimmed.starts_with("[Source:")
            || contains_prompt_injection(trimmed)
        {
            return false;
        }
        self.items.push(EvidenceItem {
            id: String::new(),
            kind: EvidenceKind::Fact,
            text: sanitize_untrusted_fact(trimmed),
            provenance,
            relevance_score: relevance_score.clamp(0.0, 1.0),
        });
        true
    }

    /// Adds a structured key-value datum (e.g. user profile, metric, or API field) after injection
    /// screening and XML-escaping.
    ///
    /// # Panics
    /// Never.
    pub fn push_key_value(
        &mut self,
        key: &str,
        value: &str,
        provenance: Provenance,
        relevance_score: f32,
    ) -> bool {
        let k = key.trim();
        let v = value.trim();
        if k.is_empty()
            || v.is_empty()
            || contains_prompt_injection(k)
            || contains_prompt_injection(v)
        {
            return false;
        }
        let safe_k = sanitize_untrusted_fact(k);
        let safe_v = sanitize_untrusted_fact(v);
        self.items.push(EvidenceItem {
            id: String::new(),
            kind: EvidenceKind::KeyValue {
                key: safe_k.clone(),
            },
            text: format!("{safe_k}: {safe_v}"),
            provenance,
            relevance_score: relevance_score.clamp(0.0, 1.0),
        });
        true
    }

    /// Adds a structured table row (paired with column headers) after injection screening and
    /// XML-escaping.
    ///
    /// # Panics
    /// Never.
    pub fn push_table_row(
        &mut self,
        table_name: &str,
        columns: &[&str],
        values: &[&str],
        provenance: Provenance,
        relevance_score: f32,
    ) -> bool {
        let tname = table_name.trim();
        if tname.is_empty() || columns.is_empty() || columns.len() != values.len() {
            return false;
        }
        if contains_prompt_injection(tname)
            || columns.iter().any(|c| contains_prompt_injection(c))
            || values.iter().any(|v| contains_prompt_injection(v))
        {
            return false;
        }
        let safe_cols: Vec<String> = columns
            .iter()
            .map(|c| sanitize_untrusted_fact(c.trim()))
            .collect();
        let safe_pairs: Vec<String> = safe_cols
            .iter()
            .zip(values.iter())
            .map(|(col, val)| format!("{col}={}", sanitize_untrusted_fact(val.trim())))
            .collect();
        let safe_table = sanitize_untrusted_fact(tname);
        self.items.push(EvidenceItem {
            id: String::new(),
            kind: EvidenceKind::TableRow {
                table_name: safe_table.clone(),
                columns: safe_cols,
            },
            text: format!("{safe_table} | {}", safe_pairs.join(" | ")),
            provenance,
            relevance_score: relevance_score.clamp(0.0, 1.0),
        });
        true
    }

    /// Returns a slice of raw (unpacked) evidence items in the bundle.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn raw_items(&self) -> &[EvidenceItem] {
        &self.items
    }

    /// Returns the total number of raw (unpacked) evidence items in the bundle.
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` if no evidence items have been added.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Deduplicates, ranks by `(provenance tier, relevance_score)`, packs within `budget`,
    /// assigns stable `[F1]..[Fn]` IDs, and detects deterministic numeric conflicts.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn pack(&self, budget: &PromptBudget) -> PackedEvidence {
        self.pack_aligned(budget, &HashMap::new())
    }

    /// Deduplicates, ranks, and packs within `budget`, resolving `[F#]` IDs from `id_map`
    /// (keyed by sanitized item text) *before* running [`detect_numeric_conflicts`] so conflict
    /// citations always match persistent `ledger.facts` IDs across continuation turns.
    ///
    /// // ARCH: ARCHITECTURE.md §6.6 & §6.7 (`SL-3`) — ensures conflict labels never collide on Turn 2+.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn pack_aligned(
        &self,
        budget: &PromptBudget,
        id_map: &HashMap<String, String>,
    ) -> PackedEvidence {
        if self.items.is_empty() || budget.max_items == 0 || budget.max_evidence_tokens == 0 {
            return PackedEvidence {
                omitted_count: self.items.len(),
                ..PackedEvidence::default()
            };
        }

        // 1. Rank deterministically: provenance tier ASC, relevance_score DESC, insertion index ASC.
        let mut indexed: Vec<(usize, &EvidenceItem)> = self.items.iter().enumerate().collect();
        indexed.sort_by(|(idx_a, a), (idx_b, b)| {
            a.provenance
                .priority_tier()
                .cmp(&b.provenance.priority_tier())
                .then_with(|| {
                    b.relevance_score
                        .partial_cmp(&a.relevance_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| idx_a.cmp(idx_b))
        });

        // 2. Deduplicate and greedily pack within token & item budgets.
        let mut seen_keys: HashSet<String> = HashSet::new();
        // FIX: High #3 — reserve all IDs from `id_map` so fallback IDs never collide with `[F1]..`.
        let mut used_ids: HashSet<String> = id_map.values().cloned().collect();
        let mut next_fallback_seq: u32 = 1;
        let mut selected: Vec<EvidenceItem> = Vec::new();
        let mut tokens_used: u32 = 0;
        let mut omitted_count: usize = 0;

        for (_, item) in indexed {
            // FIX: C4 — retain currency symbols in deduplication key so `€10M` and `£10M`
            // (or `$10M` and `₹10M`) are not collapsed as duplicates before conflict detection.
            let norm_key: String = item
                .text
                .chars()
                .filter(|c| c.is_alphanumeric() || is_currency_symbol(*c))
                .flat_map(char::to_lowercase)
                .collect();
            if norm_key.is_empty() || !seen_keys.insert(norm_key) {
                continue;
            }

            let item_tokens = crate::utils::tokens::estimate_tokens(&item.text)
                .saturating_add(crate::utils::tokens::estimate_tokens(
                    &item.provenance.format_label(),
                ))
                .max(1);

            if selected.len() >= budget.max_items
                || (tokens_used.saturating_add(item_tokens) > budget.max_evidence_tokens
                    && !selected.is_empty())
            {
                omitted_count += 1;
                continue;
            }

            let mut cloned = item.clone();
            cloned.id = if let Some(mapped_id) = id_map.get(&item.text) {
                used_ids.insert(mapped_id.clone());
                mapped_id.clone()
            } else {
                let mut candidate = format!("F{next_fallback_seq}");
                while used_ids.contains(&candidate) {
                    next_fallback_seq = next_fallback_seq.saturating_add(1);
                    candidate = format!("F{next_fallback_seq}");
                }
                next_fallback_seq = next_fallback_seq.saturating_add(1);
                used_ids.insert(candidate.clone());
                candidate
            };
            tokens_used = tokens_used.saturating_add(item_tokens);
            selected.push(cloned);
        }

        if !id_map.is_empty() {
            selected.sort_by_key(|it| {
                it.id
                    .strip_prefix('F')
                    .and_then(|n| n.parse::<u32>().ok())
                    .unwrap_or(u32::MAX)
            });
        }

        let conflicts = detect_numeric_conflicts(&selected);

        PackedEvidence {
            items: selected,
            conflicts,
            tokens_used,
            omitted_count,
        }
    }
}

fn is_currency_symbol(c: char) -> bool {
    matches!(c, '$' | '₹' | '€' | '£' | '¥')
}

/// Returns `Some(symbol)` when `tok` is a standalone single-character currency symbol (`$`, `₹`, `€`, `£`, `¥`).
///
/// # Panics
/// Never.
fn standalone_currency_symbol(tok: &str) -> Option<char> {
    let mut chars = tok.chars();
    let first = chars.next()?;
    if chars.next().is_none() && is_currency_symbol(first) {
        Some(first)
    } else {
        None
    }
}

/// Maps a lowercase ISO/local currency code (`usd`, `inr`, `rs`, `eur`, `gbp`, `jpy`) to its
/// canonical currency symbol.
///
/// # Panics
/// Never.
pub(crate) fn currency_code_to_symbol(tok: &str) -> Option<char> {
    if tok.eq_ignore_ascii_case("usd") {
        Some('$')
    } else if tok.eq_ignore_ascii_case("inr") || tok.eq_ignore_ascii_case("rs") {
        Some('₹')
    } else if tok.eq_ignore_ascii_case("eur") {
        Some('€')
    } else if tok.eq_ignore_ascii_case("gbp") {
        Some('£')
    } else if tok.eq_ignore_ascii_case("jpy") {
        Some('¥')
    } else {
        None
    }
}

/// Scale multipliers for cross-scale currency normalization (`G2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum CurrencyScale {
    None,
    Thousand,
    Lakh,
    Million,
    Crore,
    Billion,
}

impl CurrencyScale {
    /// Parses an attached scale suffix (`k`/`thousand`, `m`/`mn`/`million`,
    /// `b`/`bn`/`billion`, `l`/`lakh`/`lakhs`, `cr`/`crore`/`crores`).
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub(crate) fn from_token(raw: Option<&str>) -> Self {
        let Some(tok) = raw else {
            return Self::None;
        };
        if tok.eq_ignore_ascii_case("k") {
            Self::Thousand
        } else if tok.eq_ignore_ascii_case("m") {
            Self::Million
        } else if tok.eq_ignore_ascii_case("b") {
            Self::Billion
        } else if tok.eq_ignore_ascii_case("l") {
            Self::Lakh
        } else {
            Self::from_whitespace_token(Some(tok))
        }
    }

    /// Parses only multi-character whitespace-separated scale words (`thousand`/`thousands`,
    /// `million`/`millions`, `billion`/`billions`, `lakh`/`lakhs`, `crore`/`crores`, `mn`, `bn`,
    /// `cr`), rejecting bare single-letter `k`/`m`/`b`/`l` (`H1`).
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub(crate) fn from_whitespace_token(raw: Option<&str>) -> Self {
        let Some(tok) = raw else {
            return Self::None;
        };
        if tok.eq_ignore_ascii_case("thousand") || tok.eq_ignore_ascii_case("thousands") {
            Self::Thousand
        } else if tok.eq_ignore_ascii_case("mn")
            || tok.eq_ignore_ascii_case("million")
            || tok.eq_ignore_ascii_case("millions")
        {
            Self::Million
        } else if tok.eq_ignore_ascii_case("bn")
            || tok.eq_ignore_ascii_case("billion")
            || tok.eq_ignore_ascii_case("billions")
        {
            Self::Billion
        } else if tok.eq_ignore_ascii_case("lakh") || tok.eq_ignore_ascii_case("lakhs") {
            Self::Lakh
        } else if tok.eq_ignore_ascii_case("cr")
            || tok.eq_ignore_ascii_case("crore")
            || tok.eq_ignore_ascii_case("crores")
        {
            Self::Crore
        } else {
            Self::None
        }
    }

    /// Returns the exact integer multiplier in hundredths (cents/paise) per unit.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub(crate) const fn cents_multiplier(self) -> i128 {
        match self {
            Self::None => 100,
            Self::Thousand => 100_000,
            Self::Lakh => 10_000_000,
            Self::Million => 100_000_000,
            Self::Crore => 1_000_000_000,
            Self::Billion => 100_000_000_000,
        }
    }

    /// Returns the scalar multiplier (`1.0`, `1_000.0`, `100_000.0`, `1_000_000.0`,
    /// `10_000_000.0`, or `1_000_000_000.0`).
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub(crate) const fn multiplier(self) -> f64 {
        match self {
            Self::None => 1.0,
            Self::Thousand => 1_000.0,
            Self::Lakh => 100_000.0,
            Self::Million => 1_000_000.0,
            Self::Crore => 10_000_000.0,
            Self::Billion => 1_000_000_000.0,
        }
    }

    /// Returns the short canonical display suffix (`""`, `"K"`, `"L"`, `"M"`, `"Cr"`, `"B"`).
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub(crate) const fn suffix(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Thousand => "K",
            Self::Lakh => "L",
            Self::Million => "M",
            Self::Crore => "Cr",
            Self::Billion => "B",
        }
    }
}

/// Canonical currency figure normalized to exact integer hundredths (`cents` / paise) (`G2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NormalizedCurrency {
    pub(crate) symbol: char,
    pub(crate) cents: i128,
    pub(crate) scale: CurrencyScale,
    pub(crate) display: String,
}

/// Parses a decimal number string (`num_str`) with `scale` into exact integer hundredths
/// (`cents` / paise), validating finiteness and bounds with zero `unwrap` or lossy `as` casts.
///
/// # Panics
/// Never.
fn parse_decimal_to_cents(num_str: &str, scale: CurrencyScale) -> Option<i128> {
    let trimmed = num_str.trim();
    let val = trimmed.parse::<f64>().ok()?;
    if !val.is_finite() {
        return None;
    }
    let approx_cents = val * scale.multiplier() * 100.0;
    if !approx_cents.is_finite() || approx_cents.abs() > 1e30 {
        return None;
    }

    let (neg, unsigned) = if let Some(rest) = trimmed.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix('+') {
        (false, rest)
    } else {
        (false, trimmed)
    };

    let (int_part, frac_part) = unsigned.split_once('.').unwrap_or((unsigned, ""));
    if (int_part.is_empty() && frac_part.is_empty())
        || !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }

    let int_val: i128 = if int_part.is_empty() {
        0
    } else {
        int_part.parse().ok()?
    };
    let mut place = scale.cents_multiplier();
    let mut total = int_val.checked_mul(place)?;

    for &b in frac_part.as_bytes() {
        let digit = i128::from(b - b'0');
        if place > 1 {
            place /= 10;
            total = total.checked_add(digit.checked_mul(place)?)?;
        } else {
            if digit >= 5 {
                total = total.checked_add(1)?;
            }
            break;
        }
    }

    if neg {
        total.checked_neg()
    } else {
        Some(total)
    }
}

/// Formats `abs` cents scaled by `unit_cents` with up to 2 decimals (trimming trailing zeros).
///
/// # Panics
/// Never.
fn format_scaled_u128(sym: char, sign: &str, abs: u128, unit_cents: u128, suffix: &str) -> String {
    let hundredths = abs.saturating_mul(100).saturating_add(unit_cents / 2) / unit_cents;
    let whole = hundredths / 100;
    let frac = hundredths % 100;
    if frac == 0 {
        format!("{sign}{sym}{whole}{suffix}")
    } else if frac.is_multiple_of(10) {
        format!("{sign}{sym}{whole}.{}{suffix}", frac / 10)
    } else {
        format!("{sign}{sym}{whole}.{frac:02}{suffix}")
    }
}

/// Formats canonical `cents` (hundredths of a currency unit) into a human-readable currency
/// string (`$2M`, `$2.4M`, `$100K`, `₹1 Cr`, `₹50 L`, `$1200`), never leaking raw cents (`G2`).
///
/// # Panics
/// Never.
#[must_use]
pub(crate) fn format_canonical_currency(sym: char, cents: i128) -> String {
    let sign = if cents < 0 { "-" } else { "" };
    let abs = cents.unsigned_abs();
    if sym == '₹' {
        if abs >= 1_000_000_000 {
            return format_scaled_u128(sym, sign, abs, 1_000_000_000, " Cr");
        }
        if abs >= 10_000_000 {
            return format_scaled_u128(sym, sign, abs, 10_000_000, " L");
        }
        if abs >= 1_000_000 {
            return format_scaled_u128(sym, sign, abs, 100_000, "K");
        }
    } else {
        if abs >= 100_000_000_000 {
            return format_scaled_u128(sym, sign, abs, 100_000_000_000, "B");
        }
        if abs >= 100_000_000 {
            return format_scaled_u128(sym, sign, abs, 100_000_000, "M");
        }
        if abs >= 1_000_000 {
            return format_scaled_u128(sym, sign, abs, 100_000, "K");
        }
    }
    let whole = abs / 100;
    let rem = abs % 100;
    if rem == 0 {
        format!("{sign}{sym}{whole}")
    } else {
        format!("{sign}{sym}{whole}.{rem:02}")
    }
}

/// Normalizes a currency symbol, raw decimal number string, and optional scale token into
/// canonical hundredths (`i128`) and human-readable display string (`G2`).
///
/// # Panics
/// Never.
#[must_use]
pub(crate) fn parse_normalized_currency(
    sym: char,
    num_str: &str,
    scale_tok: Option<&str>,
) -> Option<NormalizedCurrency> {
    let scale = CurrencyScale::from_token(scale_tok);
    let cents = parse_decimal_to_cents(num_str, scale)?;
    let display = format_canonical_currency(sym, cents);
    Some(NormalizedCurrency {
        symbol: sym,
        cents,
        scale,
        display,
    })
}

/// Splits an attached numeric+scale token (e.g., `"2m"`, `"2.4mn"`, `"10cr"`, `"100l"`) into
/// `(decimal_part, CurrencyScale)`, rejecting hyphenated ranges like `"10m-20m"` or `"10-year"`.
///
/// # Panics
/// Never.
fn split_num_and_scale(body: &str) -> Option<(&str, CurrencyScale)> {
    const SUFFIXES: &[(&str, CurrencyScale)] = &[
        ("thousands", CurrencyScale::Thousand),
        ("thousand", CurrencyScale::Thousand),
        ("millions", CurrencyScale::Million),
        ("million", CurrencyScale::Million),
        ("billions", CurrencyScale::Billion),
        ("billion", CurrencyScale::Billion),
        ("crores", CurrencyScale::Crore),
        ("crore", CurrencyScale::Crore),
        ("lakhs", CurrencyScale::Lakh),
        ("lakh", CurrencyScale::Lakh),
        ("mn", CurrencyScale::Million),
        ("bn", CurrencyScale::Billion),
        ("cr", CurrencyScale::Crore),
        ("k", CurrencyScale::Thousand),
        ("m", CurrencyScale::Million),
        ("b", CurrencyScale::Billion),
        ("l", CurrencyScale::Lakh),
    ];

    let (num_part, scale) = SUFFIXES
        .iter()
        .find_map(|(suf, sc)| body.strip_suffix(suf).map(|stem| (stem, *sc)))
        .unwrap_or((body, CurrencyScale::None));

    // Reject internal hyphens (e.g. `1m-2m`, `10-year`) while allowing an optional leading sign.
    let unsigned = num_part
        .strip_prefix('-')
        .or_else(|| num_part.strip_prefix('+'))
        .unwrap_or(num_part);
    if unsigned.is_empty()
        || !unsigned.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        || unsigned.bytes().filter(|&b| b == b'.').count() > 1
        || !unsigned.bytes().any(|b| b.is_ascii_digit())
    {
        return None;
    }

    Some((num_part, scale))
}

/// Strips an optional leading `'-'` or `'+'` sign from `tok`, returning `(sign, rest)`.
///
/// # Panics
/// Never.
fn split_leading_sign(tok: &str) -> (Option<char>, &str) {
    if let Some(rest) = tok.strip_prefix('-') {
        (Some('-'), rest)
    } else if let Some(rest) = tok.strip_prefix('+') {
        (Some('+'), rest)
    } else {
        (None, tok)
    }
}

/// Resolves a trailing currency code (`2 million USD`, `100 USD`) when not separated by punctuation.
///
/// # Panics
/// Never.
fn resolve_trailing_currency_code(
    tok_value: &str,
    tok_sign: Option<char>,
    next: Option<&NumericStreamToken>,
    next_next: Option<&NumericStreamToken>,
    used_next_scale: bool,
) -> Option<(char, Option<char>, String)> {
    let trailing_tok =
        if used_next_scale { next_next } else { next }.filter(|t| !t.had_leading_break)?;
    let sym = currency_code_to_symbol(&trailing_tok.value)?;
    let surface = if used_next_scale {
        if let Some(n) = next {
            format!("{tok_value} {} {}", n.value, trailing_tok.value)
        } else {
            format!("{tok_value} {}", trailing_tok.value)
        }
    } else {
        format!("{tok_value} {}", trailing_tok.value)
    };
    Some((sym, tok_sign, surface))
}

/// Resolves a currency figure and its surface display phrase at `tokens[idx]` (supporting
/// leading signs such as `-$2M` / `-USD 2M`, attached suffixes `$2M` / `$500K` / `₹10L`,
/// and non-punctuation-separated multi-char scales / currency codes) (`H1`, `M3`).
///
/// # Panics
/// Never.
fn resolve_currency_at_token(
    tokens: &[NumericStreamToken],
    idx: usize,
) -> Option<(NormalizedCurrency, String)> {
    let tok = tokens.get(idx)?;
    let prev = idx.checked_sub(1).and_then(|i| tokens.get(i));
    let next = tokens.get(idx + 1);
    let next_next = tokens.get(idx + 2);

    let (tok_sign, after_sign) = split_leading_sign(&tok.value);
    let (sym_from_tok, body) = match after_sign.chars().next() {
        Some(c) if is_currency_symbol(c) => (Some(c), after_sign.get(c.len_utf8()..)?),
        _ => (None, after_sign),
    };

    let (num_part, attached_scale) = split_num_and_scale(body)?;
    let (scale, used_next_scale) = if attached_scale == CurrencyScale::None {
        match next.filter(|n| !n.had_leading_break) {
            Some(n) => {
                let ws_scale = CurrencyScale::from_whitespace_token(Some(n.value.as_str()));
                if ws_scale == CurrencyScale::None {
                    (CurrencyScale::None, false)
                } else {
                    (ws_scale, true)
                }
            }
            None => (CurrencyScale::None, false),
        }
    } else {
        (attached_scale, false)
    };

    let (sym, final_sign, surface) = if let Some(sym) = sym_from_tok {
        let surface = match next.filter(|_| used_next_scale) {
            Some(n) => format!("{} {}", tok.value, n.value),
            None => tok.value.clone(),
        };
        (sym, tok_sign, surface)
    } else if !tok.had_leading_break {
        if let Some((prev_sym, prev_sign, prev_val)) = prev.and_then(|p| {
            let (p_sign, p_body) = split_leading_sign(&p.value);
            standalone_currency_symbol(p_body)
                .or_else(|| currency_code_to_symbol(p_body))
                .map(|s| (s, p_sign, p.value.as_str()))
        }) {
            let combined_sign = if tok_sign == Some('-') || prev_sign == Some('-') {
                Some('-')
            } else {
                tok_sign.or(prev_sign)
            };
            let surface = match next.filter(|_| used_next_scale) {
                Some(n) => format!("{prev_val} {} {}", tok.value, n.value),
                None => format!("{prev_val} {}", tok.value),
            };
            (prev_sym, combined_sign, surface)
        } else {
            resolve_trailing_currency_code(&tok.value, tok_sign, next, next_next, used_next_scale)?
        }
    } else {
        resolve_trailing_currency_code(&tok.value, tok_sign, next, next_next, used_next_scale)?
    };

    let signed_num = if final_sign == Some('-') && !num_part.starts_with('-') {
        format!("-{num_part}")
    } else {
        num_part.to_string()
    };
    let cents = parse_decimal_to_cents(&signed_num, scale)?;
    let display = format_canonical_currency(sym, cents);
    Some((
        NormalizedCurrency {
            symbol: sym,
            cents,
            scale,
            display,
        },
        surface,
    ))
}

/// Removes grouping commas between ASCII digits (`10,000` -> `10000`, `1,00,000` -> `100000`)
/// while leaving non-numeric punctuation commas untouched.
///
/// # Panics
/// Never.
pub(crate) fn strip_digit_grouping_commas(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == ','
            && out.chars().last().is_some_and(|p| p.is_ascii_digit())
            && chars.peek().is_some_and(char::is_ascii_digit)
        {
            continue;
        }
        out.push(c);
    }
    out
}

/// Normalizes XML entities and curly apostrophes (`\u{2019}` -> `'`) before extracting
/// domain terms, numeric tokens, or temporal qualifiers.
///
/// # Panics
/// Never.
fn normalize_evidence_text(text: &str) -> String {
    crate::utils::security::unescape_xml_entities(text).replace('\u{2019}', "'")
}

/// Extracts canonical numeric keys (including cross-scale currency keys `curr:<sym>:<cents>`)
/// paired with human-readable display strings (`$2M`, `$2.4M`, `₹1 Cr`, etc.) so equivalent
/// amounts like `$2M`, `$2,000K`, and `$2,000,000` match without leaking raw cents (`G2`).
///
/// // FIX: C4 / H3 / M6 / G2 — XML-unescapes input, excludes pure temporal/version tokens,
/// // and normalizes cross-scale currency figures to canonical hundredths.
///
/// # Panics
/// Never.
fn extract_numeric_signature(text: &str) -> (HashSet<String>, HashMap<String, String>) {
    let normalized = strip_digit_grouping_commas(&normalize_evidence_text(text));
    let tokens = tokenize_numeric_stream(&normalized);
    let mut keys = HashSet::new();
    let mut displays = HashMap::new();

    for (idx, tok) in tokens.iter().enumerate() {
        if !tok.value.chars().any(|c| c.is_ascii_digit()) {
            continue;
        }
        let prev_prev = idx.checked_sub(2).and_then(|i| tokens.get(i));
        let prev = idx.checked_sub(1).and_then(|i| tokens.get(i));
        let next = tokens.get(idx + 1);
        if is_pure_temporal_or_version_token(tok, prev_prev, prev, next) {
            continue;
        }
        if let Some((curr, display)) = resolve_currency_at_token(&tokens, idx) {
            let key = format!("curr:{}:{}", curr.symbol, curr.cents);
            displays.entry(key.clone()).or_insert(display);
            keys.insert(key);
        } else {
            displays
                .entry(tok.value.clone())
                .or_insert_with(|| tok.value.clone());
            keys.insert(tok.value.clone());
        }
    }

    (keys, displays)
}

#[derive(Debug, Clone)]
struct NumericStreamToken {
    value: String,
    had_leading_apos: bool,
    had_leading_slash: bool,
    had_leading_break: bool,
}

fn is_numeric_stream_break_char(c: char) -> bool {
    matches!(
        c,
        '.' | ';' | ',' | ':' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '\n' | '!' | '?'
    )
}

fn is_numeric_stream_delim(c: char) -> bool {
    !c.is_alphanumeric()
        && c != '.'
        && !is_currency_symbol(c)
        && c != '%'
        && c != '-'
        && c != '+'
        && c != '\''
}

/// Splits `normalized` text into lowercase tokens preserving `.`, `-`, `+`, `'`, `%`, and
/// currency symbols, while tracking leading apostrophes (`'26`), slash-joined tokens (`FY25/26`),
/// and punctuation breaks (`had_leading_break`) (`H1`, `M3`, `L-A`).
///
/// # Panics
/// Never.
fn tokenize_numeric_stream(normalized: &str) -> Vec<NumericStreamToken> {
    let mut out = Vec::new();
    let mut token_start: Option<usize> = None;
    let mut pending_slash = false;
    let mut pending_break = false;

    for (idx, c) in normalized
        .char_indices()
        .chain(std::iter::once((normalized.len(), ' ')))
    {
        if idx < normalized.len() && !is_numeric_stream_delim(c) {
            if token_start.is_none() {
                token_start = Some(idx);
            }
            continue;
        }

        if let Some(start) = token_start.take() {
            if let Some(raw) = normalized.get(start..idx) {
                let trailing_dot = raw.ends_with('.');
                let had_leading_apos = raw.starts_with('\'');
                let trimmed = raw
                    .trim_start_matches('\'')
                    .trim_end_matches(['\'', '.', '-', '+'])
                    .to_lowercase();
                let base = trimmed.strip_suffix("'s").unwrap_or(&trimmed);
                if !base.is_empty() && base != "-" && base != "+" {
                    out.push(NumericStreamToken {
                        value: base.to_string(),
                        had_leading_apos,
                        had_leading_slash: pending_slash,
                        had_leading_break: pending_break,
                    });
                    pending_slash = false;
                    pending_break = trailing_dot;
                } else if trailing_dot {
                    pending_break = true;
                }
            }
        }

        if idx < normalized.len() {
            if c == '/' {
                pending_slash = true;
            } else if is_numeric_stream_break_char(c) {
                pending_slash = false;
                pending_break = true;
            } else {
                pending_slash = false;
            }
        }
    }

    out
}

/// Returns `true` when `tok` represents a pure temporal or version qualifier (e.g., `2026`,
/// `fy26`, `q1`, `h2`, `v1.0`, `2026-03-15`, `fy2025-26`, `fy25/26`, `jan'26`) rather than a metric value.
///
/// # Panics
/// Never.
fn is_pure_temporal_or_version_token(
    tok: &NumericStreamToken,
    prev_prev: Option<&NumericStreamToken>,
    prev: Option<&NumericStreamToken>,
    next: Option<&NumericStreamToken>,
) -> bool {
    let s = tok.value.as_str();
    if s.chars().any(is_currency_symbol) || s.ends_with('%') {
        return false;
    }

    let prev_prev_str = prev_prev.map(|p| p.value.as_str());
    let prev_str = prev.map(|p| p.value.as_str());
    let next_str = next.map(|n| n.value.as_str());

    if normalize_version_token(s).is_some()
        || parse_iso_date_token(s).is_some()
        || parse_fiscal_range_token(s).is_some()
        || parse_quarter_code(s).is_some()
        || parse_half_year_code(s).is_some()
        || matches_compound_period(s)
        || matches_apostrophe_period(s)
    {
        return true;
    }

    if let Some(rest) = s.strip_prefix("fy") {
        if parse_four_digit_year(rest).is_some() || parse_two_digit_year(rest).is_some() {
            return true;
        }
    }

    // L-A: Suppress trailing 2-digit ending year in slash-joined fiscal ranges (`FY25/26`, `FY2025/26`, `2025/26`).
    if tok.had_leading_slash && s.len() == 2 && s.bytes().all(|b| b.is_ascii_digit()) {
        if let Some(prev_tok) = prev_str {
            let range_candidate = format!("{prev_tok}/{s}");
            if parse_fiscal_range_token(&range_candidate).is_some() {
                return true;
            }
            if prev_prev_str == Some("fy") {
                let fy_candidate = format!("fy{prev_tok}/{s}");
                if parse_fiscal_range_token(&fy_candidate).is_some() {
                    return true;
                }
            }
        }
    }

    // M-A: Require at least one explicit temporal anchor in hyphenated period expressions
    // so plain numeric ranges like `12-18` (e.g. `"Runway is 12-18 months"`) are preserved.
    if s.contains('-') && !s.starts_with('-') {
        let parts: Vec<&str> = s.split('-').collect();
        let has_temporal_anchor = parts.iter().any(|p| {
            parse_quarter_code(p).is_some()
                || parse_half_year_code(p).is_some()
                || parse_four_digit_year(p).is_some()
                || parse_unambiguous_month(p).is_some()
                || matches!(*p, "mar" | "march" | "may")
        });
        let all_period_parts = parts.iter().all(|p| {
            parse_quarter_code(p).is_some()
                || parse_half_year_code(p).is_some()
                || parse_four_digit_year(p).is_some()
                || parse_unambiguous_month(p).is_some()
                || matches!(*p, "mar" | "march" | "may")
                || is_calendar_day(p)
        });
        if has_temporal_anchor && all_period_parts {
            return true;
        }
    }

    if parse_four_digit_year(s).is_some() && !is_quantity_guarded_year(prev_str, next_str) {
        return true;
    }

    if parse_two_digit_year(s).is_some()
        && is_spaced_two_digit_year_context(tok, prev_str, next_str)
    {
        return true;
    }

    false
}

/// Numeric unit classification used to disambiguate single-term KPI conflicts (`H1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum UnitClass {
    Currency(char),
    Percent,
    Ratio,
    Duration,
    PlainCount,
}

/// Extracts [`UnitClass`] tags for all non-temporal numeric values in `text`.
///
/// # Panics
/// Never.
fn extract_unit_classes(text: &str) -> HashSet<UnitClass> {
    let normalized = strip_digit_grouping_commas(&normalize_evidence_text(text));
    let tokens = tokenize_numeric_stream(&normalized);
    let mut classes = HashSet::new();

    for (idx, tok) in tokens.iter().enumerate() {
        if !tok.value.chars().any(|c| c.is_ascii_digit()) {
            continue;
        }
        let prev_prev = idx.checked_sub(2).and_then(|i| tokens.get(i));
        let prev = idx.checked_sub(1).and_then(|i| tokens.get(i));
        let next = tokens.get(idx + 1);
        if is_pure_temporal_or_version_token(tok, prev_prev, prev, next) {
            continue;
        }

        if let Some((curr, _)) = resolve_currency_at_token(&tokens, idx) {
            classes.insert(UnitClass::Currency(curr.symbol));
            continue;
        }
        let s = tok.value.as_str();
        if s.ends_with('%') {
            classes.insert(UnitClass::Percent);
            continue;
        }
        if let Some(stem) = s.strip_suffix('x') {
            if stem.chars().last().is_some_and(|c| c.is_ascii_digit()) {
                classes.insert(UnitClass::Ratio);
                continue;
            }
        }

        let next_word = next.map(|n| n.value.as_str());
        if matches!(next_word, Some("percent" | "pct")) {
            classes.insert(UnitClass::Percent);
        } else if next_word.is_some_and(is_duration_unit) {
            classes.insert(UnitClass::Duration);
        } else {
            classes.insert(UnitClass::PlainCount);
        }
    }

    classes
}

/// High-signal 2- and 3-character founder, finance, and diligence KPI acronyms that carry
/// strong domain identity even though they are shorter than 4 characters.
///
/// // FIX: G1 — retains short acronyms (`arr`, `mrr`, `cac`, `ltv`, `irr`, etc.) so founder
/// // financial statements are linked rather than silently skipped by the `len >= 4` filter.
const HIGH_SIGNAL_SHORT_DOMAIN_TERMS: &[&str] = &[
    "arr", "mrr", "nrr", "grr", "cac", "ltv", "gmv", "cap", "roi", "kpi", "ipo", "tax", "ev",
    "irr", "acv", "fcf", "tam", "sam", "som", "dpi", "dso", "dpo", "mfn", "rsu", "iso", "nso",
    "ebt", "eps", "nav", "apr", "apy", "sla", "nda", "msa",
];

/// Unambiguous financial and founder KPI terms where sharing even a single metric term
/// (alongside compatible periods, compatible unit classes, and no opposing qualifiers) indicates
/// a real conflict.
///
/// // FIX: G1 — allows concise single-KPI assertions like `"ARR was $4.2M"` vs `"ARR was $4.8M"`
/// // to surface contradictions without triggering false positives on generic nouns like `"company"`.
const SINGLE_TERM_CONFLICT_KPIS: &[&str] = &[
    "arr",
    "mrr",
    "nrr",
    "grr",
    "cac",
    "ltv",
    "gmv",
    "ebitda",
    "revenue",
    "burn",
    "runway",
    "churn",
    "valuation",
    "margin",
    "profit",
    "irr",
    "acv",
    "fcf",
    "arpu",
];

/// Extracts meaningful domain content terms (`len >= 4`, non-numeric, non-stopword) plus
/// [`HIGH_SIGNAL_SHORT_DOMAIN_TERMS`] from an evidence string for linking potentially
/// conflicting claims.
///
/// # Panics
/// Never.
fn extract_domain_terms(text: &str) -> HashSet<String> {
    let normalized = normalize_evidence_text(text);
    normalized
        .split(|c: char| !c.is_alphabetic())
        .map(str::to_lowercase)
        .filter(|w| {
            HIGH_SIGNAL_SHORT_DOMAIN_TERMS.contains(&w.as_str())
                || (w.len() >= 4
                    && !matches!(
                        w.as_str(),
                        "this"
                            | "that"
                            | "with"
                            | "from"
                            | "they"
                            | "have"
                            | "were"
                            | "been"
                            | "about"
                            | "there"
                            | "their"
                            | "which"
                            | "where"
                            | "when"
                            | "total"
                            | "reported"
                            | "according"
                            | "source"
                    ))
        })
        .collect()
}

/// Extracts all lowercase alphabetic whole-word tokens from `text` for single-KPI
/// qualifier disambiguation.
///
/// # Panics
/// Never.
pub(crate) fn extract_alpha_words(text: &str) -> HashSet<String> {
    normalize_evidence_text(text)
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

const NON_FINANCIAL_MARGIN_WORDS: &[&str] = &[
    "page", "error", "safety", "css", "print", "border", "padding", "top", "bottom", "left",
    "right",
];

const NON_FINANCIAL_BURN_WORDS: &[&str] = &[
    "calorie", "calories", "fat", "cpu", "battery", "fuel", "wood", "sun", "skin",
];

/// Returns `true` if any word in `words` appears in `list`.
///
/// # Panics
/// Never.
fn contains_any_word(words: &HashSet<String>, list: &[&str]) -> bool {
    list.iter().any(|w| words.contains(*w))
}

/// Returns `true` if a single-term KPI match (`shared.len() == 1`) is actually comparing
/// incompatible sub-metrics, segments, accounting bases, regions, or non-financial domains (`H1`).
///
/// # Panics
/// Never.
pub(crate) fn has_opposing_single_kpi_qualifiers(
    kpi: &str,
    words_i: &HashSet<String>,
    words_j: &HashSet<String>,
) -> bool {
    if kpi == "margin"
        && (contains_any_word(words_i, NON_FINANCIAL_MARGIN_WORDS)
            || contains_any_word(words_j, NON_FINANCIAL_MARGIN_WORDS))
    {
        return true;
    }

    if kpi == "burn"
        && (contains_any_word(words_i, NON_FINANCIAL_BURN_WORDS)
            || contains_any_word(words_j, NON_FINANCIAL_BURN_WORDS))
    {
        return true;
    }

    // M-B: Deterministic tuple comparison for derivative modifiers (`payback`, `multiple`, `ratio`)
    // vs standalone KPI so HashSet iteration order never alters conflict outcomes.
    let deriv_i = (
        words_i.contains("payback"),
        words_i.contains("multiple"),
        words_i.contains("ratio"),
    );
    let deriv_j = (
        words_j.contains("payback"),
        words_j.contains("multiple"),
        words_j.contains("ratio"),
    );
    if deriv_i != deriv_j {
        return true;
    }

    let opposing_axes: &[&[&[&str]]] = &[
        &[&["gross"], &["net"], &["operating"], &["adjusted"]],
        &[&["pre"], &["post"]],
        &[
            &[
                "target",
                "forecast",
                "projected",
                "budget",
                "plan",
                "planned",
                "estimated",
            ],
            &["actual", "reported", "realized"],
        ],
        &[&["logo"], &["dollar"]],
        &[
            &["enterprise"],
            &["smb", "midmarket"],
            &["consumer", "retail"],
        ],
        &[&["monthly"], &["annual", "annually", "yearly"]],
        &[
            &["us"],
            &["na"],
            &["emea"],
            &["apac"],
            &["europe"],
            &["india"],
            &["uk"],
            &["asia"],
            &["north"],
            &["south"],
        ],
    ];

    for axis in opposing_axes {
        let idx_i = find_axis_buckets(words_i, axis);
        let idx_j = find_axis_buckets(words_j, axis);
        if !idx_i.is_empty() && !idx_j.is_empty() && idx_i.is_disjoint(&idx_j) {
            return true;
        }
    }

    false
}

/// Returns the set of bucket indices along an opposing-qualifier axis that match `words`.
///
/// # Panics
/// Never.
fn find_axis_buckets(words: &HashSet<String>, axis: &[&[&str]]) -> HashSet<usize> {
    let mut matched = HashSet::new();
    for (idx, bucket) in axis.iter().enumerate() {
        if bucket.iter().any(|kw| words.contains(*kw)) {
            matched.insert(idx);
        }
    }
    matched
}

/// Structured temporal and version qualifiers extracted from an evidence item.
///
/// // ARCH: ARCHITECTURE.md §6.6 — compares each period dimension independently and via a 12-bit
/// // month mask so distinct quarters (`Q1 2026` vs `Q2 2026`), half-years (`H1` vs `H2`), months
/// // (`Q1 2026` vs `May 2026`), or versions (`v1` vs `v2`) are never treated as identical merely
/// // because they share a year.
/// // FIX: G5 — replaces flat `HashSet<String>` qualifier comparison with dimension-typed sets.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PeriodQualifiers {
    years: HashSet<u16>,
    quarters: HashSet<u8>,
    half_years: HashSet<u8>,
    months: HashSet<u8>,
    versions: HashSet<String>,
}

impl PeriodQualifiers {
    /// Converts `months`, `quarters`, and `half_years` into a 12-bit month-coverage mask
    /// (`Jan = 1 << 0` .. `Dec = 1 << 11`) for cross-granularity compatibility checks (`M5`).
    ///
    /// # Panics
    /// Never.
    fn month_mask(&self) -> u16 {
        let mut mask = 0u16;
        for &m in &self.months {
            if (1..=12).contains(&m) {
                mask |= 1u16 << (m - 1);
            }
        }
        for &q in &self.quarters {
            match q {
                1 => mask |= 0b0000_0000_0111,
                2 => mask |= 0b0000_0011_1000,
                3 => mask |= 0b0001_1100_0000,
                4 => mask |= 0b1110_0000_0000,
                _ => {}
            }
        }
        for &h in &self.half_years {
            match h {
                1 => mask |= 0b0000_0011_1111,
                2 => mask |= 0b1111_1100_0000,
                _ => {}
            }
        }
        mask
    }

    /// Returns `true` if any non-empty temporal or version field on both `self` and `other`
    /// is disjoint (`years`, `quarters`, `half_years`, `months`, `versions`, or cross-granularity
    /// month mask).
    ///
    /// # Panics
    /// Never.
    pub(crate) fn are_periods_distinct(&self, other: &Self) -> bool {
        if (!self.years.is_empty()
            && !other.years.is_empty()
            && self.years.is_disjoint(&other.years))
            || (!self.quarters.is_empty()
                && !other.quarters.is_empty()
                && self.quarters.is_disjoint(&other.quarters))
            || (!self.half_years.is_empty()
                && !other.half_years.is_empty()
                && self.half_years.is_disjoint(&other.half_years))
            || (!self.months.is_empty()
                && !other.months.is_empty()
                && self.months.is_disjoint(&other.months))
            || (!self.versions.is_empty()
                && !other.versions.is_empty()
                && self.versions.is_disjoint(&other.versions))
        {
            return true;
        }

        let mask_a = self.month_mask();
        let mask_b = other.month_mask();
        mask_a != 0 && mask_b != 0 && (mask_a & mask_b) == 0
    }
}

/// Parses a 4-digit calendar year in `1900..=2099`.
///
/// # Panics
/// Never.
fn parse_four_digit_year(tok: &str) -> Option<u16> {
    if tok.len() == 4 && tok.bytes().all(|b| b.is_ascii_digit()) {
        let year = tok.parse::<u16>().ok()?;
        if (1900..=2099).contains(&year) {
            return Some(year);
        }
    }
    None
}

/// Expands a 2-digit year (`26` -> `2026`, `99` -> `1999`).
///
/// # Panics
/// Never.
fn parse_two_digit_year(tok: &str) -> Option<u16> {
    if tok.len() == 2 && tok.bytes().all(|b| b.is_ascii_digit()) {
        let yy = tok.parse::<u16>().ok()?;
        return Some(if yy >= 70 { 1900 + yy } else { 2000 + yy });
    }
    None
}

/// Parses a quarter code (`q1`..`q4`).
///
/// # Panics
/// Never.
fn parse_quarter_code(tok: &str) -> Option<u8> {
    match tok {
        "q1" => Some(1),
        "q2" => Some(2),
        "q3" => Some(3),
        "q4" => Some(4),
        _ => None,
    }
}

/// Parses a half-year code (`h1`..`h2`).
///
/// # Panics
/// Never.
fn parse_half_year_code(tok: &str) -> Option<u8> {
    match tok {
        "h1" => Some(1),
        "h2" => Some(2),
        _ => None,
    }
}

/// Returns `true` if `tok` is a duration unit noun (singular or plural).
///
/// # Panics
/// Never.
fn is_duration_unit(tok: &str) -> bool {
    matches!(
        tok,
        "day"
            | "days"
            | "week"
            | "weeks"
            | "month"
            | "months"
            | "year"
            | "years"
            | "hour"
            | "hours"
            | "minute"
            | "minutes"
            | "min"
            | "mins"
            | "ms"
    )
}

/// Returns `true` when `tok` is a valid calendar day `1..=31` (plain digits or exact English
/// ordinal such as `1st`, `2nd`, `3rd`, `15th`, `21st`, `31st`).
///
/// # Panics
/// Never.
fn is_calendar_day(tok: &str) -> bool {
    let (digits, suffix) = if let Some(d) = tok.strip_suffix("st") {
        (d, Some("st"))
    } else if let Some(d) = tok.strip_suffix("nd") {
        (d, Some("nd"))
    } else if let Some(d) = tok.strip_suffix("rd") {
        (d, Some("rd"))
    } else if let Some(d) = tok.strip_suffix("th") {
        (d, Some("th"))
    } else {
        (tok, None)
    };

    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let Ok(day) = digits.parse::<u8>() else {
        return false;
    };
    if !(1..=31).contains(&day) {
        return false;
    }

    let expected_suffix = match day {
        11..=13 => "th",
        _ => match day % 10 {
            1 => "st",
            2 => "nd",
            3 => "rd",
            _ => "th",
        },
    };

    suffix.is_none_or(|s| s == expected_suffix)
}

/// Returns `true` when `tok` is adjacent to currency/scale/count/duration units that indicate
/// a bare 4-digit number like `1950 USD` or `2000 users` is a quantity rather than a year (`M4`).
///
/// # Panics
/// Never.
fn is_quantity_guarded_year(prev: Option<&str>, next: Option<&str>) -> bool {
    let prev_is_currency = prev.is_some_and(|p| {
        standalone_currency_symbol(p).is_some() || currency_code_to_symbol(p).is_some()
    });
    let next_is_unit = next.is_some_and(|n| {
        currency_code_to_symbol(n).is_some()
            || matches!(
                n,
                "crore"
                    | "crores"
                    | "lakh"
                    | "lakhs"
                    | "million"
                    | "billion"
                    | "users"
                    | "customers"
                    | "employees"
                    | "seats"
                    | "shares"
                    | "units"
                    | "percent"
                    | "pct"
            )
            || is_duration_unit(n)
    });
    prev_is_currency || next_is_unit
}

/// Normalizes version tokens such as `v1.0` or `v2.0.0` to canonical `v1` / `v2` (`M5`).
///
/// # Panics
/// Never.
fn normalize_version_token(tok: &str) -> Option<String> {
    let rest = tok.strip_prefix('v')?;
    if rest.is_empty() {
        return None;
    }
    let mut segs: Vec<&str> = rest.split('.').collect();
    if !segs
        .iter()
        .all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    while segs.len() > 1 && segs.last() == Some(&"0") {
        segs.pop();
    }
    Some(format!("v{}", segs.join(".")))
}

/// Parses unambiguous full and abbreviated month names (`jan`..`dec`, excluding `mar`/`march`/`may`).
///
/// # Panics
/// Never.
fn parse_unambiguous_month(tok: &str) -> Option<u8> {
    match tok {
        "january" | "jan" => Some(1),
        "february" | "feb" => Some(2),
        "april" | "apr" => Some(4),
        "june" | "jun" => Some(6),
        "july" | "jul" => Some(7),
        "august" | "aug" => Some(8),
        "september" | "sep" | "sept" => Some(9),
        "october" | "oct" => Some(10),
        "november" | "nov" => Some(11),
        "december" | "dec" => Some(12),
        _ => None,
    }
}

/// Parses any month name or abbreviation (used when paired directly with a year, e.g. `May'26`).
///
/// # Panics
/// Never.
fn parse_any_month_with_year(tok: &str) -> Option<u8> {
    parse_unambiguous_month(tok).or(match tok {
        "march" | "mar" => Some(3),
        "may" => Some(5),
        _ => None,
    })
}

/// Parses ISO 8601 date prefixes `YYYY-MM-DD` and `YYYY-MM` into `(year, month)` (`M3`).
///
/// # Panics
/// Never.
fn parse_iso_date_token(tok: &str) -> Option<(u16, u8)> {
    if !tok.is_ascii() {
        return None;
    }
    if tok.len() == 10 && tok.get(4..5) == Some("-") && tok.get(7..8) == Some("-") {
        let y = parse_four_digit_year(tok.get(..4)?)?;
        let m_str = tok.get(5..7)?;
        let d_str = tok.get(8..10)?;
        if !m_str.bytes().all(|b| b.is_ascii_digit()) || !d_str.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let m = m_str.parse::<u8>().ok()?;
        let d = d_str.parse::<u8>().ok()?;
        if (1..=12).contains(&m) && (1..=31).contains(&d) {
            return Some((y, m));
        }
        return None;
    }
    if tok.len() == 7 && tok.get(4..5) == Some("-") {
        let y = parse_four_digit_year(tok.get(..4)?)?;
        let m_str = tok.get(5..7)?;
        if !m_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let m = m_str.parse::<u8>().ok()?;
        if (1..=12).contains(&m) {
            return Some((y, m));
        }
    }
    None
}

/// Parses fiscal year ranges (`FY2025-26`, `FY25-26`, `FY2025/26`, `FY25/26`, `2025-26`,
/// `2025/26`) and returns the canonical ending year (`2026`) (`M2`).
///
/// # Panics
/// Never.
fn parse_fiscal_range_token(tok: &str) -> Option<u16> {
    let (has_fy, body) = if let Some(rest) = tok.strip_prefix("fy") {
        (true, rest)
    } else {
        (false, tok)
    };
    let (left, right) = body.split_once('-').or_else(|| body.split_once('/'))?;

    let start_year = parse_four_digit_year(left).or_else(|| {
        if has_fy {
            parse_two_digit_year(left)
        } else {
            None
        }
    })?;

    if let Some(end_year) = parse_four_digit_year(right) {
        if end_year == start_year + 1 {
            return Some(end_year);
        }
        return None;
    }

    if right.len() == 2 && right.bytes().all(|b| b.is_ascii_digit()) {
        let yy = right.parse::<u16>().ok()?;
        // For bare `YYYY-MM`, avoid hijacking ISO `YYYY-01..=12` unless `FY` is explicit or `yy > 12`.
        if (has_fy || yy > 12) && yy == (start_year + 1) % 100 {
            return Some(start_year + 1);
        }
    }

    None
}

/// Parses apostrophe-joined period qualifiers (`Q1'26`, `H1'26`, `FY'26`, `Jan'26`, `May'26`),
/// returning `true` only when a qualifier was actually recognized (`M1`).
///
/// # Panics
/// Never.
fn parse_apostrophe_period_token(tok: &str, qualifiers: &mut PeriodQualifiers) -> bool {
    let Some((left, right)) = tok.split_once('\'') else {
        return false;
    };
    let year = parse_two_digit_year(right).or_else(|| parse_four_digit_year(right));

    if let Some(q) = parse_quarter_code(left) {
        qualifiers.quarters.insert(q);
        if let Some(y) = year {
            qualifiers.years.insert(y);
        }
        return true;
    }
    if let Some(h) = parse_half_year_code(left) {
        qualifiers.half_years.insert(h);
        if let Some(y) = year {
            qualifiers.years.insert(y);
        }
        return true;
    }
    if left == "fy" {
        if let Some(y) = year {
            qualifiers.years.insert(y);
            return true;
        }
        return false;
    }
    if let (Some(m), Some(y)) = (parse_any_month_with_year(left), year) {
        qualifiers.months.insert(m);
        qualifiers.years.insert(y);
        return true;
    }
    false
}

/// Returns `true` if `tok` matches an apostrophe-joined period qualifier (`M6`).
///
/// # Panics
/// Never.
fn matches_apostrophe_period(tok: &str) -> bool {
    let mut probe = PeriodQualifiers::default();
    parse_apostrophe_period_token(tok, &mut probe)
}

/// Inserts `y` and a parsed quarter/half-year subperiod (`p_part`) into `qualifiers`.
///
/// # Panics
/// Never.
fn insert_year_and_subperiod(y: u16, p_part: &str, qualifiers: &mut PeriodQualifiers) -> bool {
    if let Some(q) = parse_quarter_code(p_part) {
        qualifiers.years.insert(y);
        qualifiers.quarters.insert(q);
        return true;
    }
    if let Some(h) = parse_half_year_code(p_part) {
        qualifiers.years.insert(y);
        qualifiers.half_years.insert(h);
        return true;
    }
    false
}

/// Parses compound alphanumeric period tokens (`2026Q1`, `Q12026`, `2026H1`, `H12026`,
/// `FY26Q1`, `FY2026Q1`, `FY26H1`, `Q1FY26`, `Q2FY2026`, etc.) (`M3`).
///
/// # Panics
/// Never.
fn parse_compound_period_token(tok: &str, qualifiers: &mut PeriodQualifiers) -> bool {
    if !tok.is_ascii() {
        return false;
    }
    if tok.len() == 6 {
        if let (Some(y_part), Some(p_part)) = (tok.get(..4), tok.get(4..)) {
            if let Some(y) = parse_four_digit_year(y_part) {
                if insert_year_and_subperiod(y, p_part, qualifiers) {
                    return true;
                }
            }
        }
        if let (Some(p_part), Some(y_part)) = (tok.get(..2), tok.get(2..)) {
            if let Some(y) = parse_four_digit_year(y_part) {
                if insert_year_and_subperiod(y, p_part, qualifiers) {
                    return true;
                }
            }
        }
        // `<q|h><n>fy<yy>` e.g. `q1fy26`, `h1fy26`.
        if let (Some(p_part), Some("fy"), Some(yy_part)) =
            (tok.get(..2), tok.get(2..4), tok.get(4..))
        {
            if let Some(y) = parse_two_digit_year(yy_part) {
                if insert_year_and_subperiod(y, p_part, qualifiers) {
                    return true;
                }
            }
        }
    }

    if tok.len() == 8 {
        // `<q|h><n>fy<yyyy>` e.g. `q2fy2026`.
        if let (Some(p_part), Some("fy"), Some(y_part)) =
            (tok.get(..2), tok.get(2..4), tok.get(4..))
        {
            if let Some(y) = parse_four_digit_year(y_part) {
                if insert_year_and_subperiod(y, p_part, qualifiers) {
                    return true;
                }
            }
        }
    }

    // `fy<yy|yyyy><q|h><n>` e.g. `fy26q1`, `fy26h1`, `fy2026q1`.
    if let Some(rest) = tok.strip_prefix("fy") {
        if rest.len() == 4 {
            if let (Some(yy_part), Some(p_part)) = (rest.get(..2), rest.get(2..)) {
                if let Some(y) = parse_two_digit_year(yy_part) {
                    return insert_year_and_subperiod(y, p_part, qualifiers);
                }
            }
        } else if rest.len() == 6 {
            if let (Some(y_part), Some(p_part)) = (rest.get(..4), rest.get(4..)) {
                if let Some(y) = parse_four_digit_year(y_part) {
                    return insert_year_and_subperiod(y, p_part, qualifiers);
                }
            }
        }
    }

    false
}

/// Returns `true` if `tok` matches a compound period token (`M6`).
///
/// # Panics
/// Never.
fn matches_compound_period(tok: &str) -> bool {
    let mut probe = PeriodQualifiers::default();
    parse_compound_period_token(tok, &mut probe)
}

/// Returns `true` when a 2-digit number token is a spaced year after `fy`, `q1..q4`, `h1..h2`,
/// or `'26` after a month (`L1`).
///
/// # Panics
/// Never.
fn is_spaced_two_digit_year_context(
    tok: &NumericStreamToken,
    prev: Option<&str>,
    next: Option<&str>,
) -> bool {
    let guarded_next = next.is_some_and(|n| {
        n.starts_with('%') || currency_code_to_symbol(n).is_some() || is_duration_unit(n)
    });
    if guarded_next {
        return false;
    }
    let Some(p) = prev else {
        return false;
    };
    if p == "fy" || parse_quarter_code(p).is_some() || parse_half_year_code(p).is_some() {
        return true;
    }
    tok.had_leading_apos && parse_any_month_with_year(p).is_some()
}

#[derive(Debug, Clone)]
struct PeriodToken {
    value: String,
    had_leading_apos: bool,
}

/// Splits `normalized` text into Tier-1 tokens on whitespace and structural/table delimiters
/// (`, ; : ( ) [ ] { } " \ = | _`) while keeping `-`, `/`, and internal `'` intact so ISO
/// dates and fiscal ranges are recognized before Tier-2 splitting (`H2`, `M1`, `M2`, `M3`).
///
/// # Panics
/// Never.
fn tokenize_period_tier1(normalized: &str) -> Vec<PeriodToken> {
    normalized
        .split(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    ',' | ';'
                        | ':'
                        | '('
                        | ')'
                        | '['
                        | ']'
                        | '{'
                        | '}'
                        | '"'
                        | '\\'
                        | '='
                        | '|'
                        | '_'
                )
        })
        .filter_map(|raw| {
            let trimmed_dots = raw.trim_matches(|c: char| matches!(c, '.' | '?' | '!'));
            let had_leading_apos = trimmed_dots.starts_with('\'');
            let cleaned = trimmed_dots.trim_matches('\'').to_lowercase();
            let base = cleaned.strip_suffix("'s").unwrap_or(&cleaned);
            if base.is_empty() {
                None
            } else {
                Some(PeriodToken {
                    value: base.to_string(),
                    had_leading_apos,
                })
            }
        })
        .collect()
}

/// Runs Tier-1 ISO date and fiscal range extraction, returning remaining Tier-2 tokens (`H2`, `M2`, `M3`).
///
/// # Panics
/// Never.
fn preprocess_period_tokens(
    tier1: &[PeriodToken],
    qualifiers: &mut PeriodQualifiers,
) -> Vec<PeriodToken> {
    let mut tier2 = Vec::with_capacity(tier1.len());
    let mut skip_next = false;

    for (idx, tok) in tier1.iter().enumerate() {
        if skip_next {
            skip_next = false;
            continue;
        }
        let s = tok.value.as_str();
        if let Some((y, m)) = parse_iso_date_token(s) {
            qualifiers.years.insert(y);
            qualifiers.months.insert(m);
            continue;
        }
        if let Some(y) = parse_fiscal_range_token(s) {
            qualifiers.years.insert(y);
            continue;
        }
        if s == "fy" {
            if let Some(next_tok) = tier1.get(idx + 1) {
                let candidate = format!("fy{}", next_tok.value);
                if let Some(y) = parse_fiscal_range_token(&candidate) {
                    qualifiers.years.insert(y);
                    skip_next = true;
                    continue;
                }
            }
        }
        if !s.contains('-') && !s.contains('/') {
            tier2.push(tok.clone());
            continue;
        }
        for (sub_idx, sub) in s.split(['-', '/']).enumerate() {
            let sub_cleaned = sub.trim_matches('\'');
            let base = sub_cleaned.strip_suffix("'s").unwrap_or(sub_cleaned);
            if !base.is_empty() {
                tier2.push(PeriodToken {
                    value: base.to_string(),
                    had_leading_apos: sub_idx == 0 && tok.had_leading_apos,
                });
            }
        }
    }

    tier2
}

/// Extracts structured temporal/period/version qualifiers (`years`, `quarters`, `half_years`,
/// `months`, `versions`) so metrics from distinct time periods or versions are not falsely
/// flagged as contradictions.
///
/// # Panics
/// Never.
pub(crate) fn extract_period_qualifiers(text: &str) -> PeriodQualifiers {
    let normalized = normalize_evidence_text(text);
    let tier1 = tokenize_period_tier1(&normalized);
    let mut qualifiers = PeriodQualifiers::default();
    let tokens = preprocess_period_tokens(&tier1, &mut qualifiers);

    for (idx, tok) in tokens.iter().enumerate() {
        let prev = idx.checked_sub(1).and_then(|i| tokens.get(i));
        let prev_prev = idx.checked_sub(2).and_then(|i| tokens.get(i));
        let next = tokens.get(idx + 1);
        let next_next = tokens.get(idx + 2);
        let prev_str = prev.map(|t| t.value.as_str());
        let next_str = next.map(|t| t.value.as_str());
        let s = tok.value.as_str();

        if parse_apostrophe_period_token(s, &mut qualifiers) {
            continue;
        }
        if let Some(y) = parse_four_digit_year(s) {
            if !is_quantity_guarded_year(prev_str, next_str) {
                qualifiers.years.insert(y);
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix("fy") {
            if let Some(y) = parse_four_digit_year(rest).or_else(|| parse_two_digit_year(rest)) {
                qualifiers.years.insert(y);
                continue;
            }
        }
        if s == "fy" {
            if let Some(y) = next_str.and_then(parse_two_digit_year) {
                qualifiers.years.insert(y);
            }
            continue;
        }
        if let Some(q) = parse_quarter_code(s) {
            qualifiers.quarters.insert(q);
            if let Some(n) = next {
                if let Some(y) = parse_two_digit_year(&n.value) {
                    if is_spaced_two_digit_year_context(
                        &NumericStreamToken {
                            value: n.value.clone(),
                            had_leading_apos: n.had_leading_apos,
                            had_leading_slash: false,
                            had_leading_break: false,
                        },
                        Some(s),
                        next_next.map(|t| t.value.as_str()),
                    ) {
                        qualifiers.years.insert(y);
                    }
                }
            }
            continue;
        }
        if let Some(h) = parse_half_year_code(s) {
            qualifiers.half_years.insert(h);
            if let Some(n) = next {
                if let Some(y) = parse_two_digit_year(&n.value) {
                    if is_spaced_two_digit_year_context(
                        &NumericStreamToken {
                            value: n.value.clone(),
                            had_leading_apos: n.had_leading_apos,
                            had_leading_slash: false,
                            had_leading_break: false,
                        },
                        Some(s),
                        next_next.map(|t| t.value.as_str()),
                    ) {
                        qualifiers.years.insert(y);
                    }
                }
            }
            continue;
        }
        if parse_compound_period_token(s, &mut qualifiers) {
            continue;
        }
        if let Some(ver) = normalize_version_token(s) {
            qualifiers.versions.insert(ver);
            continue;
        }
        if let Some(m) = parse_unambiguous_month(s) {
            qualifiers.months.insert(m);
            if let Some(n) = next {
                if n.had_leading_apos {
                    if let Some(y) = parse_two_digit_year(&n.value) {
                        qualifiers.years.insert(y);
                    }
                }
            }
            continue;
        }

        if let Some(m) = parse_ambiguous_month(s, prev, prev_prev, next, next_next, &mut qualifiers)
        {
            qualifiers.months.insert(m);
        }
    }

    qualifiers
}

/// Guards ambiguous month tokens (`march`, `mar`, `may`) by requiring an adjacent non-quantity
/// 4-digit year, spaced apostrophe year (`May '26`), or non-duration calendar day `1..=31` (`L2`).
///
/// # Panics
/// Never.
fn parse_ambiguous_month(
    tok: &str,
    prev: Option<&PeriodToken>,
    prev_prev: Option<&PeriodToken>,
    next: Option<&PeriodToken>,
    next_next: Option<&PeriodToken>,
    qualifiers: &mut PeriodQualifiers,
) -> Option<u8> {
    if !matches!(tok, "march" | "mar" | "may") {
        return None;
    }

    let prev_str = prev.map(|t| t.value.as_str());
    let prev_prev_str = prev_prev.map(|t| t.value.as_str());
    let next_str = next.map(|t| t.value.as_str());
    let next_next_str = next_next.map(|t| t.value.as_str());

    let adj_year = prev_str
        .and_then(parse_four_digit_year)
        .is_some_and(|_| !is_quantity_guarded_year(prev_prev_str, Some(tok)))
        || next_str
            .and_then(parse_four_digit_year)
            .is_some_and(|_| !is_quantity_guarded_year(Some(tok), next_next_str));

    let spaced_apos_year = next
        .filter(|n| n.had_leading_apos)
        .and_then(|n| parse_two_digit_year(&n.value));
    if let Some(y) = spaced_apos_year {
        qualifiers.years.insert(y);
    }

    let prev_is_day = prev_str.is_some_and(is_calendar_day)
        && !prev_prev_str.is_some_and(|p| p.chars().any(is_currency_symbol));
    let next_is_day =
        next_str.is_some_and(is_calendar_day) && !next_next_str.is_some_and(is_duration_unit);

    if adj_year || spaced_apos_year.is_some() || prev_is_day || next_is_day {
        Some(if tok == "may" { 5 } else { 3 })
    } else {
        None
    }
}

#[derive(Debug)]
struct ItemConflictSignature {
    terms: HashSet<String>,
    nums: HashSet<String>,
    num_displays: HashMap<String, String>,
    periods: PeriodQualifiers,
    units: HashSet<UnitClass>,
    words: HashSet<String>,
}

/// Deterministically flags pairs of packed evidence items that share >= 2 domain terms (or >= 1
/// unambiguous term in [`SINGLE_TERM_CONFLICT_KPIS`] with compatible units and no opposing
/// qualifiers) across compatible period qualifiers while reporting disjoint numeric values.
///
/// # Panics
/// Never.
fn detect_numeric_conflicts(items: &[EvidenceItem]) -> Vec<EvidenceConflict> {
    let mut conflicts = Vec::new();
    let signatures: Vec<ItemConflictSignature> = items
        .iter()
        .map(|it| {
            let (nums, num_displays) = extract_numeric_signature(&it.text);
            ItemConflictSignature {
                terms: extract_domain_terms(&it.text),
                nums,
                num_displays,
                periods: extract_period_qualifiers(&it.text),
                units: extract_unit_classes(&it.text),
                words: extract_alpha_words(&it.text),
            }
        })
        .collect();

    for i in 0..items.len() {
        let sig_i = &signatures[i];
        if sig_i.nums.is_empty() || sig_i.terms.is_empty() {
            continue;
        }
        for j in (i + 1)..items.len() {
            let sig_j = &signatures[j];
            if sig_j.nums.is_empty() || sig_j.terms.is_empty() {
                continue;
            }
            // Distinct time periods or versions (e.g. Q1 vs Q2, Q1 vs May, v1 vs v2) are not conflicts.
            if sig_i.periods.are_periods_distinct(&sig_j.periods) {
                continue;
            }
            let mut shared: Vec<String> = sig_i.terms.intersection(&sig_j.terms).cloned().collect();
            if shared.len() < 2 {
                let single_kpi = shared
                    .first()
                    .filter(|t| SINGLE_TERM_CONFLICT_KPIS.contains(&t.as_str()));
                let Some(kpi) = single_kpi else {
                    continue;
                };
                if (!sig_i.units.is_empty()
                    && !sig_j.units.is_empty()
                    && sig_i.units.is_disjoint(&sig_j.units))
                    || has_opposing_single_kpi_qualifiers(kpi, &sig_i.words, &sig_j.words)
                {
                    continue;
                }
            }
            // Flag when the two items carry different numeric sets (neither is a subset of the other).
            if sig_i.nums != sig_j.nums
                && !sig_i.nums.is_subset(&sig_j.nums)
                && !sig_j.nums.is_subset(&sig_i.nums)
            {
                shared.sort();
                let mut left_displays: Vec<&str> = sig_i
                    .nums
                    .iter()
                    .map(|k| sig_i.num_displays.get(k).map_or(k.as_str(), String::as_str))
                    .collect();
                let mut right_displays: Vec<&str> = sig_j
                    .nums
                    .iter()
                    .map(|k| sig_j.num_displays.get(k).map_or(k.as_str(), String::as_str))
                    .collect();
                left_displays.sort_unstable();
                right_displays.sort_unstable();
                conflicts.push(EvidenceConflict {
                    left_id: items[i].id.clone(),
                    right_id: items[j].id.clone(),
                    shared_terms: shared.clone(),
                    reason: format!(
                        "Conflicting numeric values on [{}]: {} reports [{}] vs {} reports [{}]",
                        shared.join(", "),
                        items[i].id,
                        left_displays.join(", "),
                        items[j].id,
                        right_displays.join(", "),
                    ),
                });
            }
        }
    }

    conflicts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_facts(facts: &[&str]) -> PackedEvidence {
        let mut bundle = EvidenceBundle::new();
        for (idx, fact) in facts.iter().enumerate() {
            let offset = u16::try_from(idx).map_or(0.0, f32::from);
            let score = 0.95 - (offset * 0.01);
            assert!(bundle.push_fact(fact, Provenance::UserVerbatim, score));
        }
        bundle.pack(&PromptBudget::default())
    }

    #[test]
    fn test_kpi_conflict_q3_arr_single_term() {
        let packed = pack_facts(&["Q3 2026 ARR was $4.2M", "Q3 2026 ARR was $4.8M"]);
        assert_eq!(packed.conflicts.len(), 1);
        assert_eq!(packed.conflicts[0].shared_terms, vec!["arr".to_string()]);
    }

    #[test]
    fn test_kpi_conflict_fy26_matches_2026() {
        let packed = pack_facts(&["FY26 ARR was $4.2M", "2026 ARR was $4.8M"]);
        assert_eq!(packed.conflicts.len(), 1);
        assert_eq!(packed.conflicts[0].shared_terms, vec!["arr".to_string()]);
    }

    #[test]
    fn test_same_value_different_year_format_no_conflict() {
        let packed = pack_facts(&["FY26 ARR was $4.2M", "2026 ARR was $4.2M"]);
        assert!(
            packed.conflicts.is_empty(),
            "Same ARR across FY26 and 2026 must not conflict: {:?}",
            packed.conflicts
        );
    }

    #[test]
    fn test_kpi_conflict_q3_mrr_single_term() {
        let packed = pack_facts(&["Q3 MRR was $120K", "Q3 MRR was $145K"]);
        assert_eq!(packed.conflicts.len(), 1);
        assert_eq!(packed.conflicts[0].shared_terms, vec!["mrr".to_string()]);
    }

    #[test]
    fn test_kpi_conflict_burn_rate() {
        let packed = pack_facts(&["Burn rate is $200K", "Burn rate is $250K"]);
        assert_eq!(packed.conflicts.len(), 1);
        assert_eq!(
            packed.conflicts[0].shared_terms,
            vec!["burn".to_string(), "rate".to_string()]
        );
    }

    #[test]
    fn test_kpi_conflict_cac_single_term() {
        let packed = pack_facts(&["CAC is $1,200", "CAC is $1,800"]);
        assert_eq!(packed.conflicts.len(), 1);
        assert_eq!(packed.conflicts[0].shared_terms, vec!["cac".to_string()]);
    }

    #[test]
    fn test_period_distinct_months_no_conflict() {
        let packed = pack_facts(&["Jan 2026 MRR was $80K", "Feb 2026 MRR was $95K"]);
        assert!(
            packed.conflicts.is_empty(),
            "Distinct months must not conflict: {:?}",
            packed.conflicts
        );
    }

    #[test]
    fn test_period_distinct_quarters_same_year_no_conflict() {
        let packed = pack_facts(&["Q1 2026 ARR was $1.1M", "Q2 2026 ARR was $1.5M"]);
        assert!(
            packed.conflicts.is_empty(),
            "Distinct quarters in same year must not conflict: {:?}",
            packed.conflicts
        );
    }

    #[test]
    fn test_period_distinct_half_years_same_year_no_conflict() {
        let packed = pack_facts(&["H1 2026 revenue was $2M", "H2 2026 revenue was $3M"]);
        assert!(
            packed.conflicts.is_empty(),
            "Distinct half-years in same year must not conflict: {:?}",
            packed.conflicts
        );
    }

    #[test]
    fn test_period_distinct_versions_no_conflict() {
        let packed = pack_facts(&[
            "Valuation cap in v1 was $10M",
            "Valuation cap in v2 was $12M",
        ]);
        assert!(
            packed.conflicts.is_empty(),
            "Distinct versions must not conflict: {:?}",
            packed.conflicts
        );
    }

    #[test]
    fn test_ambiguous_modal_may_does_not_suppress_conflict() {
        let packed = pack_facts(&["ARR may reach $4.2M", "ARR was $4.8M"]);
        assert_eq!(
            packed.conflicts.len(),
            1,
            "Modal verb 'may' must not be parsed as May: {:?}",
            packed.conflicts
        );
        assert_eq!(packed.conflicts[0].shared_terms, vec!["arr".to_string()]);
    }

    #[test]
    fn test_non_kpi_single_generic_word_no_conflict() {
        let packed = pack_facts(&["Company budget was $10K", "Company headcount was 12"]);
        assert!(
            packed.conflicts.is_empty(),
            "Single generic shared word must not trigger conflict: {:?}",
            packed.conflicts
        );
    }

    #[test]
    fn test_xml_escaped_apostrophe_no_phantom_x27() {
        let packed = pack_facts(&["Company's ARR was $4.2M", "ARR was $4.2M in 2026"]);
        assert!(
            packed.conflicts.is_empty(),
            "XML-escaped apostrophe must not leak x27: {:?}",
            packed.conflicts
        );
    }

    #[test]
    fn test_apostrophe_months_and_possessive_years() {
        let jan_feb = pack_facts(&["Jan'26 MRR was $80K", "Feb'26 MRR was $95K"]);
        assert!(
            jan_feb.conflicts.is_empty(),
            "Jan'26 vs Feb'26 must not conflict: {:?}",
            jan_feb.conflicts
        );

        let poss_years = pack_facts(&["2025's ARR was $4.2M", "2026's ARR was $4.8M"]);
        assert!(
            poss_years.conflicts.is_empty(),
            "2025's vs 2026's must not conflict: {:?}",
            poss_years.conflicts
        );
    }

    #[test]
    fn test_fiscal_year_range_overlaps_ending_year() {
        let packed = pack_facts(&[
            "FY2025-26 revenue was ₹10 crore",
            "FY26 revenue was ₹25 crore",
        ]);
        assert_eq!(
            packed.conflicts.len(),
            1,
            "FY2025-26 overlaps FY26 and must flag conflict: {:?}",
            packed.conflicts
        );
    }

    #[test]
    fn test_compound_fy_quarters_distinct() {
        let fy_q = pack_facts(&["FY26Q1 ARR was $1.1M", "FY26Q2 ARR was $1.5M"]);
        assert!(
            fy_q.conflicts.is_empty(),
            "FY26Q1 vs FY26Q2 must not conflict: {:?}",
            fy_q.conflicts
        );

        let q_fy = pack_facts(&["Q1FY26 ARR was $1.1M", "Q2FY26 ARR was $1.5M"]);
        assert!(
            q_fy.conflicts.is_empty(),
            "Q1FY26 vs Q2FY26 must not conflict: {:?}",
            q_fy.conflicts
        );
    }

    #[test]
    fn test_table_rows_and_underscore_period_delimiters() {
        let mut bundle = EvidenceBundle::new();
        assert!(bundle.push_table_row(
            "metrics",
            &["period", "arr"],
            &["Q1", "$1.1M"],
            Provenance::UserVerbatim,
            0.95,
        ));
        assert!(bundle.push_table_row(
            "metrics",
            &["period", "arr"],
            &["Q2", "$1.5M"],
            Provenance::UserVerbatim,
            0.94,
        ));
        let table_packed = bundle.pack(&PromptBudget::default());
        assert!(
            table_packed.conflicts.is_empty(),
            "Table rows for Q1 vs Q2 must not conflict: {:?}",
            table_packed.conflicts
        );

        let underscore = pack_facts(&["q1_2026 ARR was $1.1M", "q2_2026 ARR was $1.5M"]);
        assert!(
            underscore.conflicts.is_empty(),
            "q1_2026 vs q2_2026 must not conflict: {:?}",
            underscore.conflicts
        );
    }

    #[test]
    fn test_single_term_kpi_disambiguation() {
        let margin_basis = pack_facts(&["Gross margin was 72%", "Operating margin was 18%"]);
        assert!(
            margin_basis.conflicts.is_empty(),
            "Gross vs Operating margin must not conflict: {:?}",
            margin_basis.conflicts
        );

        let segment_arr = pack_facts(&["Enterprise ARR was $4.2M", "SMB ARR was $1.1M"]);
        assert!(
            segment_arr.conflicts.is_empty(),
            "Enterprise vs SMB ARR must not conflict: {:?}",
            segment_arr.conflicts
        );

        let cac_payback = pack_facts(&["CAC payback is 14 months", "CAC is $1,200"]);
        assert!(
            cac_payback.conflicts.is_empty(),
            "CAC payback duration vs CAC dollars must not conflict: {:?}",
            cac_payback.conflicts
        );

        let ltv_cac_ratio = pack_facts(&["LTV/CAC is 4.2x", "CAC is $1,200"]);
        assert!(
            ltv_cac_ratio.conflicts.is_empty(),
            "LTV/CAC ratio vs CAC dollars must not conflict: {:?}",
            ltv_cac_ratio.conflicts
        );

        let non_financial_margin = pack_facts(&["Page margin is 1 inch", "Error margin is 2%"]);
        assert!(
            non_financial_margin.conflicts.is_empty(),
            "Page margin vs Error margin must not conflict: {:?}",
            non_financial_margin.conflicts
        );
    }

    #[test]
    fn test_iso_dates_and_bare_four_digit_quantities() {
        let iso = pack_facts(&["2026-03-15 ARR was $4.2M", "2026-04-15 ARR was $4.8M"]);
        assert!(
            iso.conflicts.is_empty(),
            "Distinct ISO dates must not conflict: {:?}",
            iso.conflicts
        );

        let bare_cac = pack_facts(&["CAC is 1950 USD", "CAC is 2050 USD"]);
        assert_eq!(
            bare_cac.conflicts.len(),
            1,
            "1950 USD vs 2050 USD must flag conflict: {:?}",
            bare_cac.conflicts
        );
    }

    #[test]
    fn test_cross_granularity_periods_and_version_normalization() {
        let q1_vs_may = pack_facts(&["Q1 2026 MRR was $100K", "May 2026 MRR was $150K"]);
        assert!(
            q1_vs_may.conflicts.is_empty(),
            "Q1 2026 vs May 2026 must not conflict: {:?}",
            q1_vs_may.conflicts
        );

        let q1_vs_h2 = pack_facts(&["Q1 2026 revenue was $1M", "H2 2026 revenue was $3M"]);
        assert!(
            q1_vs_h2.conflicts.is_empty(),
            "Q1 2026 vs H2 2026 must not conflict: {:?}",
            q1_vs_h2.conflicts
        );

        let ver_norm = pack_facts(&[
            "Valuation cap in v1 was $10M",
            "Valuation cap in v1.0 was $12M",
        ]);
        assert_eq!(
            ver_norm.conflicts.len(),
            1,
            "v1 and v1.0 normalize to same version and must conflict: {:?}",
            ver_norm.conflicts
        );
    }

    #[test]
    fn test_mar_day_duration_guards_and_curly_apostrophe() {
        let mar_apr_days = pack_facts(&["Mar 15 ARR was $1M", "Apr 15 ARR was $2M"]);
        assert!(
            mar_apr_days.conflicts.is_empty(),
            "Mar 15 vs Apr 15 must not conflict: {:?}",
            mar_apr_days.conflicts
        );

        let modal_duration_months = extract_period_qualifiers("ARR may 18 months reach $5M");
        assert!(
            modal_duration_months.months.is_empty(),
            "Duration '18 months' must not trigger May: {modal_duration_months:?}"
        );

        let modal_duration_days = extract_period_qualifiers("may 30 days");
        assert!(
            modal_duration_days.months.is_empty(),
            "Duration '30 days' must not trigger May: {modal_duration_days:?}"
        );

        let curly = pack_facts(&["Q1\u{2019}26 ARR was $1.1M", "Q2\u{2019}26 ARR was $1.5M"]);
        assert!(
            curly.conflicts.is_empty(),
            "Curly apostrophe Q1\u{2019}26 vs Q2\u{2019}26 must not conflict: {:?}",
            curly.conflicts
        );
    }

    #[test]
    fn test_period_qualifiers_parsing_variants() {
        let q1 = extract_period_qualifiers("Q1&#x27;26 ARR");
        assert!(q1.quarters.contains(&1));
        assert!(q1.years.contains(&2026));

        let q2 = extract_period_qualifiers("2026Q2 ARR");
        assert!(q2.quarters.contains(&2));
        assert!(q2.years.contains(&2026));
        assert!(q1.are_periods_distinct(&q2));

        let fy99 = extract_period_qualifiers("FY99 revenue");
        assert!(fy99.years.contains(&1999));

        let march_abbr_with_year = extract_period_qualifiers("Mar 2026 ARR");
        assert!(march_abbr_with_year.months.contains(&3));
        assert!(march_abbr_with_year.years.contains(&2026));

        let may_with_year = extract_period_qualifiers("May 2026 ARR");
        assert!(may_with_year.months.contains(&5));
        assert!(may_with_year.years.contains(&2026));

        let march_day = extract_period_qualifiers("March 15 revenue");
        assert!(march_day.months.contains(&3));

        let mar_verb = extract_period_qualifiers("This may mar results");
        assert!(mar_verb.months.is_empty());

        let v10 = extract_period_qualifiers("Deck v10");
        assert!(v10.versions.contains("v10"));
    }

    #[test]
    fn test_hyphenated_numeric_range_conflict() {
        let packed = pack_facts(&["Runway is 12-18 months", "Runway is 14-20 months"]);
        assert_eq!(
            packed.conflicts.len(),
            1,
            "Hyphenated numeric ranges must not be dropped as dates: {:?}",
            packed.conflicts
        );
        assert_eq!(
            packed.conflicts[0].shared_terms,
            vec!["months".to_string(), "runway".to_string()]
        );
    }

    #[test]
    fn test_deterministic_derivative_modifier_tuple_match() {
        let packed = pack_facts(&[
            "CAC ratio and payback is 14 months",
            "CAC ratio and payback is 18 months",
        ]);
        assert_eq!(
            packed.conflicts.len(),
            1,
            "Matching derivative modifier tuples must deterministically flag conflict: {:?}",
            packed.conflicts
        );
    }

    #[test]
    fn test_slash_fiscal_range_same_value_no_conflict() {
        let packed = pack_facts(&["FY25/26 ARR was ₹10 crore", "FY26 ARR was ₹10 crore"]);
        assert!(
            packed.conflicts.is_empty(),
            "FY25/26 must not leak trailing '26' into numeric tokens: {:?}",
            packed.conflicts
        );
    }

    #[test]
    fn test_cross_scale_usd_equivalence_and_conflict() {
        let equivalent = pack_facts(&[
            "Q3 2026 ARR was $2M",
            "Q3 2026 ARR was $2,000K",
            "Q3 2026 ARR was $2,000,000",
        ]);
        assert!(
            equivalent.conflicts.is_empty(),
            "$2M vs $2,000K vs $2,000,000 must be equivalent: {:?}",
            equivalent.conflicts
        );

        let mismatch = pack_facts(&["Q3 2026 ARR was $2M", "Q3 2026 ARR was $2,400K"]);
        assert_eq!(
            mismatch.conflicts.len(),
            1,
            "$2M vs $2,400K must flag conflict: {:?}",
            mismatch.conflicts
        );
        assert!(
            mismatch.conflicts[0].reason.contains("$2m"),
            "unexpected reason: {}",
            mismatch.conflicts[0].reason
        );
        assert!(
            mismatch.conflicts[0].reason.contains("$2400k"),
            "unexpected reason: {}",
            mismatch.conflicts[0].reason
        );
        assert_eq!(format_canonical_currency('$', 200_000_000), "$2M");
        assert_eq!(format_canonical_currency('$', 240_000_000), "$2.4M");
        assert_eq!(format_canonical_currency('$', 10_000_000), "$100K");
    }

    #[test]
    fn test_cross_scale_inr_crore_lakh_equivalence_and_conflict() {
        let equivalent = pack_facts(&[
            "FY26 revenue was ₹1 crore",
            "FY26 revenue was ₹100 lakh",
            "FY26 revenue was ₹10,000,000",
        ]);
        assert!(
            equivalent.conflicts.is_empty(),
            "₹1 crore vs ₹100 lakh vs ₹10,000,000 must be equivalent: {:?}",
            equivalent.conflicts
        );

        let mismatch = pack_facts(&["FY26 revenue was ₹10 crore", "FY26 revenue was ₹1200 lakh"]);
        assert_eq!(
            mismatch.conflicts.len(),
            1,
            "₹10 crore vs ₹1200 lakh must flag conflict: {:?}",
            mismatch.conflicts
        );
        assert!(
            mismatch.conflicts[0].reason.contains("₹10 crore"),
            "unexpected reason: {}",
            mismatch.conflicts[0].reason
        );
        assert!(
            mismatch.conflicts[0].reason.contains("₹1200 lakh"),
            "unexpected reason: {}",
            mismatch.conflicts[0].reason
        );
        assert_eq!(format_canonical_currency('₹', 1_000_000_000), "₹1 Cr");
        assert_eq!(format_canonical_currency('₹', 500_000_000), "₹50 L");
    }

    #[test]
    fn test_cross_scale_word_multiplier_and_currency_code_equivalence() {
        let word_scale = pack_facts(&["ARR was $2.0M", "ARR was $2 million"]);
        assert!(
            word_scale.conflicts.is_empty(),
            "$2.0M vs $2 million must be equivalent: {:?}",
            word_scale.conflicts
        );

        let code_equiv = pack_facts(&["ARR was USD 2M", "ARR was $2,000,000"]);
        assert!(
            code_equiv.conflicts.is_empty(),
            "USD 2M vs $2,000,000 must be equivalent: {:?}",
            code_equiv.conflicts
        );
    }

    #[test]
    fn test_cross_punctuation_and_leading_sign_and_bounds() {
        let period_letter = pack_facts(&[
            "Q3 ARR was $100. B had $200.",
            "Q3 ARR was $100. B had $300.",
        ]);
        assert_eq!(period_letter.conflicts.len(), 1);
        assert!(
            !period_letter.conflicts[0].reason.contains("100b"),
            "Must not attach 'B' across period: {:?}",
            period_letter.conflicts
        );

        let semicolon_letter = pack_facts(&[
            "Tranche A valuation: $50,000; B: $60,000",
            "Tranche A valuation: $50,000; B: $75,000",
        ]);
        assert_eq!(semicolon_letter.conflicts.len(), 1);
        assert!(
            !semicolon_letter.conflicts[0].reason.contains("50000b"),
            "Must not attach 'B' across semicolon: {:?}",
            semicolon_letter.conflicts
        );

        let cross_period_code = pack_facts(&[
            "Price was 100. USD was strong.",
            "Price was 100. USD was weak.",
        ]);
        assert!(
            cross_period_code.conflicts.is_empty(),
            "Must not attach 'USD' across period: {:?}",
            cross_period_code.conflicts
        );

        let neg_equiv = pack_facts(&[
            "Net income was -$2M",
            "Net income was -$2,000K",
            "Net income was -USD 2M",
        ]);
        assert!(
            neg_equiv.conflicts.is_empty(),
            "-$2M == -$2,000K == -USD 2M must not conflict: {:?}",
            neg_equiv.conflicts
        );

        assert_eq!(
            parse_normalized_currency('$', "0.5", Some("k")).map(|n| n.cents),
            Some(50_000)
        );
        assert_eq!(
            parse_normalized_currency('$', "0", None).map(|n| n.cents),
            Some(0)
        );
        assert!(parse_normalized_currency('$', "1e35", None).is_none());
        let max_fmt = format_canonical_currency('$', i128::MAX);
        assert!(max_fmt.starts_with('$') && max_fmt.ends_with('B'));
    }
}
