//! Prompt Input Ingestion, Trust Levels & XSS/SQLi Pre-Validation.
//!
//! // ARCH: ARCHITECTURE.md §3.2 & §6.6 — isolated ingestion & context-aware `RegexSet` pre-validation.

use anyhow::Result;
use chrono::{DateTime, Utc};
use regex::{Regex, RegexBuilder, RegexSet, RegexSetBuilder};
use std::sync::LazyLock;

/// Compiled case-insensitive XSS / `SQLi` token set for `HttpStructurer::pre_validate`.
///
/// // ARCH: ARCHITECTURE.md §3.2 & §6.6 — single-pass compiled `RegexSet` avoids repeated lowercase
/// // allocations while identifying tokens that require exploit/framing inspection.
static DANGEROUS_CONTENT_PATTERNS: LazyLock<Option<RegexSet>> = LazyLock::new(|| {
    RegexSetBuilder::new([
        r"<script",
        r"\bjavascript\s*:",
        r"\bon(?:error|load|click|mouseover|focus)\s*=",
        r"\bdrop\s+table\b",
        r"\bdelete\s+from\b",
        r"\binsert\s+into\b",
        r"\bunion\s+select\b",
        r"['\x22]\s*;\s*--",
        r"1\s*=\s*1",
        r"\bor\s+1\s*=\s*1\b",
    ])
    .case_insensitive(true)
    .build()
    .ok()
});

/// Hard XSS / `SQLi` exploit signatures that are always rejected regardless of developer framing.
///
/// // ARCH: ARCHITECTURE.md §3.2 & §6.6 — blocks concrete exploit payloads even when wrapped
/// // inside natural-language questions, backticks, or markdown fences.
static HARD_EXPLOIT_PATTERNS: LazyLock<Option<RegexSet>> = LazyLock::new(|| {
    RegexSetBuilder::new([
        // Active <script> execution payloads
        r"<script[^>]*>[^<]*(?:\b(?:eval|fetch|alert|confirm|prompt|atob)\s*\(|\b(?:document|window)\s*\.)",
        // External remote <script src="http://..." | "https://..." | "//..."> (rejected even in fences)
        r#"<script\b[^>]*\bsrc\s*=\s*["']?\s*(?:https?://|//)"#,
        // Inline JS event handlers with executable payload
        r#"\bon(?:error|load|click|mouseover|focus)\s*=\s*["']?[^"'\s>]*\("#,
        r#"\bon(?:error|load)\s*=\s*["']?(?:alert|confirm|prompt|eval|fetch|evil|javascript)"#,
        // Executable javascript: URIs
        r"\bjavascript\s*:\s*[a-zA-Z0-9_$.]+\s*(?:\(|=|\.)",
        // SQLi quote/semicolon/comment breakout
        r#"['"]\s*(?:or|and)\s+1\s*=\s*1"#,
        r"\bor\s+1\s*=\s*1\s*--",
        r"1\s*=\s*1--",
        r#"['"]\s*;\s*--"#,
        r#"['"]\s*union\s+select\b"#,
        r";\s*drop\s+table\b",
        r"\bunion\s+select\b[\s\S]*--",
        // Standalone exploit function calls
        r"\balert\s*\(",
        r"\bevil\s*\(",
    ])
    .case_insensitive(true)
    .build()
    .ok()
});

/// Matches `<script ... src=...>` tags for fenced-vs-unfenced inspection.
static SCRIPT_SRC_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| {
    RegexBuilder::new(r"<script\b[^>]*\bsrc\s*=")
        .case_insensitive(true)
        .build()
        .ok()
});

/// Matches external remote `<script src="http(s)://..." | "//...">` tags regardless of fencing.
static REMOTE_SCRIPT_SRC_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| {
    RegexBuilder::new(r#"<script\b[^>]*\bsrc\s*=\s*["']?\s*(?:https?://|//)"#)
        .case_insensitive(true)
        .build()
        .ok()
});

/// Matches suspicious script sources inside fenced code blocks (for example `malicious.js`).
static FENCED_SUSPICIOUS_SCRIPT_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| {
    RegexBuilder::new(r"(?:malicious|evil|javascript:|alert\s*\()")
        .case_insensitive(true)
        .build()
        .ok()
});

/// Whole-word/phrase technical and educational framing cues that permit benign SQL/HTML tokens
/// when no hard exploit or URL-encoded payload is present.
static DEV_FRAMING_PATTERNS: LazyLock<Option<RegexSet>> = LazyLock::new(|| {
    RegexSetBuilder::new([
        r"\bhow\s+do\s+i\b",
        r"\bhow\s+to\b",
        r"\bwhy\s+is\b",
        r"\bwhy\s+does\b",
        r"\bdebug\b",
        r"\bfix\b",
        r"\boptimize\b",
        r"\bexplain\b",
        r"\bsanitize\b",
        r"\bescape\b",
        r"\bprevent\b",
        r"\bmigration\b",
        r"\bdeadlock(?:ing|s)?\b",
        r"\bquer(?:y|ies)\b",
        r"\breact\b",
        r"\bpostgres(?:ql)?\b",
        r"\bsqlite\b",
        r"\bhomework\b",
        r"\bassignment\b",
        r"\bwrite\s+a\s+sql\b",
        r"\bcompare\b",
    ])
    .case_insensitive(true)
    .build()
    .ok()
});

/// Source channel from which a raw prompt entered the engine.
#[derive(Debug, Clone, PartialEq)]
pub enum PromptSource {
    Cli,
    Http {
        remote_addr: String,
        route: String,
    },
    File {
        path: String,
        line_number: usize,
    },
    Sdk {
        api_key_prefix: String,
        model: String,
    },
    WebSocket {
        session_id: String,
    },
    Queue {
        topic: String,
        message_id: String,
    },
    Internal {
        caller: String,
    },
    Unknown,
}

/// Trust level assigned to a prompt source channel.
#[derive(Debug, Clone, PartialEq, PartialOrd)]
pub enum TrustLevel {
    High,
    Medium,
    Low,
    Untrusted,
}

impl PromptSource {
    /// Returns the default `TrustLevel` for this prompt source.
    ///
    /// # Panics
    /// Never.
    pub fn trust_level(&self) -> TrustLevel {
        match self {
            PromptSource::Internal { .. } => TrustLevel::High,
            PromptSource::Sdk { .. } => TrustLevel::High,
            PromptSource::Http { .. } => TrustLevel::Medium,
            PromptSource::WebSocket { .. } => TrustLevel::Medium,
            PromptSource::Cli => TrustLevel::Low,
            PromptSource::File { .. } => TrustLevel::Low,
            PromptSource::Queue { .. } => TrustLevel::Untrusted,
            PromptSource::Unknown => TrustLevel::Untrusted,
        }
    }
}

/// Raw user input bundled with its source, trust level, and request metadata.
#[derive(Debug, Clone)]
pub struct RawInput {
    pub text: String,
    pub source: PromptSource,
    pub trust_level: TrustLevel,
    pub metadata: InputMetadata,
}

/// Request metadata attached to a `RawInput`.
#[derive(Debug, Clone)]
pub struct InputMetadata {
    pub request_id: String,
    pub received_at: DateTime<Utc>,
    pub language_hint: Option<String>,
    pub max_tokens_hint: Option<usize>,
}

impl InputMetadata {
    /// Creates a new `InputMetadata` with a fresh UUID and current UTC timestamp.
    ///
    /// # Panics
    /// Never.
    pub fn new() -> Self {
        Self {
            request_id: uuid::Uuid::new_v4().to_string(),
            received_at: Utc::now(),
            language_hint: None,
            max_tokens_hint: None,
        }
    }
}

impl Default for InputMetadata {
    fn default() -> Self {
        Self::new()
    }
}

/// Trait implemented by input collectors that validate and wrap raw user prompts.
pub trait Structurer: Send + Sync {
    /// Collects raw input from the underlying source.
    ///
    /// # Errors
    /// Returns `Err` if reading or initial bounds checking fails.
    fn collect(&self) -> Result<RawInput>;
    /// Returns the static identifier of the input source.
    fn source_name(&self) -> &'static str;
    /// Validates the collected `RawInput` for security or structural issues.
    ///
    /// # Errors
    /// Returns `Err` if dangerous patterns (e.g. XSS or SQLi) are detected.
    fn pre_validate(&self, _input: &RawInput) -> Result<()> {
        Ok(())
    }
}

/// CLI stdin input collector.
#[derive(Debug)]
pub struct CliStructurer {
    pub max_length: usize,
}

impl Structurer for CliStructurer {
    fn collect(&self) -> Result<RawInput> {
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;
        let text = line.trim().to_string();

        if text.is_empty() {
            return Err(anyhow::anyhow!("Empty prompt"));
        }
        if text.len() > self.max_length {
            return Err(anyhow::anyhow!(
                "Prompt too long: {} > {}",
                text.len(),
                self.max_length
            ));
        }

        Ok(RawInput {
            text,
            source: PromptSource::Cli,
            trust_level: TrustLevel::Low,
            metadata: InputMetadata::new(),
        })
    }

    fn source_name(&self) -> &'static str {
        "cli"
    }
}

/// HTTP request body input collector with XSS/SQLi pre-validation.
#[derive(Debug)]
pub struct HttpStructurer {
    pub route: String,
    pub remote_addr: String,
    pub body: String,
}

/// Decodes basic HTML character entities (`<`, `>`, `'`, `"`, `&` in named, decimal, and hex
/// forms, case-insensitively) so entity-encoded XSS/SQLi payloads cannot evade pre-validation.
///
/// // ARCH: ARCHITECTURE.md §3.2 & §6.6 — prevents `&#x3C;script&#x3E;` and `&lt;script&gt;` bypasses.
///
/// # Panics
/// Never.
fn decode_basic_html_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    while let Some(rel_amp) = input[cursor..].find('&') {
        let amp_idx = cursor + rel_amp;
        out.push_str(&input[cursor..amp_idx]);

        let rest = &input[amp_idx + 1..];
        let mut decoded_char: Option<char> = None;
        let mut entity_len = 0usize;

        if let Some(semi_rel) = rest.find(';') {
            if semi_rel > 0 && semi_rel <= 10 {
                let code = &rest[..semi_rel];
                if code.eq_ignore_ascii_case("lt") {
                    decoded_char = Some('<');
                } else if code.eq_ignore_ascii_case("gt") {
                    decoded_char = Some('>');
                } else if code.eq_ignore_ascii_case("quot") {
                    decoded_char = Some('"');
                } else if code.eq_ignore_ascii_case("apos") {
                    decoded_char = Some('\'');
                } else if code.eq_ignore_ascii_case("amp") {
                    decoded_char = Some('&');
                } else if let Some(hex) =
                    code.strip_prefix("#x").or_else(|| code.strip_prefix("#X"))
                {
                    if let Ok(val) = u32::from_str_radix(hex, 16) {
                        decoded_char = match val {
                            0x3C => Some('<'),
                            0x3E => Some('>'),
                            0x27 => Some('\''),
                            0x22 => Some('"'),
                            0x26 => Some('&'),
                            _ => None,
                        };
                    }
                } else if let Some(dec) = code.strip_prefix('#') {
                    if let Ok(val) = dec.parse::<u32>() {
                        decoded_char = match val {
                            60 => Some('<'),
                            62 => Some('>'),
                            39 => Some('\''),
                            34 => Some('"'),
                            38 => Some('&'),
                            _ => None,
                        };
                    }
                }
                if decoded_char.is_some() {
                    entity_len = semi_rel + 1;
                }
            }
        }

        if let Some(ch) = decoded_char {
            out.push(ch);
            cursor = amp_idx + 1 + entity_len;
        } else {
            out.push('&');
            cursor = amp_idx + 1;
        }
    }
    out.push_str(&input[cursor..]);
    out
}

/// Iteratively decodes URL encoding and basic HTML character entities (up to 3 passes until
/// output stabilizes) to expose double-encoded or mixed-encoded exploit payloads.
///
/// # Panics
/// Never.
fn decode_obfuscated_input(raw: &str) -> String {
    let mut current = raw.to_string();
    for _ in 0..3 {
        let after_url = match urlencoding::decode(&current) {
            Ok(decoded) => decoded.into_owned(),
            Err(_) => current.clone(),
        };
        let after_html = decode_basic_html_entities(&after_url);
        if after_html == current {
            break;
        }
        current = after_html;
    }
    current
}

/// Returns `true` when `text` matches any entry in [`DANGEROUS_CONTENT_PATTERNS`].
///
/// // ARCH: ARCHITECTURE.md §3.2 & §6.6 — single-pass compiled check with static literal fallback.
///
/// # Panics
/// Never.
fn matches_dangerous_tokens(text: &str) -> bool {
    if let Some(ref set) = *DANGEROUS_CONTENT_PATTERNS {
        return set.is_match(text);
    }
    let lower = text.to_lowercase();
    [
        "<script",
        "javascript:",
        "onerror=",
        "onload=",
        "onclick=",
        "onmouseover=",
        "onfocus=",
        "drop table",
        "delete from",
        "insert into",
        "union select",
        "'; --",
        "\"; --",
        "1=1",
        "or 1=1",
    ]
    .iter()
    .any(|p| lower.contains(p))
}

/// Returns `true` when `text` matches any hard `SQLi` or `XSS` exploit signature regardless of framing.
///
/// // ARCH: ARCHITECTURE.md §3.2 & §6.6 — blocks concrete exploit payloads even inside questions or code blocks.
///
/// # Panics
/// Never.
fn matches_hard_exploit(text: &str) -> bool {
    if let Some(ref set) = *HARD_EXPLOIT_PATTERNS {
        if set.is_match(text) {
            return true;
        }
    } else {
        let lower = text.to_lowercase();
        if [
            "'; --",
            "\"; --",
            "' or 1=1",
            "\" or 1=1",
            "1=1--",
            "or 1=1 --",
            "javascript:alert",
            "javascript:void",
            "onerror=",
            "onload=",
            "<script>alert",
            "alert(",
            "evil(",
        ]
        .iter()
        .any(|p| lower.contains(p))
        {
            return true;
        }
    }
    has_unblocked_script_src(text)
}

/// Returns `true` if an external remote `<script src="http(s)://..." | "//...">` appears anywhere,
/// if `<script ... src=...>` appears outside a paired markdown code fence, or inside a paired code
/// fence alongside suspicious payload markers (`malicious`, `evil`, `javascript:`, `alert(`).
///
/// // ARCH: ARCHITECTURE.md §3.2 & §6.6 — blocks remote & unframed `<script src=...>` injection while
/// // permitting benign local/relative developer HTML snippets (e.g. `src="app.js"`) inside paired
/// // ```` ``` ```` blocks.
///
/// # Panics
/// Never.
fn has_unblocked_script_src(text: &str) -> bool {
    if let Some(ref remote_re) = *REMOTE_SCRIPT_SRC_PATTERN {
        if remote_re.is_match(text) {
            return true;
        }
    }

    let script_matches = |segment: &str| -> bool {
        if let Some(ref re) = *SCRIPT_SRC_PATTERN {
            re.is_match(segment)
        } else {
            segment.to_lowercase().contains("<script src=")
        }
    };

    if !script_matches(text) {
        return false;
    }

    let parts: Vec<&str> = text.split("```").collect();
    let paired_blocks = parts.len().saturating_sub(1) / 2;

    for (idx, segment) in parts.iter().enumerate() {
        if !script_matches(segment) {
            continue;
        }
        let is_fenced = idx % 2 == 1 && idx < paired_blocks * 2;
        if !is_fenced {
            return true;
        }
        let suspicious_inside_fence = if let Some(ref re) = *FENCED_SUSPICIOUS_SCRIPT_PATTERN {
            re.is_match(segment)
        } else {
            let low = segment.to_lowercase();
            low.contains("malicious")
                || low.contains("evil")
                || low.contains("javascript:")
                || low.contains("alert(")
        };
        if suspicious_inside_fence {
            return true;
        }
    }
    false
}

/// Returns `true` when `text` contains developer or educational framing (paired markdown code fences,
/// paired inline backticks, or whole-word technical/study cues).
///
/// // ARCH: ARCHITECTURE.md §3.2 & §6.6 — distinguishes legitimate engineering/CS questions from bare
/// // SQL/XSS attack strings without permitting hard exploit signatures.
///
/// # Panics
/// Never.
fn has_technical_framing(text: &str) -> bool {
    if text.matches("```").count() >= 2 || text.matches('`').count() >= 2 {
        return true;
    }
    if let Some(ref set) = *DEV_FRAMING_PATTERNS {
        return set.is_match(text);
    }
    false
}

impl Structurer for HttpStructurer {
    fn collect(&self) -> Result<RawInput> {
        Ok(RawInput {
            text: self.body.clone(),
            source: PromptSource::Http {
                remote_addr: self.remote_addr.clone(),
                route: self.route.clone(),
            },
            trust_level: TrustLevel::Medium,
            metadata: InputMetadata::new(),
        })
    }

    fn source_name(&self) -> &'static str {
        "http"
    }

    /// Context-aware pre-validation for HTTP prompts.
    ///
    /// // ARCH: ARCHITECTURE.md §3.2 & §6.6 — rejects URL-encoded dangerous payloads, hard XSS/SQLi
    /// // exploit signatures regardless of framing, and bare unframed SQL/HTML commands, while allowing
    /// // benign SQL/HTML tokens framed inside developer code blocks or engineering/CS questions.
    ///
    /// # Errors
    /// Returns `Err` if encoded dangerous content, hard exploit signatures, or unframed dangerous
    /// commands are detected.
    ///
    /// # Panics
    /// Never.
    fn pre_validate(&self, input: &RawInput) -> Result<()> {
        // (a) Iteratively decode URL encoding & basic HTML character entities (up to 3 passes)
        // and reject immediately if obfuscated dangerous content or exploits emerge.
        let decoded = decode_obfuscated_input(&input.text);
        if decoded != input.text
            && (matches_dangerous_tokens(&decoded) || matches_hard_exploit(&decoded))
        {
            return Err(anyhow::anyhow!("Encoded dangerous content detected"));
        }

        // (b) Reject hard SQLi/XSS exploit signatures regardless of developer framing or backticks.
        if matches_hard_exploit(&input.text) {
            return Err(anyhow::anyhow!("Potentially dangerous content detected"));
        }

        if !matches_dangerous_tokens(&input.text) {
            return Ok(());
        }

        // (c) Allow benign SQL/HTML tokens only inside developer/educational framing; reject bare commands.
        if has_technical_framing(&input.text) {
            return Ok(());
        }

        Err(anyhow::anyhow!("Potentially dangerous content detected"))
    }
}

// ... Additional structurers (File, SDK, Queue) would be implemented similarly

// --- CRISP Prompt Renderer (v2 — token waste eliminated) ---

/// Splits a raw prompt into `(optional_context_block, optional_rag_block, clean_user_prompt)`.
///
/// # Panics
/// Never.
pub fn split_raw_input(raw: &str) -> (Option<String>, Option<String>, String) {
    let mut context = None;
    let mut rag = None;
    let mut user_prompt = raw.trim().to_string();

    if user_prompt.starts_with("Context: [") {
        if let Some(end_idx) = user_prompt.find("]\n\n") {
            context = Some(user_prompt[10..end_idx].to_string());
            user_prompt = user_prompt[end_idx + 3..].trim().to_string();
        }
    }

    if let Some(start_idx) = user_prompt.find("--- Retrieved Knowledge ---") {
        if let Some(end_idx) = user_prompt.find("--- End Retrieved Knowledge ---\n") {
            rag = Some(
                user_prompt[start_idx + "--- Retrieved Knowledge ---\n".len()..end_idx]
                    .trim()
                    .to_string(),
            );
            user_prompt = user_prompt[end_idx + "--- End Retrieved Knowledge ---\n".len()..]
                .trim()
                .to_string();
        }
    }

    (context, rag, user_prompt)
}
