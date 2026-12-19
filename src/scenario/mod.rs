//! Scenario & Regular Ask RAG pipeline, namespace isolation, and prompt composition.
//!
//! Implements `ARCHITECTURE.md` §1.4 (Scenario Classification & 3-Axis Intent Tensor) and §2.1
//! (Ask RAG Data Source Boundary: Cloud vs Own Data, XML-fenced evidence, and deterministic tools).

pub mod context_packer;
pub mod guards;
pub mod pipeline;
pub mod prompt_builder;
pub mod registry;
pub mod router;

pub use context_packer::ContextPacker;
pub use guards::{ScenarioEgressGuard, ScenarioNamespaceGuard};
pub use pipeline::{
    BlueprintPhaseItem, BlueprintSummary, DeepBlueprintMeta, NumericReconcilerTool,
    QueryDiagnostics, ScenarioEvidenceItem, ScenarioGapCheck, ScenarioParser,
    ScenarioPromptSections, ScenarioResponse, ScenarioToolExecutor, ScenarioToolRouter,
    TemporalTimelineTool,
};
pub use prompt_builder::{
    classify_query_complexity, BuiltScenarioPrompt, DetailLevelOverride, ExecutedToolResult,
    GapFinding, QueryComplexity, ScenarioContinuationContext, ScenarioPromptBuilder,
    ScenarioPromptInput,
};
pub use registry::{
    GapRuleApplicability, GapRuleSpec, GapSeverity, ScenarioDomainConfig, ScenarioDomainRegistry,
    ScenarioStyleRegistry,
};
pub use router::{ScenarioAskInput, ScenarioAskOptions, ScenarioDataSource, ScenarioModeRouter};

/// Canonical ASD-STE100 (Simplified Technical English) writing directive shared across Scenario
/// and Regular Ask My Doc prompt builders.
///
/// // ARCH: ARCHITECTURE.md v3.15.1 — Ask My Doc Prompt Refinement.
pub(crate) const ASD_STE100_DIRECTIVE: &str = "Write in ASD-STE100 (Simplified Technical English): use short, clear sentences, active voice, and plain unambiguous terms.";

/// Strips leading list bullet markers (`- `, `* `, `• `) and redundant `[CONSTRAINT LOCK]`
/// prefixes (case-insensitive, with or without a trailing `:`) from an extracted constraint line
/// before XML escaping.
///
/// # Panics
/// Never.
pub(crate) fn clean_constraint_lock(raw: &str) -> &str {
    const PREFIX: &str = "[constraint lock]";
    let mut s = raw.trim();
    loop {
        if let Some(rest) = s
            .strip_prefix("- ")
            .or_else(|| s.strip_prefix("* "))
            .or_else(|| s.strip_prefix("• "))
        {
            s = rest.trim_start();
            continue;
        }
        if s.len() >= PREFIX.len()
            && s.is_char_boundary(PREFIX.len())
            && s[..PREFIX.len()].eq_ignore_ascii_case(PREFIX)
        {
            let after = &s[PREFIX.len()..];
            if after.is_empty() || after.starts_with(':') || after.starts_with(char::is_whitespace)
            {
                let after_ws = after.trim_start();
                s = after_ws.strip_prefix(':').unwrap_or(after_ws).trim_start();
                continue;
            }
        }
        if matches!(s, "-" | "*" | "•") {
            return "";
        }
        break;
    }
    s
}
