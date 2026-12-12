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
