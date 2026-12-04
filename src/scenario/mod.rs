pub mod guards;
pub mod pipeline;
pub mod prompt_builder;
pub mod registry;
pub mod router;

pub use guards::{ScenarioEgressGuard, ScenarioNamespaceGuard};
pub use pipeline::{
    ScenarioGapCheck, ScenarioParser, ScenarioResponse, ScenarioToolExecutor, ScenarioToolRouter,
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
pub use router::{ScenarioAskInput, ScenarioDataSource, ScenarioModeRouter};
