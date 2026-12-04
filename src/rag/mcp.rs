//! Local-first MCP (Model Context Protocol) JSON-RPC 2.0 stdio server (`src/rag/mcp.rs`).
//!
//! Implements `ARCHITECTURE.md` §2.1 (Own Data local vault boundary), §1.2 (`PipelineOrchestrator`),
//! §6.6 (`EvidenceBundle` deterministic conflict detection), and §7.2 (`GAP-42` grounding
//! verification with tamper-evident SHA-256 audit certificates):
//! - Speaks strict newline-delimited JSON-RPC 2.0 over `stdin`/`stdout` (zero external MCP crates).
//! - Never writes logs or diagnostics to `stdout`; all operational output uses `tracing`/`stderr`.
//! - Exposes six deterministic local tools: `vault_search`, `detect_conflicts`,
//!   `compress_context`, `verify_answer`, `firewall_prepare`, and `firewall_verify_restore`.

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use std::sync::{Arc, RwLock};

use chrono::SecondsFormat;
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Mutex;

use crate::npae::aggressive::config::{ConfigHandle, ConfigLoader, UnifiedConfig};
use crate::npae::aggressive::structurer::{EvidenceBundle, PromptBudget, Provenance};
use crate::npae::grounding::verifier::{
    verify_grounding, GroundingReport, NumberedFact, VerifyGroundingRequest,
};
use crate::npae::ory::OryEngine;
use crate::npae::schema::types::{NpaeConfig, RenderStyle};
use crate::pipeline::orchestrator::PipelineOrchestrator;
use crate::session::SessionHistory;
use crate::types::OrchestratorResponse;
use crate::utils::hash::OryxHasher;
use crate::utils::sync::OryxSyncGuard;
use crate::utils::tokens::estimate_tokens;

use super::embeddings::EmbeddingEngine;
use super::firewall::{OryxContextFirewall, PiiRedactionMap};
use super::local::{
    LocalIndexStore, LocalRagError, LocalRetrieveRequest, DEFAULT_LOCAL_EXTENSIONS,
};
use super::types::{SourceReliability, VerificationStatus};

/// Embedded fallback copy of `config/unified.json` for non-repo CWD MCP launches.
const EMBEDDED_UNIFIED_CONFIG_JSON: &str = include_str!("../../config/unified.json");

/// Maximum accepted JSON-RPC 2.0 line size over stdio (1 MiB).
pub const MAX_MCP_LINE_BYTES: usize = 1024 * 1024;
/// Maximum accepted prompt size in bytes for `compress_context` (64 KiB).
const MAX_MCP_PROMPT_BYTES: usize = 64 * 1024;
/// Maximum accepted prompt length in whitespace-delimited words for `compress_context`.
const MAX_MCP_PROMPT_WORDS: usize = 8_000;
/// Maximum number of reversible PII vaults retained in-memory on [`OryxMcpServer`] (FIFO eviction).
const MAX_MCP_FIREWALL_VAULT_ENTRIES: usize = 256;

/// Supported MCP protocol revision announced in `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
/// Server identifier announced in `initialize`.
pub const MCP_SERVER_NAME: &str = "oryx-mcp";

const JSONRPC_PARSE_ERROR: i64 = -32700;
const JSONRPC_INVALID_REQUEST: i64 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
const JSONRPC_INVALID_PARAMS: i64 = -32602;
const JSONRPC_INTERNAL_ERROR: i64 = -32603;

/// Pure-Rust local-first MCP JSON-RPC 2.0 server backed by [`LocalIndexStore`] and
/// [`PipelineOrchestrator`].
///
/// // ARCH: ARCHITECTURE.md §2.1 — Keeps documents, embeddings, conflict checks, prompt
/// // compression, and grounding verification strictly local with zero cloud egress.
pub struct OryxMcpServer {
    store: Arc<RwLock<LocalIndexStore>>,
    embeddings: EmbeddingEngine,
    orchestrator: Arc<PipelineOrchestrator>,
    firewall: OryxContextFirewall,
    firewall_vault: std::sync::Mutex<VecDeque<(String, PiiRedactionMap)>>,
    runtime_handle: Option<tokio::runtime::Handle>,
}

impl fmt::Debug for OryxMcpServer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OryxMcpServer")
            .field("neural_embeddings", &self.embeddings.is_neural())
            .field("has_runtime_handle", &self.runtime_handle.is_some())
            .finish_non_exhaustive()
    }
}

/// Structured fact entry returned by `vault_search`.
#[derive(Debug, Clone, Serialize)]
struct McpVaultChunk {
    id: String,
    source_file: String,
    page_number: u32,
    section_title: Option<String>,
    score: f32,
    reliability: SourceReliability,
    verification_status: VerificationStatus,
    content: String,
}

/// Structured conflict entry returned by `detect_conflicts`.
#[derive(Debug, Clone, Serialize)]
struct McpConflictItem {
    left_id: String,
    right_id: String,
    shared_terms: Vec<String>,
    reason: String,
}

/// Packed `[F#]` fact item returned alongside conflicts by `detect_conflicts`.
#[derive(Debug, Clone, Serialize)]
struct McpConflictFact {
    id: String,
    text: String,
    source: String,
}

/// Tamper-evident EU AI Act Article 12 audit certificate emitted by `verify_answer`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerificationCertificate {
    /// Unique identifier for this verification event.
    pub certificate_id: String,
    /// RFC-3339 UTC timestamp when verification completed.
    pub timestamp_utc: String,
    /// Deterministic grounding pass/fail verdict.
    pub passed: bool,
    /// Overall faithfulness score in `[0.0, 1.0]`.
    pub grounding_score: f32,
    /// Fact identifiers referenced or supplied during verification.
    pub fact_ids: Vec<String>,
    /// Lowercase hex SHA-256 digest over the verified answer, facts, verdict, and timestamp.
    pub content_sha256: String,
    /// Count of unsupported claims flagged by [`verify_grounding`].
    pub unsupported_count: usize,
}

#[derive(Debug, Deserialize)]
struct VaultSearchArgs {
    query: String,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    file_extensions: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct DetectConflictsArgs {
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    facts: Option<Vec<String>>,
    #[serde(default)]
    top_k: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct CompressContextArgs {
    prompt: String,
    #[serde(default)]
    mode: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum FactArgInput {
    Numbered(NumberedFact),
    Plain(String),
}

#[derive(Debug, Deserialize)]
struct VerifyAnswerArgs {
    llm_answer: String,
    #[serde(default)]
    facts: Option<Vec<FactArgInput>>,
    #[serde(default)]
    harness_prompt: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FirewallPrepareArgs {
    prompt: String,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    conflict_count: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct FirewallVerifyRestoreArgs {
    llm_answer: String,
    #[serde(default)]
    facts: Option<Vec<FactArgInput>>,
    #[serde(default)]
    harness_prompt: Option<String>,
    #[serde(default)]
    vault_id: Option<String>,
    #[serde(default)]
    redaction_map: Option<PiiRedactionMap>,
    #[serde(default)]
    restore_secrets: Option<bool>,
}

/// Sanitized MCP response for `firewall_prepare` keeping raw PII/secrets strictly in the
/// server-local vault indexed by `vault_id`.
#[derive(Debug, Clone, Serialize)]
struct McpFirewallPrepareResponse {
    vault_id: String,
    sanitized_prompt: String,
    compressed_prompt: String,
    input_tokens: u32,
    output_tokens: u32,
    savings_pct: f64,
    pii_entities_masked: usize,
    placeholders: Vec<String>,
    recommended_model_tier: String,
}

/// Internal dispatch error separating JSON-RPC protocol errors (`-32602`) from
/// tool execution failures (`isError: true`).
enum ToolDispatchError {
    InvalidParams(String),
    Execution(String),
}

impl OryxMcpServer {
    /// Creates an [`OryxMcpServer`] wrapping an existing local index lock, embedding engine,
    /// and [`PipelineOrchestrator`].
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn new(
        store: Arc<RwLock<LocalIndexStore>>,
        embeddings: EmbeddingEngine,
        orchestrator: Arc<PipelineOrchestrator>,
    ) -> Self {
        let firewall = OryxContextFirewall::new(Arc::clone(&orchestrator));
        Self {
            store,
            embeddings,
            orchestrator,
            firewall,
            firewall_vault: std::sync::Mutex::new(VecDeque::with_capacity(
                MAX_MCP_FIREWALL_VAULT_ENTRIES,
            )),
            runtime_handle: tokio::runtime::Handle::try_current().ok(),
        }
    }

    /// Attaches an explicit Tokio runtime [`tokio::runtime::Handle`] so `compress_context`
    /// and `firewall_prepare` reuse the caller's runtime instead of spawning a new thread/runtime per call.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn with_runtime_handle(mut self, handle: tokio::runtime::Handle) -> Self {
        self.firewall = self.firewall.with_runtime_handle(handle.clone());
        self.runtime_handle = Some(handle);
        self
    }

    /// Creates an [`OryxMcpServer`] with an in-memory [`PipelineOrchestrator`] backed by
    /// `ORYX_CONFIG_PATH`, CWD/exe-relative `config/unified.json`, or the embedded fallback.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn with_in_memory_orchestrator(
        store: Arc<RwLock<LocalIndexStore>>,
        embeddings: EmbeddingEngine,
    ) -> Self {
        // ARCH: §1.4 & §2 — Pure in-memory orchestrator (SchemaRegistry::with_config, zero SQLite).
        let cfg = load_default_unified_config();
        let config_handle = Arc::new(ConfigHandle::new(cfg));
        let ory_engine = Arc::new(Mutex::new(OryEngine::new()));
        let schema_priors = Arc::new(DashMap::new());
        let orchestrator = Arc::new(PipelineOrchestrator::build(
            schema_priors,
            config_handle,
            ory_engine,
        ));
        Self::new(store, embeddings, orchestrator)
    }

    /// Runs the blocking newline-delimited JSON-RPC 2.0 loop over process `stdin`/`stdout`.
    ///
    /// All MCP responses are flushed line-by-line to `stdout`; logs never touch `stdout`.
    ///
    /// # Errors
    /// Returns an `anyhow::Error` if reading from `stdin` or writing/flushing `stdout` fails.
    ///
    /// # Panics
    /// Never.
    pub fn run_stdio_loop(&self) -> anyhow::Result<()> {
        let stdin = io::stdin();
        let stdout = io::stdout();
        self.run_stdio_with_io(stdin.lock(), stdout.lock())
    }

    /// Runs the JSON-RPC 2.0 line loop against arbitrary `BufRead` / `Write` streams.
    ///
    /// # Arguments
    /// * `reader` - Line-delimited JSON-RPC 2.0 input stream.
    /// * `writer` - Output stream receiving newline-delimited JSON-RPC 2.0 responses.
    ///
    /// # Errors
    /// Returns an `anyhow::Error` on I/O failures reading `reader` or writing/flushing `writer`.
    ///
    /// # Panics
    /// Never.
    pub fn run_stdio_with_io<R: BufRead, W: Write>(
        &self,
        mut reader: R,
        mut writer: W,
    ) -> anyhow::Result<()> {
        let mut buf: Vec<u8> = Vec::new();
        loop {
            buf.clear();
            let read_bytes = (&mut reader)
                .take((MAX_MCP_LINE_BYTES + 1) as u64)
                .read_until(b'\n', &mut buf)?;
            if read_bytes == 0 {
                break;
            }
            if buf.len() > MAX_MCP_LINE_BYTES {
                if !buf.ends_with(b"\n") {
                    drain_until_newline(&mut reader)?;
                }
                let err_frame = serialize_jsonrpc_error(
                    &Value::Null,
                    JSONRPC_INVALID_REQUEST,
                    "Invalid Request: line exceeds maximum allowed size of 1 MiB",
                );
                writeln!(writer, "{err_frame}")?;
                writer.flush()?;
                continue;
            }
            let Ok(line) = std::str::from_utf8(&buf) else {
                let err_frame = serialize_jsonrpc_error(
                    &Value::Null,
                    JSONRPC_PARSE_ERROR,
                    "Parse error: invalid UTF-8 sequence",
                );
                writeln!(writer, "{err_frame}")?;
                writer.flush()?;
                continue;
            };
            if line.trim().is_empty() {
                continue;
            }
            if let Some(response_line) = self.handle_jsonrpc_line(line) {
                writeln!(writer, "{response_line}")?;
                writer.flush()?;
            }
        }
        Ok(())
    }

    /// Processes a single JSON-RPC 2.0 request or notification line.
    ///
    /// Returns `None` for notifications (requests without `id`, such as
    /// `notifications/initialized`) or blank lines, and `Some(json_line)` for any
    /// response or JSON-RPC error frame.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn handle_jsonrpc_line(&self, line: &str) -> Option<String> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }

        let parsed: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                return Some(serialize_jsonrpc_error(
                    &Value::Null,
                    JSONRPC_PARSE_ERROR,
                    &format!("Parse error: {err}"),
                ));
            }
        };

        let Some(obj) = parsed.as_object() else {
            return Some(serialize_jsonrpc_error(
                &Value::Null,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: expected JSON object",
            ));
        };

        let id_opt = obj.get("id").cloned();
        let is_notification = id_opt.is_none();

        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            if is_notification {
                return None;
            }
            return Some(serialize_jsonrpc_error(
                &id_opt.unwrap_or(Value::Null),
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'jsonrpc' must be \"2.0\"",
            ));
        }

        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            if is_notification {
                return None;
            }
            return Some(serialize_jsonrpc_error(
                &id_opt.unwrap_or(Value::Null),
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: missing string 'method'",
            ));
        };

        // Notifications (no `id`) MUST NOT produce a response frame per JSON-RPC 2.0 / MCP.
        if method == "notifications/initialized" || is_notification {
            return None;
        }

        let id = id_opt.unwrap_or(Value::Null);
        let params = obj.get("params").cloned().unwrap_or(Value::Null);

        match method {
            "initialize" => Some(serialize_jsonrpc_result(&id, &build_initialize_result())),
            "ping" => Some(serialize_jsonrpc_result(&id, &json!({}))),
            "tools/list" => Some(serialize_jsonrpc_result(&id, &build_tools_list_result())),
            "tools/call" => Some(self.dispatch_tools_call(&id, &params)),
            other => Some(serialize_jsonrpc_error(
                &id,
                JSONRPC_METHOD_NOT_FOUND,
                &format!("Method not found: {other}"),
            )),
        }
    }

    fn dispatch_tools_call(&self, id: &Value, params: &Value) -> String {
        let Some(params_obj) = params.as_object() else {
            return serialize_jsonrpc_error(
                id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: 'params' must be an object",
            );
        };

        let Some(tool_name) = params_obj.get("name").and_then(Value::as_str) else {
            return serialize_jsonrpc_error(
                id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: missing required string 'name'",
            );
        };

        let args_val = match params_obj.get("arguments") {
            None | Some(Value::Null) => json!({}),
            Some(v) if v.is_object() => v.clone(),
            Some(_) => {
                return serialize_jsonrpc_error(
                    id,
                    JSONRPC_INVALID_PARAMS,
                    "Invalid params: 'arguments' must be an object",
                );
            }
        };

        let outcome = match tool_name {
            "vault_search" => self.exec_vault_search(args_val),
            "detect_conflicts" => self.exec_detect_conflicts(args_val),
            "compress_context" => self.exec_compress_context(args_val),
            "verify_answer" => Self::exec_verify_answer(args_val),
            "firewall_prepare" => self.exec_firewall_prepare(args_val),
            "firewall_verify_restore" => self.exec_firewall_verify_restore(args_val),
            unknown => Err(ToolDispatchError::InvalidParams(format!(
                "Invalid params: unknown tool '{unknown}'"
            ))),
        };

        match outcome {
            Ok(payload) => match serde_json::to_string_pretty(&payload) {
                Ok(pretty) => serialize_jsonrpc_result(
                    id,
                    &json!({
                        "content": [{ "type": "text", "text": pretty }],
                        "isError": false
                    }),
                ),
                Err(err) => serialize_jsonrpc_error(
                    id,
                    JSONRPC_INTERNAL_ERROR,
                    &format!("Internal serialization error: {err}"),
                ),
            },
            Err(ToolDispatchError::InvalidParams(msg)) => {
                serialize_jsonrpc_error(id, JSONRPC_INVALID_PARAMS, &msg)
            }
            Err(ToolDispatchError::Execution(msg)) => serialize_jsonrpc_result(
                id,
                &json!({
                    "content": [{ "type": "text", "text": msg }],
                    "isError": true
                }),
            ),
        }
    }

    fn exec_vault_search(&self, args_val: Value) -> Result<Value, ToolDispatchError> {
        let args: VaultSearchArgs = serde_json::from_value(args_val)
            .map_err(|e| ToolDispatchError::InvalidParams(format!("Invalid params: {e}")))?;

        let top_k = args.top_k.unwrap_or(5).clamp(1, 20);
        let file_extensions = args.file_extensions.unwrap_or_else(|| {
            DEFAULT_LOCAL_EXTENSIONS
                .iter()
                .map(|ext| (*ext).to_string())
                .collect()
        });

        let req = LocalRetrieveRequest {
            query: args.query,
            top_k,
            file_extensions,
        };

        let resp = {
            let guard = OryxSyncGuard::read_rwlock_recovering_poison(&self.store);
            guard
                .retrieve(&req, &self.embeddings)
                .map_err(|e| match e {
                    LocalRagError::Validation(msg) => {
                        ToolDispatchError::InvalidParams(format!("Invalid params: {msg}"))
                    }
                    other => ToolDispatchError::Execution(other.to_string()),
                })?
        };

        let chunks: Vec<McpVaultChunk> = resp
            .chunks
            .into_iter()
            .enumerate()
            .map(|(idx, c)| McpVaultChunk {
                id: format!("F{}", idx + 1),
                source_file: c.source_file,
                page_number: c.page_number,
                section_title: c.section_title,
                score: c.score,
                reliability: c
                    .source_reliability
                    .unwrap_or(SourceReliability::Unverified),
                verification_status: c
                    .verification_status
                    .unwrap_or(VerificationStatus::Unverified),
                content: c.content,
            })
            .collect();

        Ok(json!({
            "query": resp.query,
            "indexed_files": resp.indexed_files,
            "latency_ms": resp.latency_ms,
            "total_results": chunks.len(),
            "chunks": chunks
        }))
    }

    fn exec_detect_conflicts(&self, args_val: Value) -> Result<Value, ToolDispatchError> {
        let args: DetectConflictsArgs = serde_json::from_value(args_val)
            .map_err(|e| ToolDispatchError::InvalidParams(format!("Invalid params: {e}")))?;

        let provided_facts: Vec<String> = args
            .facts
            .unwrap_or_default()
            .into_iter()
            .map(|f| f.trim().to_string())
            .filter(|f| !f.is_empty())
            .collect();

        let query_opt = args
            .query
            .map(|q| q.trim().to_string())
            .filter(|q| !q.is_empty());

        if provided_facts.is_empty() && query_opt.is_none() {
            return Err(ToolDispatchError::InvalidParams(
                "Invalid params: either 'query' or non-empty 'facts' is required".to_string(),
            ));
        }

        let mut bundle = EvidenceBundle::new();

        if !provided_facts.is_empty() {
            for fact in &provided_facts {
                // Strip optional `[F#]` prefix if caller pasted pre-numbered facts.
                let stripped = strip_bracketed_fact_prefix(fact);
                bundle.push_fact(stripped, Provenance::UserVerbatim, 0.95);
            }
        } else if let Some(query) = query_opt {
            let top_k = args.top_k.unwrap_or(10).clamp(1, 20);
            let req = LocalRetrieveRequest {
                query,
                top_k,
                file_extensions: DEFAULT_LOCAL_EXTENSIONS
                    .iter()
                    .map(|ext| (*ext).to_string())
                    .collect(),
            };
            let resp = {
                let guard = OryxSyncGuard::read_rwlock_recovering_poison(&self.store);
                guard
                    .retrieve(&req, &self.embeddings)
                    .map_err(|e| match e {
                        LocalRagError::Validation(msg) => {
                            ToolDispatchError::InvalidParams(format!("Invalid params: {msg}"))
                        }
                        other => ToolDispatchError::Execution(other.to_string()),
                    })?
            };
            for chunk in resp.chunks {
                bundle.push_fact(
                    &chunk.content,
                    Provenance::RagDocument {
                        source_file: chunk.source_file,
                        page_number: Some(chunk.page_number),
                        score: chunk.score,
                    },
                    chunk.score.max(0.1),
                );
            }
        }

        let packed = bundle.pack(&PromptBudget {
            max_evidence_tokens: 4000,
            max_items: 50,
        });

        let conflicts: Vec<McpConflictItem> = packed
            .conflicts
            .iter()
            .map(|c| McpConflictItem {
                left_id: c.left_id.clone(),
                right_id: c.right_id.clone(),
                shared_terms: c.shared_terms.clone(),
                reason: c.reason.clone(),
            })
            .collect();

        let facts: Vec<McpConflictFact> = packed
            .items
            .iter()
            .map(|it| McpConflictFact {
                id: it.id.clone(),
                text: it.text.clone(),
                source: it.provenance.format_label(),
            })
            .collect();

        Ok(json!({
            "conflict_count": conflicts.len(),
            "conflicts": conflicts,
            "facts": facts
        }))
    }

    fn exec_compress_context(&self, args_val: Value) -> Result<Value, ToolDispatchError> {
        let args: CompressContextArgs = serde_json::from_value(args_val)
            .map_err(|e| ToolDispatchError::InvalidParams(format!("Invalid params: {e}")))?;

        let prompt_trimmed = args.prompt.trim();
        if prompt_trimmed.is_empty() {
            return Err(ToolDispatchError::InvalidParams(
                "Invalid params: 'prompt' must not be empty".to_string(),
            ));
        }
        if args.prompt.len() > MAX_MCP_PROMPT_BYTES
            || prompt_trimmed.split_whitespace().count() > MAX_MCP_PROMPT_WORDS
        {
            return Err(ToolDispatchError::InvalidParams(format!(
                "Invalid params: 'prompt' exceeds {MAX_MCP_PROMPT_BYTES} bytes or {MAX_MCP_PROMPT_WORDS} words"
            )));
        }
        let estimated_input_tokens = estimate_tokens(prompt_trimmed);

        let mode_norm = args
            .mode
            .as_deref()
            .unwrap_or("balanced")
            .trim()
            .to_ascii_lowercase();
        if !matches!(mode_norm.as_str(), "balanced" | "gentle" | "aggressive") {
            return Err(ToolDispatchError::InvalidParams(format!(
                "Invalid params: unsupported mode '{mode_norm}'; expected balanced, gentle, or aggressive"
            )));
        }

        let orchestrator = Arc::clone(&self.orchestrator);
        let prompt_owned = args.prompt;
        let mode_for_proc = mode_norm.clone();

        let resp = block_on_orchestrator(self.runtime_handle.as_ref(), async move {
            let mut session = SessionHistory::new(5);
            let npae_cfg = NpaeConfig {
                render_style: Some(RenderStyle::Crisp),
                ..Default::default()
            };
            orchestrator
                .process(
                    &prompt_owned,
                    &mut session,
                    None,
                    Some(&mode_for_proc),
                    Some(&npae_cfg),
                    None,
                )
                .await
                .map_err(|e| e.to_string())
        })
        .map_err(ToolDispatchError::Execution)?
        .map_err(ToolDispatchError::Execution)?;

        let (compressed_prompt, input_tokens, output_tokens) = match resp {
            OrchestratorResponse::Legacy(legacy) => {
                let out_tok = estimate_tokens(&legacy.response);
                (legacy.response, estimated_input_tokens, out_tok)
            }
            OrchestratorResponse::Aggressive(aggr) => {
                let in_tok = if aggr.token_original > 0 {
                    aggr.token_original
                } else {
                    estimated_input_tokens
                };
                let out_tok = if aggr.token_final > 0 {
                    aggr.token_final
                } else {
                    estimate_tokens(&aggr.optimized_prompt)
                };
                (aggr.optimized_prompt, in_tok, out_tok)
            }
        };

        let savings_pct = compute_savings_pct(input_tokens, output_tokens);

        Ok(json!({
            "compressed_prompt": compressed_prompt,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "savings_pct": savings_pct,
            "mode": mode_norm
        }))
    }

    fn exec_verify_answer(args_val: Value) -> Result<Value, ToolDispatchError> {
        let args: VerifyAnswerArgs = serde_json::from_value(args_val)
            .map_err(|e| ToolDispatchError::InvalidParams(format!("Invalid params: {e}")))?;

        let mut plain_facts = Vec::new();
        let mut numbered_facts = Vec::new();
        if let Some(raw_facts) = args.facts {
            for item in raw_facts {
                match item {
                    FactArgInput::Numbered(nf) => numbered_facts.push(nf),
                    FactArgInput::Plain(s) => plain_facts.push(s),
                }
            }
        }

        let req = VerifyGroundingRequest {
            facts: plain_facts.clone(),
            numbered_facts: numbered_facts.clone(),
            harness_prompt: args.harness_prompt.clone(),
            requested_items: Vec::new(),
            llm_answer: args.llm_answer.clone(),
        };

        let report =
            verify_grounding(&req).map_err(|e| ToolDispatchError::Execution(e.to_string()))?;

        let certificate = build_verification_certificate(
            &args.llm_answer,
            &plain_facts,
            &numbered_facts,
            args.harness_prompt.as_deref(),
            &report,
        )
        .map_err(ToolDispatchError::Execution)?;

        Ok(json!({
            "passed": report.passed,
            "contract_violated": report.contract_violated,
            "grounding_score": report.grounding_score,
            "grounded": report.grounded,
            "partial": report.partial,
            "not_found": report.not_found,
            "unsupported_claims": report.unsupported_claims,
            "missing_items": report.missing_items,
            "verification_certificate": certificate
        }))
    }

    fn exec_firewall_prepare(&self, args_val: Value) -> Result<Value, ToolDispatchError> {
        let args: FirewallPrepareArgs = serde_json::from_value(args_val)
            .map_err(|e| ToolDispatchError::InvalidParams(format!("Invalid params: {e}")))?;

        let result = self
            .firewall
            .prepare_request(
                &args.prompt,
                args.mode.as_deref(),
                args.conflict_count.unwrap_or(0),
            )
            .map_err(|err| {
                if err.starts_with("Invalid params:") {
                    ToolDispatchError::InvalidParams(err)
                } else {
                    ToolDispatchError::Execution(err)
                }
            })?;

        // ARCH: ARCHITECTURE.md §2.1 — Retain raw `redaction_map` strictly on-device inside the
        // bounded FIFO vault and return only an opaque `vault_id` over MCP `tools/call`.
        let vault_id = uuid::Uuid::new_v4().to_string();
        {
            let mut vault = OryxSyncGuard::lock_mutex_recovering_poison(&self.firewall_vault);
            while vault.len() >= MAX_MCP_FIREWALL_VAULT_ENTRIES {
                vault.pop_front();
            }
            vault.push_back((vault_id.clone(), result.redaction_map));
        }

        let response = McpFirewallPrepareResponse {
            vault_id,
            sanitized_prompt: result.sanitized_prompt,
            compressed_prompt: result.compressed_prompt,
            input_tokens: result.input_tokens,
            output_tokens: result.output_tokens,
            savings_pct: result.savings_pct,
            pii_entities_masked: result.pii_entities_masked,
            placeholders: result.placeholders,
            recommended_model_tier: result.recommended_model_tier,
        };

        serde_json::to_value(response)
            .map_err(|e| ToolDispatchError::Execution(format!("serialization error: {e}")))
    }

    fn exec_firewall_verify_restore(&self, args_val: Value) -> Result<Value, ToolDispatchError> {
        let args: FirewallVerifyRestoreArgs = serde_json::from_value(args_val)
            .map_err(|e| ToolDispatchError::InvalidParams(format!("Invalid params: {e}")))?;

        let mut numbered_facts = Vec::new();
        if let Some(raw_facts) = args.facts {
            for (idx, item) in raw_facts.into_iter().enumerate() {
                match item {
                    FactArgInput::Numbered(nf) => numbered_facts.push(nf),
                    FactArgInput::Plain(text) => numbered_facts.push(NumberedFact {
                        id: format!("F{}", idx + 1),
                        text,
                    }),
                }
            }
        }

        let redaction_map = if let Some(direct_map) = args.redaction_map {
            direct_map
        } else if let Some(ref vault_id) = args.vault_id {
            let trimmed_id = vault_id.trim();
            if trimmed_id.is_empty() {
                return Err(ToolDispatchError::InvalidParams(
                    "Invalid params: 'vault_id' must not be empty".to_string(),
                ));
            }
            let vault = OryxSyncGuard::lock_mutex_recovering_poison(&self.firewall_vault);
            vault
                .iter()
                .rev()
                .find(|(id, _)| id == trimmed_id)
                .map(|(_, map)| map.clone())
                .ok_or_else(|| {
                    ToolDispatchError::InvalidParams(format!(
                        "Invalid params: unknown or evicted vault_id '{trimmed_id}'"
                    ))
                })?
        } else {
            PiiRedactionMap::default()
        };
        let restore_secrets = args.restore_secrets.unwrap_or(false);

        let result = self
            .firewall
            .verify_and_restore(
                &args.llm_answer,
                &numbered_facts,
                args.harness_prompt.as_deref(),
                &redaction_map,
                restore_secrets,
            )
            .map_err(|err| {
                if err.starts_with("Invalid params:") {
                    ToolDispatchError::InvalidParams(err)
                } else {
                    ToolDispatchError::Execution(err)
                }
            })?;

        serde_json::to_value(result)
            .map_err(|e| ToolDispatchError::Execution(format!("serialization error: {e}")))
    }
}

/// Builds a tamper-evident EU AI Act Article 12 SHA-256 [`VerificationCertificate`] from a
/// deterministic [`GroundingReport`] and its canonical facts.
///
/// // ARCH: ARCHITECTURE.md §7.2 (`GAP-42`) — Single canonical certificate builder shared across
/// // `verify_answer` and [`OryxContextFirewall::verify_and_restore`].
///
/// # Errors
/// Returns `Err(String)` if canonical certificate payload serialization fails.
///
/// # Panics
/// Never.
pub fn build_verification_certificate(
    llm_answer: &str,
    plain_facts: &[String],
    numbered_facts: &[NumberedFact],
    harness_prompt: Option<&str>,
    report: &GroundingReport,
) -> Result<VerificationCertificate, String> {
    let harness_prompt_sha256 =
        harness_prompt.map(|h| OryxHasher::compute_sha256_hex_digest(h.as_bytes()));

    let mut fact_ids: Vec<String> = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();
    let mut canonical_facts: Vec<Value> = Vec::new();
    for nf in numbered_facts {
        let norm = nf
            .id
            .trim()
            .trim_matches(|c| c == '[' || c == ']')
            .to_string();
        if !norm.is_empty() && seen_ids.insert(norm.clone()) {
            fact_ids.push(norm.clone());
        }
        canonical_facts.push(json!({ "id": norm, "text": nf.text }));
    }
    for (idx, plain) in plain_facts.iter().enumerate() {
        let id = format!("F{}", idx + 1);
        if seen_ids.insert(id.clone()) {
            fact_ids.push(id.clone());
        }
        canonical_facts.push(json!({ "id": id, "text": plain }));
    }
    for cited in report
        .grounded
        .iter()
        .chain(report.partial.iter())
        .chain(report.not_found.iter())
        .flat_map(|item| item.cited_facts.iter())
        .chain(
            report
                .unsupported_claims
                .iter()
                .flat_map(|claim| claim.cited_facts.iter()),
        )
    {
        if !cited.is_empty() && seen_ids.insert(cited.clone()) {
            fact_ids.push(cited.clone());
        }
    }

    let certificate_id = format!("oryx-cert-{}", uuid::Uuid::new_v4());
    let timestamp_utc = chrono::Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
    let unsupported_count = report.unsupported_claims.len();
    let canonical = json!({
        "certificate_id": certificate_id,
        "llm_answer": llm_answer,
        "fact_ids": fact_ids,
        "facts": canonical_facts,
        "harness_prompt_sha256": harness_prompt_sha256,
        "passed": report.passed,
        "grounding_score": report.grounding_score,
        "unsupported_count": unsupported_count,
        "timestamp_utc": timestamp_utc,
    });
    let canonical_bytes = serde_json::to_vec(&canonical)
        .map_err(|e| format!("failed to serialize audit certificate: {e}"))?;
    let content_sha256 = OryxHasher::compute_sha256_hex_digest(&canonical_bytes);

    Ok(VerificationCertificate {
        certificate_id,
        timestamp_utc,
        passed: report.passed,
        grounding_score: report.grounding_score,
        fact_ids,
        content_sha256,
        unsupported_count,
    })
}

/// Resolves `UnifiedConfig` from `ORYX_CONFIG_PATH`, CWD/exe-relative `config/unified.json`,
/// or the compile-time embedded `config/unified.json` fallback so MCP launches from `/` or `$HOME`
/// retain full domain taxonomy coverage.
pub(crate) fn load_default_unified_config() -> UnifiedConfig {
    if let Ok(env_path) = std::env::var("ORYX_CONFIG_PATH") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            if let Ok(cfg) = ConfigLoader::load(trimmed) {
                return cfg;
            }
        }
    }

    if Path::new("config/unified.json").exists() {
        if let Ok(cfg) = ConfigLoader::load("config/unified.json") {
            return cfg;
        }
    }

    if let Ok(exe_path) = std::env::current_exe() {
        let mut curr_opt = exe_path.parent();
        while let Some(curr) = curr_opt {
            let candidate = curr.join("config").join("unified.json");
            if candidate.exists() {
                if let Ok(cfg) = ConfigLoader::load(candidate.to_string_lossy().as_ref()) {
                    return cfg;
                }
            }
            curr_opt = curr.parent();
        }
    }

    serde_json::from_str::<UnifiedConfig>(EMBEDDED_UNIFIED_CONFIG_JSON).unwrap_or_default()
}

/// Drains bytes up to and including the next `b'\n'` or EOF so framing recovers after an oversized line.
fn drain_until_newline<R: BufRead>(reader: &mut R) -> io::Result<()> {
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(());
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            reader.consume(pos + 1);
            return Ok(());
        }
        let len = available.len();
        reader.consume(len);
    }
}

/// Executes an async orchestrator future, reusing `runtime_handle` directly when off-runtime
/// (e.g. `spawn_blocking` stdio worker) or isolating via `std::thread::scope` if already inside
/// an active Tokio runtime (e.g. `#[tokio::test]`).
pub(crate) fn block_on_orchestrator<F, T>(
    runtime_handle: Option<&tokio::runtime::Handle>,
    fut: F,
) -> Result<T, String>
where
    F: std::future::Future<Output = T> + Send,
    T: Send,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|s| {
            let handle = s.spawn(move || {
                if let Some(rt_handle) = runtime_handle {
                    Ok::<T, String>(rt_handle.block_on(fut))
                } else {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|e| format!("failed to create tokio runtime: {e}"))?;
                    Ok::<T, String>(rt.block_on(fut))
                }
            });
            handle
                .join()
                .map_err(|_| "compress_context worker thread panicked".to_string())?
        })
    } else if let Some(rt_handle) = runtime_handle {
        Ok(rt_handle.block_on(fut))
    } else {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("failed to create tokio runtime: {e}"))?;
        Ok(rt.block_on(fut))
    }
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn compute_savings_pct(input_tokens: u32, output_tokens: u32) -> f64 {
    if input_tokens == 0 {
        return 0.0;
    }
    let raw =
        ((f64::from(input_tokens) - f64::from(output_tokens)) / f64::from(input_tokens)) * 100.0;
    (raw * 100.0).round() / 100.0
}

fn strip_bracketed_fact_prefix(fact: &str) -> &str {
    let trimmed = fact.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some(close_idx) = rest.find(']') {
            let tag = &rest[..close_idx];
            if (tag.starts_with('F') || tag.starts_with('f'))
                && tag.len() >= 2
                && tag[1..].chars().all(|c| c.is_ascii_digit())
            {
                return rest[close_idx + 1..].trim_start();
            }
        }
    }
    trimmed
}

fn build_initialize_result() -> Value {
    json!({
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "capabilities": {
            "tools": {}
        },
        "serverInfo": {
            "name": MCP_SERVER_NAME,
            "version": env!("CARGO_PKG_VERSION")
        }
    })
}

fn tool_entry(name: &str, description: &str, schema: &Value) -> Value {
    json!({
        "name": name,
        "description": description,
        "inputSchema": schema
    })
}

fn build_tools_list_result() -> Value {
    json!({
        "tools": [
            vault_search_tool_spec(),
            detect_conflicts_tool_spec(),
            compress_context_tool_spec(),
            verify_answer_tool_spec(),
            firewall_prepare_tool_spec(),
            firewall_verify_restore_tool_spec()
        ]
    })
}

fn vault_search_tool_spec() -> Value {
    tool_entry(
        "vault_search",
        "Search the local offline RAG document vault (.pdf, .docx, .txt, .md) using hybrid ONNX/hash dense + BM25 RRF retrieval and return [F#]-numbered grounded chunks.",
        &json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "description": "Natural-language search query over the local document vault." },
                "top_k": { "type": "integer", "minimum": 1, "maximum": 20, "default": 5, "description": "Maximum number of ranked chunks to return (1..=20)." },
                "file_extensions": { "type": "array", "items": { "type": "string" }, "description": "Optional extension filter (e.g. [\".pdf\", \".md\", \".txt\", \".docx\"])." }
            },
            "required": ["query"]
        }),
    )
}

fn detect_conflicts_tool_spec() -> Value {
    tool_entry(
        "detect_conflicts",
        "Run deterministic EvidenceBundle cross-document numeric and multi-currency contradiction detection over either provided facts or local vault chunks retrieved for a query.",
        &json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "description": "Search query used to gather vault chunks when explicit facts are not provided." },
                "facts": { "type": "array", "items": { "type": "string" }, "description": "Explicit fact strings to check for deterministic numeric/date contradictions." },
                "top_k": { "type": "integer", "minimum": 1, "maximum": 20, "default": 10, "description": "Maximum number of vault chunks to inspect when searching by query." }
            }
        }),
    )
}

fn compress_context_tool_spec() -> Value {
    tool_entry(
        "compress_context",
        "Compress and structure an LLM prompt in-memory using PipelineOrchestrator while preserving CONSTRAINT_LOCK tokens, negations, and numerical bounds.",
        &json!({
            "type": "object",
            "properties": {
                "prompt": { "type": "string", "description": "Raw prompt text to compress or structure." },
                "mode": { "type": "string", "enum": ["balanced", "gentle", "aggressive"], "default": "balanced", "description": "Compression mode: balanced (default), gentle, or aggressive." }
            },
            "required": ["prompt"]
        }),
    )
}

fn verify_answer_tool_spec() -> Value {
    tool_entry(
        "verify_answer",
        "Deterministically verify an LLM answer against cited [F#] facts via verify_grounding() and emit a tamper-evident SHA-256 verification_certificate for EU AI Act Article 12 auditability.",
        &json!({
            "type": "object",
            "properties": {
                "llm_answer": { "type": "string", "description": "Candidate LLM answer containing [F#] citations or an <output_contract> table." },
                "facts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": { "id": { "type": "string" }, "text": { "type": "string" } },
                        "required": ["id", "text"]
                    },
                    "description": "Optional list of {id, text} numbered facts to verify against."
                },
                "harness_prompt": { "type": "string", "description": "Optional rendered harness prompt containing <facts> or <context> XML tags." }
            },
            "required": ["llm_answer"]
        }),
    )
}

fn firewall_prepare_tool_spec() -> Value {
    tool_entry(
        "firewall_prepare",
        "Sanitize raw PII/secrets locally into deterministic placeholders ([EMAIL_#], [PHONE_#], [SSN_#], [SECRET_#]), compress via PipelineOrchestrator while preserving placeholders, and recommend a deterministic model tier.",
        &json!({
            "type": "object",
            "properties": {
                "prompt": { "type": "string", "description": "Raw prompt text to sanitize, compress, and route." },
                "mode": { "type": "string", "enum": ["balanced", "gentle", "aggressive"], "default": "balanced", "description": "Compression mode: balanced (default), gentle, or aggressive." },
                "conflict_count": { "type": "integer", "minimum": 0, "default": 0, "description": "Optional count of unresolved evidence conflicts used in deterministic tier routing." }
            },
            "required": ["prompt"]
        }),
    )
}

fn firewall_verify_restore_tool_spec() -> Value {
    tool_entry(
        "firewall_verify_restore",
        "Verify a downstream LLM answer against [F#] facts with a tamper-evident SHA-256 certificate and restore non-secret PII placeholders locally on-device.",
        &json!({
            "type": "object",
            "properties": {
                "llm_answer": { "type": "string", "description": "Candidate LLM answer containing [F#] citations and/or redaction placeholders." },
                "facts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": { "id": { "type": "string" }, "text": { "type": "string" } },
                        "required": ["id", "text"]
                    },
                    "description": "Optional list of {id, text} numbered facts to verify against."
                },
                "harness_prompt": { "type": "string", "description": "Optional rendered harness prompt containing <facts> or <context> XML tags." },
                "vault_id": { "type": "string", "description": "Opaque vault identifier returned by firewall_prepare for on-device PII restoration." },
                "redaction_map": {
                    "type": "object",
                    "description": "Optional explicit reversible PII redaction map for direct callers."
                },
                "restore_secrets": { "type": "boolean", "default": false, "description": "Whether to restore [SECRET_#] placeholders (defaults to false for defense-in-depth)." }
            },
            "required": ["llm_answer"]
        }),
    )
}

fn serialize_jsonrpc_result(id: &Value, result: &Value) -> String {
    serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    }))
    .unwrap_or_else(|e| {
        serialize_jsonrpc_error(
            &Value::Null,
            JSONRPC_INTERNAL_ERROR,
            &format!("Failed to encode JSON-RPC result: {e}"),
        )
    })
}

fn serialize_jsonrpc_error(id: &Value, code: i64, message: &str) -> String {
    let payload = json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    });
    serde_json::to_string(&payload).unwrap_or_else(|_| {
        r#"{"jsonrpc":"2.0","id":null,"error":{"code":-32603,"message":"Internal serialization failure"}}"#
            .to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Cursor;

    use crate::rag::local::DEFAULT_INDEX_FILENAME;

    fn make_test_server_with_vault(files: &[(&str, &str)]) -> (OryxMcpServer, std::path::PathBuf) {
        let temp_dir = std::env::temp_dir().join(format!("oryx_mcp_test_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&temp_dir).expect("create temp_dir");
        for (name, content) in files {
            let path = temp_dir.join(name);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("create parent");
            }
            fs::write(path, content).expect("write test doc");
        }
        let index_path = temp_dir.join(DEFAULT_INDEX_FILENAME);
        let embeddings = EmbeddingEngine::new();
        let mut store = LocalIndexStore::load_or_empty_for_engine(&index_path, &embeddings)
            .expect("load store");
        store
            .sync_folder(&temp_dir, &index_path, &embeddings)
            .expect("sync test vault");
        let server =
            OryxMcpServer::with_in_memory_orchestrator(Arc::new(RwLock::new(store)), embeddings);
        (server, temp_dir)
    }

    fn parse_tool_payload(resp_line: &str) -> (Value, bool) {
        let env: Value = serde_json::from_str(resp_line).expect("valid jsonrpc response");
        assert_eq!(env["jsonrpc"], "2.0");
        assert!(env.get("error").is_none(), "unexpected rpc error: {env}");
        let is_error = env["result"]["isError"].as_bool().expect("isError bool");
        let text = env["result"]["content"][0]["text"]
            .as_str()
            .expect("text content");
        let inner: Value = serde_json::from_str(text).expect("tool output json");
        (inner, is_error)
    }

    #[test]
    fn mcp_lifecycle_initialize_notification_ping_and_tools_list() {
        let (server, dir) = make_test_server_with_vault(&[]);

        // 1. initialize
        let init_resp = server
            .handle_jsonrpc_line(
                r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#,
            )
            .expect("initialize returns response");
        let init_json: Value = serde_json::from_str(&init_resp).expect("valid json");
        assert_eq!(init_json["id"], 1);
        assert_eq!(init_json["result"]["protocolVersion"], "2024-11-05");
        assert!(init_json["result"]["capabilities"]["tools"].is_object());
        assert_eq!(init_json["result"]["serverInfo"]["name"], "oryx-mcp");
        assert_eq!(
            init_json["result"]["serverInfo"]["version"],
            env!("CARGO_PKG_VERSION")
        );

        // 2. notifications/initialized -> None
        let notif_resp =
            server.handle_jsonrpc_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
        assert!(notif_resp.is_none(), "notification must return None");

        // 3. ping -> {}
        let ping_resp = server
            .handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":"p1","method":"ping"}"#)
            .expect("ping returns response");
        let ping_json: Value = serde_json::from_str(&ping_resp).expect("valid json");
        assert_eq!(ping_json["id"], "p1");
        assert_eq!(ping_json["result"], json!({}));

        // 4. tools/list -> 6 tools
        let list_resp = server
            .handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#)
            .expect("tools/list returns response");
        let list_json: Value = serde_json::from_str(&list_resp).expect("valid json");
        let tools = list_json["result"]["tools"]
            .as_array()
            .expect("tools array");
        assert_eq!(tools.len(), 6);
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        assert_eq!(
            names,
            vec![
                "vault_search",
                "detect_conflicts",
                "compress_context",
                "verify_answer",
                "firewall_prepare",
                "firewall_verify_restore"
            ]
        );
        for tool in tools {
            assert!(tool["description"].as_str().is_some_and(|d| !d.is_empty()));
            assert_eq!(tool["inputSchema"]["type"], "object");
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn mcp_error_codes_parse_unknown_method_and_invalid_params() {
        let (server, dir) = make_test_server_with_vault(&[]);

        // -32700 Parse error
        let parse_err = server
            .handle_jsonrpc_line("{not valid json")
            .expect("error response");
        let parse_json: Value = serde_json::from_str(&parse_err).expect("valid json");
        assert_eq!(parse_json["error"]["code"], -32700);

        // -32601 Method not found
        let method_err = server
            .handle_jsonrpc_line(r#"{"jsonrpc":"2.0","id":7,"method":"resources/unknown"}"#)
            .expect("error response");
        let method_json: Value = serde_json::from_str(&method_err).expect("valid json");
        assert_eq!(method_json["id"], 7);
        assert_eq!(method_json["error"]["code"], -32601);

        // -32602 Invalid params: missing required query in vault_search
        let params_err = server
            .handle_jsonrpc_line(
                r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"vault_search","arguments":{"top_k":3}}}"#,
            )
            .expect("error response");
        let params_json: Value = serde_json::from_str(&params_err).expect("valid json");
        assert_eq!(params_json["id"], 8);
        assert_eq!(params_json["error"]["code"], -32602);

        // -32602 Invalid params: detect_conflicts with neither query nor facts
        let conflict_err = server
            .handle_jsonrpc_line(
                r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"detect_conflicts","arguments":{}}}"#,
            )
            .expect("error response");
        let conflict_json: Value = serde_json::from_str(&conflict_err).expect("valid json");
        assert_eq!(conflict_json["error"]["code"], -32602);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn mcp_vault_search_over_md_and_txt_files() {
        let (server, dir) = make_test_server_with_vault(&[
            (
                "term_sheet.md",
                "# Liquidation Preference\nSeries A preferred shares carry a 1.5x non-participating liquidation preference.",
            ),
            (
                "escrow_notes.txt",
                "Indemnification escrow holdback is 12% of total consideration for 18 months.",
            ),
        ]);

        let req = json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "vault_search",
                "arguments": {
                    "query": "Series A liquidation preference",
                    "top_k": 5
                }
            }
        });
        let resp = server
            .handle_jsonrpc_line(&req.to_string())
            .expect("vault_search response");
        let (payload, is_error) = parse_tool_payload(&resp);
        assert!(!is_error);
        let chunks = payload["chunks"].as_array().expect("chunks array");
        assert!(!chunks.is_empty());
        assert_eq!(chunks[0]["id"], "F1");
        assert_eq!(chunks[0]["source_file"], "term_sheet.md");
        assert_eq!(chunks[0]["page_number"], 1);
        assert_eq!(chunks[0]["section_title"], "Liquidation Preference");
        assert!(chunks[0]["score"].as_f64().is_some());
        assert!(chunks[0]["reliability"].as_str().is_some());
        assert!(chunks[0]["verification_status"].as_str().is_some());
        assert!(chunks[0]["content"]
            .as_str()
            .is_some_and(|c| c.contains("1.5x non-participating")));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn mcp_detect_conflicts_catches_multi_currency_discrepancies() {
        let (server, dir) = make_test_server_with_vault(&[]);

        let req = json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "detect_conflicts",
                "arguments": {
                    "facts": [
                        "Target company revenue valuation is ₹10 crore per audited schedule.",
                        "Target company revenue valuation is ₹10,000 crore in investor deck."
                    ]
                }
            }
        });
        let resp = server
            .handle_jsonrpc_line(&req.to_string())
            .expect("detect_conflicts response");
        let (payload, is_error) = parse_tool_payload(&resp);
        assert!(!is_error);
        assert_eq!(payload["conflict_count"], 1);
        let conflicts = payload["conflicts"].as_array().expect("conflicts array");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0]["left_id"], "F1");
        assert_eq!(conflicts[0]["right_id"], "F2");
        let facts = payload["facts"].as_array().expect("facts array");
        assert_eq!(facts.len(), 2);
        assert_eq!(facts[0]["id"], "F1");
        assert_eq!(facts[1]["id"], "F2");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn mcp_compress_context_balanced_preserves_constraints() {
        let (server, dir) = make_test_server_with_vault(&[]);

        let req = json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "compress_context",
                "arguments": {
                    "prompt": "Hi there, could you please help me design a Rust microservice for payment settlements? It must never use eval() and latency must stay under 50 ms.",
                    "mode": "balanced"
                }
            }
        });
        let resp = server
            .handle_jsonrpc_line(&req.to_string())
            .expect("compress_context response");
        let (payload, is_error) = parse_tool_payload(&resp);
        assert!(!is_error);
        assert_eq!(payload["mode"], "balanced");
        let compressed = payload["compressed_prompt"]
            .as_str()
            .expect("compressed_prompt string");
        assert!(!compressed.is_empty());
        let lower = compressed.to_ascii_lowercase();
        assert!(
            lower.contains("never") && lower.contains("50"),
            "Constraint locks (never, 50) must be preserved in compressed_prompt: {compressed}"
        );
        assert!(payload["input_tokens"].as_u64().is_some_and(|t| t > 0));
        assert!(payload["output_tokens"].as_u64().is_some_and(|t| t > 0));
        assert!(payload["savings_pct"].as_f64().is_some());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn mcp_verify_answer_grounded_pass_certificate_and_fabricated_failure() {
        let (server, dir) = make_test_server_with_vault(&[]);

        // 1. Grounded [F1] answer passes and emits valid 64-char SHA-256 certificate
        let pass_req = json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "verify_answer",
                "arguments": {
                    "facts": [
                        { "id": "F1", "text": "Acme Corp Q3 enterprise revenue reached $4.2M across 120 accounts." }
                    ],
                    "llm_answer": "### Summary\n- Acme Corp Q3 enterprise revenue reached $4.2M across 120 accounts [F1]."
                }
            }
        });
        let pass_resp = server
            .handle_jsonrpc_line(&pass_req.to_string())
            .expect("verify_answer pass response");
        let (pass_payload, is_error) = parse_tool_payload(&pass_resp);
        assert!(!is_error);
        assert_eq!(pass_payload["passed"], true);
        let cert = &pass_payload["verification_certificate"];
        assert_eq!(cert["passed"], true);
        assert_eq!(cert["unsupported_count"], 0);
        assert_eq!(cert["fact_ids"], json!(["F1"]));
        assert!(cert["certificate_id"]
            .as_str()
            .is_some_and(|s| s.starts_with("oryx-cert-")));
        assert!(cert["timestamp_utc"]
            .as_str()
            .is_some_and(|s| s.ends_with('Z')));
        assert_eq!(
            cert["content_sha256"].as_str().map(str::len),
            Some(64),
            "SHA-256 hex digest must be 64 characters"
        );

        // 2. Fabricated number fails verification and populates unsupported_count > 0
        let fail_req = json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "verify_answer",
                "arguments": {
                    "facts": [
                        { "id": "F1", "text": "Acme Corp Q3 enterprise revenue reached $4.2M across 120 accounts." }
                    ],
                    "llm_answer": "### Summary\n- Acme Corp Q3 enterprise revenue reached $9.9M across 120 accounts [F1]."
                }
            }
        });
        let fail_resp = server
            .handle_jsonrpc_line(&fail_req.to_string())
            .expect("verify_answer fail response");
        let (fail_payload, fail_is_error) = parse_tool_payload(&fail_resp);
        assert!(!fail_is_error);
        assert_eq!(fail_payload["passed"], false);
        assert_eq!(fail_payload["verification_certificate"]["passed"], false);
        assert!(
            fail_payload["verification_certificate"]["unsupported_count"]
                .as_u64()
                .is_some_and(|n| n >= 1)
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn mcp_stdio_loop_handles_framed_stream_with_notifications() {
        let (server, dir) = make_test_server_with_vault(&[]);
        let input = concat!(
            "\n",
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n"
        );
        let mut out = Vec::new();
        server
            .run_stdio_with_io(Cursor::new(input.as_bytes()), &mut out)
            .expect("stdio loop succeeds");
        let out_str = String::from_utf8(out).expect("utf8 stdout");
        let lines: Vec<&str> = out_str.lines().collect();
        assert_eq!(lines.len(), 2, "notification and blank line emit no frames");
        let first: Value = serde_json::from_str(lines[0]).expect("line 0 json");
        let second: Value = serde_json::from_str(lines[1]).expect("line 1 json");
        assert_eq!(first["id"], 1);
        assert_eq!(second["id"], 2);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn mcp_hardening_oversized_line_embedded_config_invalid_params_and_not_found_cert() {
        let cfg = load_default_unified_config();
        assert!(
            !cfg.domain_taxonomy.is_empty(),
            "embedded unified.json fallback must populate domain_taxonomy"
        );

        let (server, dir) = make_test_server_with_vault(&[]);

        // 1. Oversized (> 1 MiB) JSON-RPC line emits error and framing recovers on next line
        let oversized = format!("{}\n", "a".repeat(MAX_MCP_LINE_BYTES + 32));
        let framed_input =
            format!("{oversized}{{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"ping\"}}\n");
        let mut out = Vec::new();
        server
            .run_stdio_with_io(Cursor::new(framed_input.as_bytes()), &mut out)
            .expect("oversized line handled gracefully");
        let out_str = String::from_utf8(out).expect("utf8");
        let lines: Vec<&str> = out_str.lines().collect();
        assert_eq!(lines.len(), 2);
        let err_frame: Value = serde_json::from_str(lines[0]).expect("err frame json");
        assert_eq!(err_frame["error"]["code"], JSONRPC_INVALID_REQUEST);
        let ok_frame: Value = serde_json::from_str(lines[1]).expect("ok frame json");
        assert_eq!(ok_frame["id"], 99);

        // 2. Empty vault_search query & empty/oversized compress_context prompt map to -32602
        for req in [
            json!({
                "jsonrpc": "2.0", "id": 100, "method": "tools/call",
                "params": { "name": "vault_search", "arguments": { "query": "   " } }
            }),
            json!({
                "jsonrpc": "2.0", "id": 101, "method": "tools/call",
                "params": { "name": "compress_context", "arguments": { "prompt": "   " } }
            }),
            json!({
                "jsonrpc": "2.0", "id": 102, "method": "tools/call",
                "params": { "name": "compress_context", "arguments": { "prompt": "x".repeat(MAX_MCP_PROMPT_BYTES + 1) } }
            }),
        ] {
            let resp = server
                .handle_jsonrpc_line(&req.to_string())
                .expect("invalid params response");
            let parsed: Value = serde_json::from_str(&resp).expect("valid json");
            assert_eq!(parsed["error"]["code"], JSONRPC_INVALID_PARAMS);
        }

        // 3. verify_answer captures cited facts across not_found/unsupported_claims and hashes harness_prompt
        let v_req = json!({
            "jsonrpc": "2.0",
            "id": 103,
            "method": "tools/call",
            "params": {
                "name": "verify_answer",
                "arguments": {
                    "facts": [
                        { "id": "F1", "text": "Revenue was $10M." }
                    ],
                    "harness_prompt": "<context><chunk id=\"F1\"><content>Revenue was $10M.</content></chunk></context>",
                    "llm_answer": "- Claim referencing missing fact [F99]."
                }
            }
        });
        let v_resp = server
            .handle_jsonrpc_line(&v_req.to_string())
            .expect("verify response");
        let (v_payload, is_err) = parse_tool_payload(&v_resp);
        assert!(!is_err);
        let cert_fact_ids = v_payload["verification_certificate"]["fact_ids"]
            .as_array()
            .expect("fact_ids");
        assert!(cert_fact_ids.iter().any(|v| v == "F99"));
        assert_eq!(
            v_payload["verification_certificate"]["content_sha256"]
                .as_str()
                .map(str::len),
            Some(64)
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn mcp_firewall_prepare_and_verify_restore_roundtrip() {
        let (server, dir) = make_test_server_with_vault(&[]);

        let prep_req = json!({
            "jsonrpc": "2.0",
            "id": 201,
            "method": "tools/call",
            "params": {
                "name": "firewall_prepare",
                "arguments": {
                    "prompt": "What is the termination notice period for alice@acme.com with key sk-test1234567890?",
                    "mode": "balanced",
                    "conflict_count": 0
                }
            }
        });
        let prep_resp = server
            .handle_jsonrpc_line(&prep_req.to_string())
            .expect("firewall_prepare response");
        assert!(
            !prep_resp.contains("alice@acme.com") && !prep_resp.contains("sk-test1234567890"),
            "firewall_prepare MCP response must never leak raw PII or secrets: {prep_resp}"
        );
        let (prep_payload, is_err) = parse_tool_payload(&prep_resp);
        assert!(!is_err);
        assert!(
            prep_payload.get("redaction_map").is_none(),
            "firewall_prepare MCP response must omit raw redaction_map"
        );
        let vault_id = prep_payload["vault_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .expect("non-empty vault_id");
        assert!(prep_payload["sanitized_prompt"]
            .as_str()
            .is_some_and(|s| s.contains("[EMAIL_1]") && !s.contains("alice@acme.com")));
        assert!(prep_payload["compressed_prompt"]
            .as_str()
            .is_some_and(|s| s.contains("[EMAIL_1]") && s.contains("[SECRET_1]")));
        assert_eq!(
            prep_payload["recommended_model_tier"].as_str(),
            Some("Tier 1: Local SLM")
        );

        let verify_req = json!({
            "jsonrpc": "2.0",
            "id": 202,
            "method": "tools/call",
            "params": {
                "name": "firewall_verify_restore",
                "arguments": {
                    "llm_answer": "### Summary\n- Notice period for [EMAIL_1] is 30 days using [SECRET_1] [F1].",
                    "facts": [
                        { "id": "F1", "text": "Notice period for [EMAIL_1] is 30 days using [SECRET_1]." }
                    ],
                    "vault_id": vault_id,
                    "restore_secrets": false
                }
            }
        });
        let verify_resp = server
            .handle_jsonrpc_line(&verify_req.to_string())
            .expect("firewall_verify_restore response");
        let (verify_payload, verify_err) = parse_tool_payload(&verify_resp);
        assert!(!verify_err);
        assert_eq!(verify_payload["passed"], true);
        assert_eq!(
            verify_payload["verification_certificate"]["content_sha256"]
                .as_str()
                .map(str::len),
            Some(64)
        );
        let restored = verify_payload["restored_answer"]
            .as_str()
            .expect("restored_answer");
        assert!(restored.contains("alice@acme.com"));
        assert!(restored.contains("[SECRET_1]"));
        assert!(!restored.contains("sk-test1234567890"));

        let _ = fs::remove_dir_all(dir);
    }
}
