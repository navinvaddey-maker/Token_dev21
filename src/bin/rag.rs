//! Local offline-first RAG companion binary (`src/bin/rag.rs` -> `rag` / `rag.exe`).
//!
//! Implements `ARCHITECTURE.md` §2.1 (Own Data mode):
//! - Watches a local directory for `.pdf`, `.docx`, `.txt`, and `.md` documents without uploading raw files.
//! - Runs incremental `(mtime_secs, file_size)` + SHA-256 indexing and local `all-MiniLM-L6-v2` + BM25 hybrid retrieval.
//! - Serves `GET /health`, `POST /retrieve`, `POST /reindex`, `POST /v1/firewall/prepare`,
//!   and `POST /v1/firewall/verify-restore` on `127.0.0.1:49152`, processes strict JSON requests
//!   via `--stdin`, or runs the `oryx-mcp` JSON-RPC 2.0 stdio server via `--mcp`.

use std::io::{self, BufRead, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;
use token_compress_engine::npae::grounding::verifier::NumberedFact;
use token_compress_engine::rag::embeddings::EmbeddingEngine;
use token_compress_engine::rag::firewall::{OryxContextFirewall, PiiRedactionMap};
use token_compress_engine::rag::local::{
    LocalHealthResponse, LocalIndexStore, LocalRagError, LocalRetrieveRequest,
    DEFAULT_INDEX_FILENAME, DEFAULT_LOCAL_EXTENSIONS,
};
use token_compress_engine::rag::mcp::OryxMcpServer;
use token_compress_engine::utils::sync::OryxSyncGuard;
use tower_http::cors::{AllowOrigin, CorsLayer};

const DEFAULT_PORT: u16 = 49152;
const DEFAULT_POLL_SECS: u64 = 3;

#[derive(Debug, Clone)]
struct CompanionConfig {
    watch_dir: PathBuf,
    index_path: PathBuf,
    port: u16,
    poll_secs: u64,
    stdin_mode: bool,
    mcp_mode: bool,
}

#[derive(Clone)]
struct CompanionState {
    watch_dir: PathBuf,
    index_path: PathBuf,
    store: Arc<RwLock<LocalIndexStore>>,
    embeddings: EmbeddingEngine,
    firewall: OryxContextFirewall,
}

#[derive(Debug, Deserialize)]
struct FirewallPrepareHttpRequest {
    prompt: String,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    conflict_count: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum HttpFactInput {
    Numbered(NumberedFact),
    Plain(String),
}

#[derive(Debug, Deserialize)]
struct FirewallVerifyRestoreHttpRequest {
    llm_answer: String,
    #[serde(default)]
    facts: Option<Vec<HttpFactInput>>,
    #[serde(default)]
    harness_prompt: Option<String>,
    #[serde(default)]
    redaction_map: Option<PiiRedactionMap>,
    #[serde(default)]
    restore_secrets: Option<bool>,
}

fn parse_args() -> Result<CompanionConfig> {
    parse_args_from(std::env::args().skip(1))
}

fn parse_args_from<I>(iter: I) -> Result<CompanionConfig>
where
    I: IntoIterator<Item = String>,
{
    let mut watch_dir = std::env::var("RAG_WATCH_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map_or_else(|| PathBuf::from("./rag_docs"), PathBuf::from);

    let mut index_path: Option<PathBuf> = std::env::var("RAG_INDEX_PATH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);

    let mut port: u16 = std::env::var("RAG_PORT")
        .ok()
        .and_then(|p| p.parse::<u16>().ok())
        .unwrap_or(DEFAULT_PORT);

    let mut poll_secs: u64 = DEFAULT_POLL_SECS;
    let mut stdin_mode = false;
    let mut mcp_mode = false;

    let mut args = iter.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--watch" | "--dir" => {
                let val = args
                    .next()
                    .context("--watch/--dir requires a directory path argument")?;
                watch_dir = PathBuf::from(val);
            }
            "--index" => {
                let val = args
                    .next()
                    .context("--index requires a file path argument")?;
                index_path = Some(PathBuf::from(val));
            }
            "--port" => {
                let val = args.next().context("--port requires a port number")?;
                port = val
                    .parse::<u16>()
                    .with_context(|| format!("invalid port '{val}'"))?;
            }
            "--poll-secs" => {
                let val = args
                    .next()
                    .context("--poll-secs requires an integer value")?;
                poll_secs = val
                    .parse::<u64>()
                    .with_context(|| format!("invalid poll interval '{val}'"))?
                    .max(1);
            }
            "--stdin" => {
                stdin_mode = true;
            }
            "--mcp" => {
                mcp_mode = true;
            }
            "--help" | "-h" => {
                println!(
                    "rag — Local Offline-First RAG Companion & Oryx MCP Server\n\n\
                     OPTIONS:\n  \
                       --dir <DIR>         Folder to watch for .pdf/.docx/.txt/.md (default: ./rag_docs)\n  \
                       --watch <DIR>       Alias for --dir\n  \
                       --index <FILE>      Local index JSON path (default: <WATCH>/.rag_local_index.json)\n  \
                       --port <PORT>       Loopback HTTP port (default: 49152)\n  \
                       --poll-secs <SECS>  Incremental scan interval (default: 3)\n  \
                       --stdin             Read JSON requests from stdin and write JSON to stdout\n  \
                       --mcp               Run pure-Rust MCP JSON-RPC 2.0 server over stdin/stdout"
                );
                std::process::exit(0);
            }
            other => {
                anyhow::bail!("unknown argument '{other}'; pass --help for usage");
            }
        }
    }

    if mcp_mode && stdin_mode {
        anyhow::bail!("--mcp and --stdin cannot be combined");
    }

    let resolved_index = index_path.unwrap_or_else(|| watch_dir.join(DEFAULT_INDEX_FILENAME));
    Ok(CompanionConfig {
        watch_dir,
        index_path: resolved_index,
        port,
        poll_secs,
        stdin_mode,
        mcp_mode,
    })
}

/// Checks whether an authority (`host` or `host:port`) is strictly a loopback target
/// (`localhost`, `127.0.0.1`, or `[::1]`) optionally followed by `:<valid_u16_port>`.
///
/// // FIX: C1 — enforces strict host boundary matching to prevent `localhost.evil.com`,
/// // `127.0.0.1.nip.io`, userinfo `@`, path suffixes, or DNS rebinding bypasses.
///
/// # Panics
/// Never.
fn is_valid_loopback_authority(authority: &str) -> bool {
    let lower = authority.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }

    let is_valid_port = |port_str: &str| -> bool {
        !port_str.is_empty()
            && port_str.bytes().all(|b| b.is_ascii_digit())
            && port_str.parse::<u16>().is_ok_and(|p| p > 0)
    };

    if let Some(rest) = lower.strip_prefix("[::1]") {
        return match rest {
            "" => true,
            _ => rest.strip_prefix(':').is_some_and(is_valid_port),
        };
    }

    match lower.split_once(':') {
        None => lower == "localhost" || lower == "127.0.0.1",
        Some((host, port_str)) => {
            (host == "localhost" || host == "127.0.0.1") && is_valid_port(port_str)
        }
    }
}

/// Validates that an HTTP `Origin` header strictly matches a local loopback origin
/// (`http://` or `https://` + `localhost` | `127.0.0.1` | `[::1]` + optional `:port`)
/// with no trailing paths, queries, fragments, or subdomain spoofing.
///
/// # Panics
/// Never.
fn is_local_origin(origin: &HeaderValue) -> bool {
    let Ok(raw) = origin.to_str() else {
        return false;
    };
    let lower = raw.to_ascii_lowercase();
    let Some(authority) = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))
    else {
        return false;
    };
    // Reject any trailing whitespace or non-authority characters via strict host/port check.
    if authority != authority.trim() {
        return false;
    }
    is_valid_loopback_authority(authority)
}

/// Axum middleware rejecting any request whose `Host` header is missing or not a loopback
/// host (`localhost`, `127.0.0.1`, `[::1]`, with optional `:port`) with `403 Forbidden`, and
/// rejecting any request carrying a non-loopback `Origin` header with `403 Forbidden`.
///
/// // FIX: C1 / H3 — DNS rebinding and cross-origin CSRF defense for the loopback companion HTTP server.
async fn validate_loopback_host_header(req: Request, next: Next) -> Response {
    let mut host_headers = req.headers().get_all(header::HOST).iter();
    let host_ok = match (host_headers.next(), host_headers.next()) {
        (Some(single), None) => single.to_str().is_ok_and(is_valid_loopback_authority),
        _ => false,
    };

    if !host_ok {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "status": "error", "error": "Forbidden: non-loopback Host header" })),
        )
            .into_response();
    }

    let origin_ok = req
        .headers()
        .get_all(header::ORIGIN)
        .iter()
        .all(is_local_origin);
    if !origin_ok {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "status": "error", "error": "Forbidden: non-loopback Origin header" })),
        )
            .into_response();
    }

    next.run(req).await
}

fn sync_blocking(
    watch_dir: &Path,
    index_path: &Path,
    store_lock: &Arc<RwLock<LocalIndexStore>>,
    embeddings: EmbeddingEngine,
) -> Result<token_compress_engine::rag::local::SyncSummary, String> {
    // Clone or operate on a working copy outside the lock so readers never stall during ONNX embedding.
    let mut working_store = {
        let guard = OryxSyncGuard::read_rwlock_recovering_poison(store_lock);
        guard.clone()
    };

    let summary = working_store
        .sync_folder(watch_dir, index_path, &embeddings)
        .map_err(|e| e.to_string())?;

    if summary.indexed > 0 || summary.removed > 0 {
        let mut guard = OryxSyncGuard::write_rwlock_recovering_poison(store_lock);
        *guard = working_store;
    }

    Ok(summary)
}

fn build_health(state: &CompanionState) -> LocalHealthResponse {
    let guard = OryxSyncGuard::read_rwlock_recovering_poison(&state.store);
    LocalHealthResponse {
        status: "ok".to_string(),
        watched_dir: state.watch_dir.to_string_lossy().to_string(),
        indexed_files: guard.files.len(),
        indexed_chunks: guard.total_chunks(),
        neural_embeddings: state.embeddings.is_neural(),
        extensions: DEFAULT_LOCAL_EXTENSIONS
            .iter()
            .map(|ext| (*ext).to_string())
            .collect(),
    }
}

async fn health_handler(State(state): State<CompanionState>) -> Json<LocalHealthResponse> {
    Json(build_health(&state))
}

async fn reindex_handler(State(state): State<CompanionState>) -> Response {
    let watch_dir = state.watch_dir.clone();
    let index_path = state.index_path.clone();
    let store = Arc::clone(&state.store);
    let embeddings = state.embeddings;

    let res = tokio::task::spawn_blocking(move || {
        sync_blocking(&watch_dir, &index_path, &store, embeddings)
    })
    .await;

    match res {
        Ok(Ok(_summary)) => (StatusCode::OK, Json(build_health(&state))).into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "status": "error", "error": err })),
        )
            .into_response(),
        Err(join_err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "status": "error", "error": join_err.to_string() })),
        )
            .into_response(),
    }
}

async fn retrieve_handler(
    State(state): State<CompanionState>,
    Json(req): Json<LocalRetrieveRequest>,
) -> Response {
    let store = Arc::clone(&state.store);
    let embeddings = state.embeddings;

    // ARCH: §6 Async Rules — run ONNX query embedding & scoring in spawn_blocking.
    let res = tokio::task::spawn_blocking(move || {
        let guard = OryxSyncGuard::read_rwlock_recovering_poison(&store);
        guard.retrieve(&req, &embeddings)
    })
    .await;

    match res {
        Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
        Ok(Err(LocalRagError::Validation(msg))) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "status": "error", "error": msg })),
        )
            .into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "status": "error", "error": err.to_string() })),
        )
            .into_response(),
        Err(join_err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "status": "error", "error": join_err.to_string() })),
        )
            .into_response(),
    }
}

async fn firewall_prepare_handler(
    State(state): State<CompanionState>,
    Json(req): Json<FirewallPrepareHttpRequest>,
) -> Response {
    let firewall = state.firewall.clone();
    // ARCH: §6 Async Rules — run reversible PII masking & PipelineOrchestrator compression off Tokio worker threads.
    let timed = tokio::time::timeout(
        Duration::from_secs(15),
        tokio::task::spawn_blocking(move || {
            firewall.prepare_request(
                &req.prompt,
                req.mode.as_deref(),
                req.conflict_count.unwrap_or(0),
            )
        }),
    )
    .await;

    match timed {
        Ok(Ok(Ok(prepared))) => (StatusCode::OK, Json(prepared)).into_response(),
        Ok(Ok(Err(msg))) if msg.starts_with("Invalid params:") => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "status": "error", "error": msg })),
        )
            .into_response(),
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "status": "error", "error": err })),
        )
            .into_response(),
        Ok(Err(join_err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "status": "error", "error": join_err.to_string() })),
        )
            .into_response(),
        Err(_) => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(json!({ "status": "error", "error": "Firewall prepare request timed out" })),
        )
            .into_response(),
    }
}

async fn firewall_verify_restore_handler(
    State(state): State<CompanionState>,
    Json(req): Json<FirewallVerifyRestoreHttpRequest>,
) -> Response {
    let firewall = state.firewall.clone();
    let timed = tokio::time::timeout(
        Duration::from_secs(15),
        tokio::task::spawn_blocking(move || {
            let mut numbered_facts = Vec::new();
            if let Some(raw_facts) = req.facts {
                for (idx, item) in raw_facts.into_iter().enumerate() {
                    match item {
                        HttpFactInput::Numbered(nf) => numbered_facts.push(nf),
                        HttpFactInput::Plain(text) => numbered_facts.push(NumberedFact {
                            id: format!("F{}", idx + 1),
                            text,
                        }),
                    }
                }
            }
            let redaction_map = req.redaction_map.unwrap_or_default();
            let restore_secrets = req.restore_secrets.unwrap_or(false);
            firewall.verify_and_restore(
                &req.llm_answer,
                &numbered_facts,
                req.harness_prompt.as_deref(),
                &redaction_map,
                restore_secrets,
            )
        }),
    )
    .await;

    match timed {
        Ok(Ok(Ok(verified))) => (StatusCode::OK, Json(verified)).into_response(),
        Ok(Ok(Err(msg)))
            if msg.starts_with("Invalid params:") || msg.contains("must not be empty") =>
        {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({ "status": "error", "error": msg })),
            )
                .into_response()
        }
        Ok(Ok(Err(err))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "status": "error", "error": err })),
        )
            .into_response(),
        Ok(Err(join_err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "status": "error", "error": join_err.to_string() })),
        )
            .into_response(),
        Err(_) => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(
                json!({ "status": "error", "error": "Firewall verify-restore request timed out" }),
            ),
        )
            .into_response(),
    }
}

fn build_companion_router(state: CompanionState) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(|origin, _| is_local_origin(origin)))
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([header::CONTENT_TYPE]);

    Router::new()
        .route("/health", get(health_handler))
        .route("/retrieve", post(retrieve_handler))
        .route("/reindex", post(reindex_handler))
        .route("/v1/firewall/prepare", post(firewall_prepare_handler))
        .route(
            "/v1/firewall/verify-restore",
            post(firewall_verify_restore_handler),
        )
        .with_state(state)
        .layer(DefaultBodyLimit::max(256 * 1024))
        .layer(cors)
        .layer(axum::middleware::from_fn(validate_loopback_host_header))
}

fn run_stdin_loop(state: &CompanionState) -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let output = match serde_json::from_str::<LocalRetrieveRequest>(trimmed) {
            Ok(req) => {
                let guard = OryxSyncGuard::read_rwlock_recovering_poison(&state.store);
                match guard.retrieve(&req, &state.embeddings) {
                    Ok(resp) => serde_json::to_string(&resp)?,
                    Err(err) => serde_json::to_string(
                        &json!({ "status": "error", "error": err.to_string() }),
                    )?,
                }
            }
            Err(err) => serde_json::to_string(
                &json!({ "status": "error", "error": format!("invalid request JSON: {err}") }),
            )?,
        };
        writeln!(stdout, "{output}")?;
        stdout.flush()?;
    }

    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cfg = parse_args()?;
    let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    if cfg.mcp_mode {
        // ARCH: §2.1 — In MCP stdio mode, stdout is strictly reserved for JSON-RPC 2.0 frames.
        tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .with_writer(std::io::stderr)
            .init();
    } else {
        tracing_subscriber::fmt().with_env_filter(env_filter).init();
    }

    let embeddings = EmbeddingEngine::new();
    let initial_store = LocalIndexStore::load_or_empty_for_engine(&cfg.index_path, &embeddings)
        .with_context(|| format!("failed to load local index at {}", cfg.index_path.display()))?;
    let store_lock = Arc::new(RwLock::new(initial_store));

    // Perform initial incremental scan before serving requests.
    let initial_summary = sync_blocking(&cfg.watch_dir, &cfg.index_path, &store_lock, embeddings)
        .map_err(|e| anyhow::anyhow!("initial folder sync failed: {e}"))?;

    tracing::info!(
        watch_dir = %cfg.watch_dir.display(),
        indexed = initial_summary.indexed,
        skipped = initial_summary.skipped_unchanged,
        removed = initial_summary.removed,
        failed = initial_summary.failed,
        neural = embeddings.is_neural(),
        "Local offline RAG index synchronized"
    );

    let firewall = OryxContextFirewall::with_in_memory_orchestrator()
        .with_runtime_handle(tokio::runtime::Handle::current());
    let state = CompanionState {
        watch_dir: cfg.watch_dir.clone(),
        index_path: cfg.index_path.clone(),
        store: Arc::clone(&store_lock),
        embeddings,
        firewall,
    };

    if cfg.stdin_mode {
        return tokio::task::spawn_blocking(move || run_stdin_loop(&state))
            .await
            .context("stdin worker failed")?;
    }

    spawn_periodic_watcher(state.clone(), Duration::from_secs(cfg.poll_secs));

    if cfg.mcp_mode {
        let mcp_server =
            OryxMcpServer::with_in_memory_orchestrator(Arc::clone(&state.store), state.embeddings)
                .with_runtime_handle(tokio::runtime::Handle::current());
        return tokio::task::spawn_blocking(move || mcp_server.run_stdio_loop())
            .await
            .context("mcp stdio worker failed")?;
    }

    let app = build_companion_router(state);

    let addr = SocketAddr::from(([127, 0, 0, 1], cfg.port));
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind local companion server to {addr}"))?;

    tracing::info!(
        url = %format!("http://{addr}"),
        watch_dir = %cfg.watch_dir.display(),
        "Local offline RAG companion listening (loopback only)"
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("local companion HTTP server failed")?;

    Ok(())
}

fn spawn_periodic_watcher(watcher_state: CompanionState, poll_interval: Duration) {
    // Background periodic folder watcher using (mtime, size) fast-path + SHA-256 incremental sync.
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(poll_interval);
        ticker.tick().await; // skip immediate tick right after startup sync
        loop {
            ticker.tick().await;
            let watch_dir = watcher_state.watch_dir.clone();
            let index_path = watcher_state.index_path.clone();
            let store = Arc::clone(&watcher_state.store);
            let emb = watcher_state.embeddings;
            match tokio::task::spawn_blocking(move || {
                sync_blocking(&watch_dir, &index_path, &store, emb)
            })
            .await
            {
                Ok(Ok(summary)) if summary.indexed > 0 || summary.removed > 0 => {
                    tracing::info!(
                        indexed = summary.indexed,
                        removed = summary.removed,
                        skipped = summary.skipped_unchanged,
                        "Incremental local folder sync updated index"
                    );
                }
                Ok(Err(err)) => {
                    tracing::warn!(error = %err, "Periodic local folder sync failed");
                }
                Err(join_err) => {
                    tracing::warn!(error = %join_err, "Periodic sync task panicked");
                }
                _ => {}
            }
        }
    });
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("Shutting down local offline RAG companion");
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use tower::ServiceExt;

    #[test]
    fn test_is_local_origin_strict_loopback_boundaries() {
        let valid_origins = [
            "http://localhost",
            "https://localhost",
            "http://localhost:3000",
            "https://localhost:8443",
            "http://127.0.0.1",
            "https://127.0.0.1",
            "http://127.0.0.1:49152",
            "https://127.0.0.1:8080",
            "http://[::1]",
            "https://[::1]",
            "http://[::1]:5173",
            "https://[::1]:49152",
            "HTTP://LOCALHOST:3000",
        ];
        for raw in valid_origins {
            let val = HeaderValue::from_str(raw).expect("valid header");
            assert!(
                is_local_origin(&val),
                "Expected local origin to pass: {raw}"
            );
        }

        let invalid_origins = [
            "https://localhost.evil.com",
            "http://localhost.evil.com:3000",
            "http://127.0.0.1.nip.io",
            "https://127.0.0.1.nip.io:8080",
            "http://evil.com",
            "http://localhost:3000/path",
            "http://localhost/path",
            "http://[::1]:3000/path",
            "http://[::1].evil.com",
            "http://user@localhost:3000",
            "http://localhost:",
            "http://localhost:99999",
            "http://localhost:-1",
            "http://localhost:+80",
            "ftp://localhost:3000",
            "null",
            "",
        ];
        for raw in invalid_origins {
            let val = HeaderValue::from_str(raw).expect("valid header");
            assert!(
                !is_local_origin(&val),
                "Expected spoofed/invalid origin to be rejected: {raw}"
            );
        }
    }

    #[test]
    fn test_is_valid_loopback_authority_rejects_dns_rebinding_hosts() {
        for host in [
            "localhost",
            "localhost:49152",
            "127.0.0.1",
            "127.0.0.1:49152",
            "[::1]",
            "[::1]:49152",
        ] {
            assert!(
                is_valid_loopback_authority(host),
                "Expected loopback host to pass: {host}"
            );
        }

        for host in [
            "localhost.evil.com",
            "127.0.0.1.nip.io",
            "evil.com",
            "evil.com:49152",
            "[::1].evil.com",
            "127.0.0.1:70000",
            "127.0.0.1:0",
            "localhost:0",
            "[::1]:0",
            "",
        ] {
            assert!(
                !is_valid_loopback_authority(host),
                "Expected spoofed host to fail: {host}"
            );
        }
    }

    #[tokio::test]
    async fn test_host_header_middleware_blocks_dns_rebinding() {
        let app = Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .layer(axum::middleware::from_fn(validate_loopback_host_header));

        // Valid loopback hosts pass
        for valid_host in ["127.0.0.1:49152", "localhost:49152", "[::1]:49152"] {
            let resp = app
                .clone()
                .oneshot(
                    axum::http::Request::builder()
                        .uri("/health")
                        .header(header::HOST, valid_host)
                        .body(Body::empty())
                        .expect("build request"),
                )
                .await
                .expect("execute request");
            assert_eq!(
                resp.status(),
                StatusCode::OK,
                "Expected 200 for valid host {valid_host}"
            );
        }

        // Spoofed or missing hosts fail with 403 Forbidden
        for bad_host in ["localhost.evil.com:49152", "127.0.0.1.nip.io", "evil.com"] {
            let resp = app
                .clone()
                .oneshot(
                    axum::http::Request::builder()
                        .uri("/health")
                        .header(header::HOST, bad_host)
                        .body(Body::empty())
                        .expect("build request"),
                )
                .await
                .expect("execute request");
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "Expected 403 for spoofed host {bad_host}"
            );
        }

        let missing_host_resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("execute request");
        assert_eq!(missing_host_resp.status(), StatusCode::FORBIDDEN);

        let dup_host_resp = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/health")
                    .header(header::HOST, "127.0.0.1:49152")
                    .header(header::HOST, "evil.com")
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("execute request");
        assert_eq!(dup_host_resp.status(), StatusCode::FORBIDDEN);
    }

    #[test]
    fn test_parse_args_supports_dir_and_mcp_flags() {
        let cfg = parse_args_from(vec![
            "--dir".to_string(),
            "/tmp/deals".to_string(),
            "--mcp".to_string(),
        ])
        .expect("parse --dir --mcp");
        assert_eq!(cfg.watch_dir, PathBuf::from("/tmp/deals"));
        assert_eq!(
            cfg.index_path,
            PathBuf::from("/tmp/deals").join(DEFAULT_INDEX_FILENAME)
        );
        assert!(cfg.mcp_mode);
        assert!(!cfg.stdin_mode);

        let conflict = parse_args_from(vec!["--mcp".to_string(), "--stdin".to_string()]);
        assert!(
            conflict.is_err(),
            "--mcp and --stdin must be mutually exclusive"
        );
    }

    #[tokio::test]
    async fn test_loopback_firewall_routes_prepare_verify_restore_and_host_guard() {
        let state = CompanionState {
            watch_dir: PathBuf::from("./rag_docs"),
            index_path: PathBuf::from("./rag_docs/.rag_local_index.json"),
            store: Arc::new(RwLock::new(LocalIndexStore::default())),
            embeddings: EmbeddingEngine::new(),
            firewall: OryxContextFirewall::with_in_memory_orchestrator()
                .with_runtime_handle(tokio::runtime::Handle::current()),
        };
        let app = build_companion_router(state);

        // 1. Spoofed Host header is rejected with 403 Forbidden on /v1/firewall/*
        let blocked = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .method(Method::POST)
                    .uri("/v1/firewall/prepare")
                    .header(header::HOST, "evil.com")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"prompt":"hello"}"#))
                    .expect("build blocked request"),
            )
            .await
            .expect("execute blocked request");
        assert_eq!(blocked.status(), StatusCode::FORBIDDEN);

        // 1b. Non-loopback Origin header is rejected with 403 Forbidden on /v1/firewall/*
        let bad_origin = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .method(Method::POST)
                    .uri("/v1/firewall/prepare")
                    .header(header::HOST, "127.0.0.1:49152")
                    .header(header::ORIGIN, "https://evil.com")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"prompt":"hello"}"#))
                    .expect("build bad origin request"),
            )
            .await
            .expect("execute bad origin request");
        assert_eq!(bad_origin.status(), StatusCode::FORBIDDEN);

        // 1c. Request exceeding 256 KiB DefaultBodyLimit is rejected with 413 Payload Too Large
        let huge_payload = format!("{{\"prompt\":\"{}\"}}", "x".repeat(260 * 1024));
        let oversized = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .method(Method::POST)
                    .uri("/v1/firewall/prepare")
                    .header(header::HOST, "127.0.0.1:49152")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(huge_payload))
                    .expect("build oversized request"),
            )
            .await
            .expect("execute oversized request");
        assert_eq!(oversized.status(), StatusCode::PAYLOAD_TOO_LARGE);

        // 2. POST /v1/firewall/prepare succeeds on loopback Host
        let prep_resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .method(Method::POST)
                    .uri("/v1/firewall/prepare")
                    .header(header::HOST, "127.0.0.1:49152")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "prompt": "What is the SLA uptime for alice@acme.com with Bearer tok_abc123?",
                            "mode": "balanced",
                            "conflict_count": 0
                        })
                        .to_string(),
                    ))
                    .expect("build prepare request"),
            )
            .await
            .expect("execute prepare request");
        assert_eq!(prep_resp.status(), StatusCode::OK);
        let prep_bytes = axum::body::to_bytes(prep_resp.into_body(), 1024 * 1024)
            .await
            .expect("read prepare body");
        let prep_json: serde_json::Value =
            serde_json::from_slice(&prep_bytes).expect("parse prepare json");
        assert!(prep_json["sanitized_prompt"]
            .as_str()
            .is_some_and(|s| s.contains("[EMAIL_1]") && !s.contains("alice@acme.com")));
        assert!(prep_json["compressed_prompt"]
            .as_str()
            .is_some_and(|s| s.contains("[EMAIL_1]") && s.contains("[SECRET_1]")));

        // 3. POST /v1/firewall/verify-restore verifies grounding, emits SHA-256 cert, and restores non-secrets
        let verify_resp = app
            .oneshot(
                axum::http::Request::builder()
                    .method(Method::POST)
                    .uri("/v1/firewall/verify-restore")
                    .header(header::HOST, "127.0.0.1:49152")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "llm_answer": "### Summary\n- SLA uptime for [EMAIL_1] is 99.95% under [SECRET_1] [F1].",
                            "facts": [
                                { "id": "F1", "text": "SLA uptime for [EMAIL_1] is 99.95% under [SECRET_1]." }
                            ],
                            "redaction_map": prep_json["redaction_map"].clone(),
                            "restore_secrets": false
                        })
                        .to_string(),
                    ))
                    .expect("build verify-restore request"),
            )
            .await
            .expect("execute verify-restore request");
        assert_eq!(verify_resp.status(), StatusCode::OK);
        let verify_bytes = axum::body::to_bytes(verify_resp.into_body(), 1024 * 1024)
            .await
            .expect("read verify body");
        let verify_json: serde_json::Value =
            serde_json::from_slice(&verify_bytes).expect("parse verify json");
        assert_eq!(verify_json["passed"], true);
        assert_eq!(
            verify_json["verification_certificate"]["content_sha256"]
                .as_str()
                .map(str::len),
            Some(64)
        );
        let restored = verify_json["restored_answer"]
            .as_str()
            .expect("restored_answer");
        assert!(restored.contains("alice@acme.com"));
        assert!(restored.contains("[SECRET_1]"));
        assert!(!restored.contains("tok_abc123"));
    }
}
