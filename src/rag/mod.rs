//! Hybrid cloud and local RAG subsystem: ingestion, model registry, caches, store, and retrieval.
//!
//! // ARCH: ARCHITECTURE.md §2.1, §3.1–§3.3 — Exposes `model_registry`, `embeddings`, `embed_cache`,
//! // `extractors`, `fts_query`, `fusion`, `lifecycle`, `query_rewriter`, `ingest`, `reembed`, `store`,
//! // `retriever`, `local`, `firewall`, `mcp`, and `types`.

pub mod embed_cache;
pub mod embeddings;
pub mod extractors;
pub mod firewall;
pub mod fts_query;
pub mod fusion;
pub mod ingest;
pub mod lifecycle;
pub mod local;
pub mod mcp;
pub mod model_registry;
pub mod query_rewriter;
pub mod reembed;
pub mod retriever;
pub mod store;
pub mod types;
