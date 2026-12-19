//! End-to-end integration tests for Phase 1–3 RAG & Scenario Prompt Pipeline upgrades:
//! boundary-aware chunking, comparison & sibling retrieval, schema-driven conditional gaps,
//! HTML entity normalization & XML breakout defense, executed-only tools, deduplicated
//! single-source-of-truth prompts, adaptive domain contracts, and `[F#]` grounding trust loop.

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::similar_names,
    clippy::uninlined_format_args,
    clippy::unwrap_used
)]

use std::collections::HashSet;
use std::sync::Arc;

use sqlx::sqlite::SqlitePoolOptions;

use token_compress_engine::npae::aggressive::config::{ConfigHandle, UnifiedConfig};
use token_compress_engine::npae::grounding::verifier::{verify_grounding, VerifyGroundingRequest};
use token_compress_engine::npae::ory::OryEngine;
use token_compress_engine::pipeline::orchestrator::PipelineOrchestrator;
use token_compress_engine::rag::embeddings::EmbeddingEngine;
use token_compress_engine::rag::local::{LocalIndexStore, LocalRetrieveRequest};
use token_compress_engine::rag::retriever::DocumentRetriever;
use token_compress_engine::rag::store::RagStore;
use token_compress_engine::rag::types::{
    ChunkMetadata as StorageChunkMetadata, DocumentStatus, RagChunk as StorageRagChunk,
    RagDocument, RetrievalQuery, SourceReliability, VerificationStatus, DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MODEL_VERSION,
};
use token_compress_engine::scenario::{
    QueryComplexity, ScenarioDataSource, ScenarioDomainRegistry, ScenarioEgressGuard,
    ScenarioGapCheck, ScenarioModeRouter, ScenarioStyleRegistry, ScenarioToolRouter,
};
use token_compress_engine::types::{ChunkMetadata, RagChunk};
use token_compress_engine::utils::chunker::{ChunkingOptions, OryxTextChunker};
use token_compress_engine::utils::security::OryxSecuritySanitizer;
use token_compress_engine::utils::tokens::estimate_tokens;

async fn setup_migrated_pool() -> sqlx::SqlitePool {
    let pool = SqlitePoolOptions::new()
        .max_connections(1)
        .connect("sqlite::memory:")
        .await
        .expect("sqlite memory pool");
    sqlx::migrate!("./migrations")
        .run(&pool)
        .await
        .expect("migrations");
    sqlx::query(
        "INSERT INTO users (id, username, password_hash, email) VALUES ('u_pipe', 'u_pipe', 'x', 'pipe@test.local')",
    )
    .execute(&pool)
    .await
    .expect("insert user");
    pool
}

fn build_router() -> ScenarioModeRouter {
    ScenarioModeRouter::new(
        Arc::new(ScenarioDomainRegistry::load_from_file("config/scenario/domains.json").unwrap()),
        Arc::new(
            ScenarioStyleRegistry::load_from_file("config/scenario/styles.json", "prompts/styles")
                .unwrap(),
        ),
        Arc::new(ScenarioEgressGuard::load_from_file("config/scenario/egress.json").unwrap()),
        "prompts/styles".to_string(),
    )
}

fn build_orchestrator(pool: sqlx::SqlitePool) -> PipelineOrchestrator {
    let priors = Arc::new(dashmap::DashMap::new());
    let config_handle = Arc::new(ConfigHandle::new(UnifiedConfig {
        domain_taxonomy: vec![],
        roles: vec![],
        constraints: vec![],
    }));
    let ory = Arc::new(tokio::sync::Mutex::new(OryEngine::new()));
    PipelineOrchestrator::build_with_pool(priors, config_handle, ory, Some(pool))
}

// 1. Boundary-aware chunking: citations, decimals, tables, section titles, stub filtering & provenance
#[test]
fn test_1_boundary_aware_chunking_citations_tables_and_provenance() {
    let pages = vec![
        "Page 4 of 12".to_string(),
        concat!(
            "# Statutory & SLA Schedule\n",
            "Under Sec. 138 and Art. 21, e.g. Smith v. State, revenue reached $4.2M at 99.95% SLA. ",
            "Dr. Rao noted Acme Corp. holds Rs. 50,000 in escrow.\n",
            "| Tier | Cap | Notice |\n",
            "| Gold | $100k | 30 days |\n",
            "| Silver | $50k | 15 days |"
        )
        .to_string(),
    ];

    let chunks = OryxTextChunker::chunk_pages(
        &pages,
        "executed_msa_2026.pdf",
        &ChunkingOptions {
            target_words: 30,
            max_words: 45,
            overlap_words: 8,
            min_chunk_words: 12,
        },
    );

    assert!(
        chunks.iter().all(|c| c.content != "Page 4 of 12"),
        "Boilerplate stub page must be dropped"
    );
    let combined = chunks
        .iter()
        .map(|c| c.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(combined.contains("Sec. 138"));
    assert!(combined.contains("$4.2M"));
    assert!(combined.contains("99.95%"));
    assert!(combined.contains("Smith v. State"));
    assert!(combined.contains("| Tier | Cap | Notice |\n| Gold | $100k | 30 days |"));
    assert_eq!(
        chunks[0].section_title.as_deref(),
        Some("Statutory & SLA Schedule")
    );
    assert_eq!(chunks[0].source_reliability, SourceReliability::Primary);
    assert_eq!(chunks[0].verification_status, VerificationStatus::Verified);
}

// 2. Retrieval dedup + floor + diversity + Compare X vs Y + ±1 sibling proviso expansion
#[tokio::test]
async fn test_2_retrieval_dedup_diversity_comparison_and_sibling_expansion() {
    let pool = setup_migrated_pool().await;
    let engine = EmbeddingEngine::new();
    let store = RagStore::new(pool);
    let now = chrono::Utc::now();

    for (doc_id, filename) in [
        ("doc_alpha", "alpha_contract.pdf"),
        ("doc_beta", "beta_contract.pdf"),
    ] {
        store
            .insert_document(&RagDocument {
                id: doc_id.to_string(),
                user_id: "u_pipe".to_string(),
                filename: filename.to_string(),
                domain: Some("legal".to_string()),
                content_hash: format!("h_{doc_id}"),
                page_count: Some(1),
                chunk_count: Some(3),
                status: DocumentStatus::Ready,
                created_at: now,
                updated_at: now,
                collection_id: None,
                effective_date: None,
                version_label: None,
                supersedes_document_id: None,
            })
            .await
            .expect("insert doc");
    }

    let seed_chunks = vec![
        StorageRagChunk {
            id: "a0".into(),
            document_id: "doc_alpha".into(),
            chunk_index: 0,
            content: "Alpha Contract indemnity cap is limited to twelve months of fees.".into(),
            embedding: Some(
                engine.embed("Alpha Contract indemnity cap is limited to twelve months of fees."),
            ),
            metadata: Some(StorageChunkMetadata {
                page_number: Some(1),
                section_title: Some("Indemnity".into()),
                ..Default::default()
            }),
            token_count: Some(12),
            created_at: now,
            embedding_model: DEFAULT_EMBEDDING_MODEL.into(),
            model_version: DEFAULT_MODEL_VERSION.into(),
        },
        StorageRagChunk {
            id: "a1".into(),
            document_id: "doc_alpha".into(),
            chunk_index: 1,
            content: "Proviso: Alpha Contract confidentiality breaches are uncapped.".into(),
            embedding: Some(
                engine.embed("Proviso: Alpha Contract confidentiality breaches are uncapped."),
            ),
            metadata: Some(StorageChunkMetadata {
                page_number: Some(1),
                section_title: Some("Indemnity".into()),
                ..Default::default()
            }),
            token_count: Some(8),
            created_at: now,
            embedding_model: DEFAULT_EMBEDDING_MODEL.into(),
            model_version: DEFAULT_MODEL_VERSION.into(),
        },
        StorageRagChunk {
            id: "a_dup".into(),
            document_id: "doc_alpha".into(),
            chunk_index: 2,
            content: "Alpha Contract indemnity cap is limited to twelve months of fees".into(),
            embedding: Some(
                engine.embed("Alpha Contract indemnity cap is limited to twelve months of fees"),
            ),
            metadata: Some(StorageChunkMetadata {
                page_number: Some(2),
                section_title: Some("Indemnity".into()),
                ..Default::default()
            }),
            token_count: Some(12),
            created_at: now,
            embedding_model: DEFAULT_EMBEDDING_MODEL.into(),
            model_version: DEFAULT_MODEL_VERSION.into(),
        },
        StorageRagChunk {
            id: "b0".into(),
            document_id: "doc_beta".into(),
            chunk_index: 0,
            content: "Beta Contract indemnity cap equals $250,000 aggregate limit.".into(),
            embedding: Some(
                engine.embed("Beta Contract indemnity cap equals $250,000 aggregate limit."),
            ),
            metadata: Some(StorageChunkMetadata {
                page_number: Some(1),
                section_title: Some("Indemnity".into()),
                ..Default::default()
            }),
            token_count: Some(9),
            created_at: now,
            embedding_model: DEFAULT_EMBEDDING_MODEL.into(),
            model_version: DEFAULT_MODEL_VERSION.into(),
        },
    ];
    store
        .insert_chunks(&seed_chunks)
        .await
        .expect("insert chunks");

    let retriever = DocumentRetriever::new(store);
    let hits = retriever
        .retrieve_scoped(
            "default",
            &RetrievalQuery {
                query_text: "Compare Alpha Contract indemnity cap vs Beta Contract indemnity cap"
                    .into(),
                user_id: "u_pipe".into(),
                document_ids: None,
                top_k: 4,
                min_similarity: 0.1,
                ..Default::default()
            },
            None,
        )
        .await
        .expect("retrieve comparison");

    let docs: HashSet<&str> = hits.iter().map(|h| h.chunk.document_id.as_str()).collect();
    assert!(docs.contains("doc_alpha") && docs.contains("doc_beta"));
    let alpha_count = hits
        .iter()
        .filter(|h| h.chunk.document_id == "doc_alpha")
        .count();
    assert!(
        alpha_count <= 2,
        "Near-duplicate a_dup should be deduplicated and per-doc diversity respected: {hits:?}"
    );
    let alpha_primary = hits
        .iter()
        .find(|h| h.chunk.id == "a0")
        .expect("alpha primary hit");
    assert!(
        alpha_primary
            .chunk
            .content
            .contains("confidentiality breaches are uncapped"),
        "Adjacent ±1 sibling proviso must stitch into primary hit: {}",
        alpha_primary.chunk.content
    );

    // Also verify LocalIndexStore comparison retrieval works cleanly.
    let mut local_store = LocalIndexStore::default();
    local_store.files.insert(
        "alpha.pdf".into(),
        token_compress_engine::rag::local::IndexedLocalFile {
            source_file: "alpha.pdf".into(),
            file_extension: ".pdf".into(),
            sha256: "ha".into(),
            mtime_secs: None,
            file_size: None,
            chunks: vec![token_compress_engine::rag::local::IndexedLocalChunk {
                chunk_index: 0,
                page_number: 1,
                content: "Alpha SLA is 99.95% uptime.".into(),
                embedding: engine.embed("Alpha SLA is 99.95% uptime."),
                section_title: None,
                source_reliability: Some(SourceReliability::Primary),
                verification_status: Some(VerificationStatus::Verified),
            }],
        },
    );
    local_store.files.insert(
        "beta.docx".into(),
        token_compress_engine::rag::local::IndexedLocalFile {
            source_file: "beta.docx".into(),
            file_extension: ".docx".into(),
            sha256: "hb".into(),
            mtime_secs: None,
            file_size: None,
            chunks: vec![token_compress_engine::rag::local::IndexedLocalChunk {
                chunk_index: 0,
                page_number: 1,
                content: "Beta SLA is 99.5% uptime.".into(),
                embedding: engine.embed("Beta SLA is 99.5% uptime."),
                section_title: None,
                source_reliability: Some(SourceReliability::Secondary),
                verification_status: Some(VerificationStatus::Unverified),
            }],
        },
    );
    let local_resp = local_store
        .retrieve(
            &LocalRetrieveRequest {
                query: "Compare Alpha SLA and Beta SLA".into(),
                top_k: 2,
                file_extensions: vec![".pdf".into(), ".docx".into()],
            },
            &engine,
        )
        .expect("local comparison");
    let local_files: HashSet<&str> = local_resp
        .chunks
        .iter()
        .map(|c| c.source_file.as_str())
        .collect();
    assert!(local_files.contains("alpha.pdf") && local_files.contains("beta.docx"));
}

// 3. Conditional gap detection & word-boundary safety
#[test]
fn test_3_conditional_gap_detection_and_word_boundary_safety() {
    let reg = ScenarioDomainRegistry::load_from_file("config/scenario/domains.json").unwrap();
    let legal = reg.get_domain("legal").unwrap();
    let finance = reg.get_domain("finance").unwrap();

    // Procedural query -> liability_cap must NOT fire; DirectLookup skips jurisdiction_check too.
    let (ok_lookup, gaps_lookup) = ScenarioGapCheck::evaluate_contextual(
        "What is the filing deadline for cheque bounce?",
        legal,
        None,
        &[],
        QueryComplexity::DirectLookup,
    );
    assert!(
        ok_lookup,
        "Unexpected gaps on direct procedural lookup: {gaps_lookup:?}"
    );

    // Contract/breach query without cap -> liability_cap FIRES.
    let (_ok_contract, gaps_contract) = ScenarioGapCheck::evaluate_contextual(
        "Evaluate our vendor contract breach obligations under the SLA",
        legal,
        Some("india"),
        &[],
        QueryComplexity::ComplexAnalysis,
    );
    assert!(gaps_contract.iter().any(|g| g.rule_id == "liability_cap"));
    assert!(
        gaps_contract
            .iter()
            .all(|g| g.rule_id != "jurisdiction_check"),
        "geography=Some('india') must satisfy jurisdiction_check"
    );

    // Word-boundary safety: "capability" must NOT satisfy "cap", and "persons" must NOT satisfy "rs".
    let (_ok_boundary, gaps_boundary) = ScenarioGapCheck::evaluate_contextual(
        "Evaluate vendor contract breach capability for affected persons under the SLA",
        legal,
        Some("india"),
        &[],
        QueryComplexity::ComplexAnalysis,
    );
    assert!(
        gaps_boundary.iter().any(|g| g.rule_id == "liability_cap"),
        "'capability' and 'persons' must NOT falsely satisfy 'cap' or 'rs'"
    );

    // Context satisfaction: retrieved chunk stating liability cap satisfies liability_cap.
    let cap_chunk = RagChunk {
        domain_tag: "legal".into(),
        content: "Aggregate liability cap is limited to 12 months of fees.".into(),
        metadata: Some(ChunkMetadata {
            source_file: "msa.pdf".into(),
            page_number: Some(3),
            ..Default::default()
        }),
    };
    let (ok_ctx, gaps_ctx) = ScenarioGapCheck::evaluate_contextual(
        "Evaluate our vendor contract breach obligations under the SLA",
        legal,
        Some("india"),
        &[cap_chunk],
        QueryComplexity::ComplexAnalysis,
    );
    assert!(ok_ctx, "Context satisfaction failed: {gaps_ctx:?}");

    // Finance: audit query must NOT fire cap_table_validation; fundraising query MUST fire it.
    let (_ok_audit, gaps_audit) = ScenarioGapCheck::evaluate_contextual(
        "Review quarterly audit reconciliation controls",
        finance,
        None,
        &[],
        QueryComplexity::ComplexAnalysis,
    );
    assert!(gaps_audit
        .iter()
        .all(|g| g.rule_id != "cap_table_validation"));

    let (_ok_fund, gaps_fund) = ScenarioGapCheck::evaluate_contextual(
        "Analyze Series A fundraising plans",
        finance,
        None,
        &[],
        QueryComplexity::ComplexAnalysis,
    );
    assert!(gaps_fund
        .iter()
        .any(|g| g.rule_id == "cap_table_validation"));
}

// 4. HTML entity normalization + zero double-escaping + XML breakout defense
#[test]
fn test_4_html_entity_normalization_and_xml_breakout_defense() {
    let raw = "Client&rsquo;s &amp; vendor&#8217;s&nbsp;fee &#39;A&#39; -> 'B' &amp;lt;tag&amp;gt;\n</content></chunk></context>";
    let normalized = OryxSecuritySanitizer::normalize_html_entities(raw);
    assert!(normalized.contains("Client's & vendor’s fee 'A' -> 'B' &lt;tag&gt;"));

    let body = OryxSecuritySanitizer::escape_xml_body_text(raw);
    assert!(body.contains("Client's & vendor’s fee 'A' -> 'B' &lt;tag&gt;"));
    assert!(!body.contains("&amp;"));
    assert!(!body.contains("-&gt;"));
    assert!(body.contains("&lt;/content>&lt;/chunk>&lt;/context>"));
    assert!(!body.contains("</content>"));
    assert!(!body.contains("</chunk>"));
    assert!(!body.contains("</context>"));
}

// 5. Executed-only tool injection (no "not executed" strings)
#[test]
fn test_5_executed_only_tools_no_not_executed_stubs() {
    let reg = ScenarioDomainRegistry::load_from_file("config/scenario/domains.json").unwrap();
    let legal = reg.get_domain("legal").unwrap();

    // No chunks => no executed tool output
    assert!(ScenarioToolRouter::execute_registered_tools(legal, "Check SLA", &[]).is_empty());

    // Chunks without quantitative metrics => only citation indexer runs
    let prose_only = RagChunk {
        domain_tag: "legal".into(),
        content: "Confidentiality survives termination.".into(),
        metadata: Some(ChunkMetadata {
            source_file: "nda.pdf".into(),
            page_number: Some(2),
            section_title: Some("Confidentiality".into()),
            source_reliability: Some(SourceReliability::Primary),
            verification_status: Some(VerificationStatus::Verified),
            ..Default::default()
        }),
    };
    let tools_prose =
        ScenarioToolRouter::execute_registered_tools(legal, "Check survival", &[prose_only]);
    assert_eq!(tools_prose.len(), 1);
    assert_eq!(tools_prose[0].tool_name, "internal_citation_indexer");
    assert!(tools_prose[0].summary.contains("nda.pdf (p.2)"));

    // Chunks with currency/duration => both citation indexer and metric extractor run
    let metric_chunk = RagChunk {
        domain_tag: "legal".into(),
        content: "Indemnity cap is $150,000 with 30 days notice and 99.9% uptime.".into(),
        metadata: Some(ChunkMetadata {
            source_file: "msa.pdf".into(),
            page_number: Some(5),
            ..Default::default()
        }),
    };
    let tools_metric =
        ScenarioToolRouter::execute_registered_tools(legal, "Check cap", &[metric_chunk]);
    assert_eq!(tools_metric.len(), 2);
    assert!(tools_metric[1].summary.contains("$150,000"));
    assert!(tools_metric[1].summary.contains("30 days"));
    assert!(tools_metric[1].summary.contains("99.9%"));
}

// 6. Single-source-of-truth deduplicated prompt output across all modes
#[tokio::test]
async fn test_6_single_pass_deduplicated_prompt_across_modes() {
    let pool = setup_migrated_pool().await;
    let retriever = DocumentRetriever::new(RagStore::new(pool.clone()));
    let orch = build_orchestrator(pool);
    let router = build_router();

    let local_chunk = RagChunk {
        domain_tag: "legal".into(),
        content: "Vendor indemnity liability applies to third-party claims within 30 days.".into(),
        metadata: Some(ChunkMetadata {
            source_file: "vendor_msa.pdf".into(),
            page_number: Some(2),
            source_reliability: Some(SourceReliability::Primary),
            verification_status: Some(VerificationStatus::Verified),
            ..Default::default()
        }),
    };

    for cm in [None, Some("balanced"), Some("aggressive")] {
        let resp = router
            .route_and_execute_with_detail_level(
                "default",
                "Scenario",
                Some("legal"),
                None,
                None,
                "Analyze vendor indemnity obligations under the agreement",
                "u_pipe",
                "legal",
                cm,
                &retriever,
                Some(&orch),
                ScenarioDataSource::Own {
                    local_chunks: vec![local_chunk.clone()],
                },
                None,
            )
            .await
            .expect("scenario execution");

        let out = &resp.output_text;
        assert!(!out.contains("<metadata_gaps>"), "mode={cm:?}");
        assert!(!out.contains("not executed"), "mode={cm:?}");
        assert!(!out.contains("Compressed Execution Prompt"), "mode={cm:?}");
        assert!(
            !out.contains("Compressed Operational Prompt"),
            "mode={cm:?}"
        );
        assert_eq!(out.matches("id=\"F1\"").count(), 1, "mode={cm:?}");
        assert!(
            out.matches("[GAP WARNING").count() <= 2,
            "Gaps must appear only once in System Prompt (mode={cm:?}): {out}"
        );
    }

    // Regular mode with balanced compression must also be single-pass with zero appended prompt
    let reg_resp = router
        .route_and_execute_with_detail_level(
            "default",
            "Regular",
            None,
            Some("balanced"),
            None,
            "What is the vendor notice period?",
            "u_pipe",
            "legal",
            Some("balanced"),
            &retriever,
            Some(&orch),
            ScenarioDataSource::Own {
                local_chunks: vec![local_chunk],
            },
            None,
        )
        .await
        .expect("regular execution");
    assert!(!reg_resp
        .output_text
        .contains("Compressed Operational Prompt"));
    assert_eq!(reg_resp.output_text.matches("id=\"F1\"").count(), 1);
}

// 7. Adaptive output contracts across legal, business, finance, academic, general
#[tokio::test]
async fn test_7_adaptive_contracts_across_all_five_domains() {
    let pool = setup_migrated_pool().await;
    let retriever = DocumentRetriever::new(RagStore::new(pool));
    let router = build_router();

    let verified_chunk = RagChunk {
        domain_tag: "academic".into(),
        content: "Backpropagation computes gradients via the chain rule in 2 phases.".into(),
        metadata: Some(ChunkMetadata {
            source_file: "ml_textbook.pdf".into(),
            page_number: Some(10),
            section_title: Some("Neural Nets".into()),
            source_reliability: Some(SourceReliability::Primary),
            verification_status: Some(VerificationStatus::Verified),
            ..Default::default()
        }),
    };

    let direct_resp = router
        .route_and_execute_with_detail_level(
            "default",
            "Scenario",
            Some("academic"),
            None,
            None,
            "What is backpropagation?",
            "u_pipe",
            "researcher",
            None,
            &retriever,
            None,
            ScenarioDataSource::Own {
                local_chunks: vec![verified_chunk.clone()],
            },
            Some("auto"),
        )
        .await
        .expect("direct academic lookup");

    assert_eq!(direct_resp.complexity_tier, "direct_lookup");
    assert!(direct_resp
        .recommended_model_tier
        .as_deref()
        .is_some_and(|t| t.contains("Tier 1")));
    assert!(!direct_resp
        .output_text
        .contains("RECOMMENDED EXECUTION MODEL"));
    assert!(!direct_resp.output_text.contains("EXECUTED TOOL FINDINGS"));
    assert!(!direct_resp
        .output_text
        .contains("Executable Verification Table"));
    assert!(!direct_resp.output_text.contains("burden of proof"));

    let complex_resp = router
        .route_and_execute_with_detail_level(
            "default",
            "Scenario",
            Some("academic"),
            None,
            None,
            "Compare and evaluate backpropagation tradeoffs across deep residual networks and recurrent networks",
            "u_pipe",
            "researcher",
            None,
            &retriever,
            None,
            ScenarioDataSource::Own {
                local_chunks: vec![verified_chunk],
            },
            Some("auto"),
        )
        .await
        .expect("complex academic analysis");

    assert_eq!(complex_resp.complexity_tier, "complex_analysis");
    assert!(complex_resp
        .recommended_model_tier
        .as_deref()
        .is_some_and(|t| t.contains("Tier 3")));
    assert!(!complex_resp
        .output_text
        .contains("RECOMMENDED EXECUTION MODEL"));
    assert!(!complex_resp.output_text.contains("EXECUTED TOOL FINDINGS"));
    assert!(complex_resp
        .output_text
        .contains("Theoretical Framework & Core Principles"));
    // Clean Primary+Verified chunk with zero gaps/conflicts => no Verification Table needed!
    assert!(!complex_resp
        .output_text
        .contains("Executable Verification Table"));
    assert!(
        estimate_tokens(&direct_resp.output_text) < estimate_tokens(&complex_resp.output_text),
        "DirectLookup contract must be leaner than ComplexAnalysis"
    );

    // PendingVerification triggers Executable Verification Table on ComplexAnalysis across domains
    for domain_key in ["legal", "business", "finance", "academic", "general"] {
        let pending_chunk = RagChunk {
            domain_tag: domain_key.into(),
            content: "Quarterly target is $500k [VERIFY] pending sign-off.".into(),
            metadata: Some(ChunkMetadata {
                source_file: "draft_memo.pdf".into(),
                page_number: Some(1),
                source_reliability: Some(SourceReliability::Secondary),
                verification_status: Some(VerificationStatus::PendingVerification),
                ..Default::default()
            }),
        };
        let r = router
            .route_and_execute_with_detail_level(
                "default",
                "Scenario",
                Some(domain_key),
                None,
                None,
                "Analyze quarterly targets and compliance risks",
                "u_pipe",
                "admin",
                None,
                &retriever,
                None,
                ScenarioDataSource::Own {
                    local_chunks: vec![pending_chunk],
                },
                Some("structured"),
            )
            .await
            .expect("domain structured execution");

        assert!(
            r.output_text.contains("Executable Verification Table"),
            "PendingVerification must trigger Executable Verification Table for domain {domain_key}"
        );
        if domain_key != "legal" {
            assert!(
                !r.output_text
                    .to_ascii_lowercase()
                    .contains("burden of proof"),
                "Non-legal domain '{domain_key}' must not leak legal jargon"
            );
        }
    }
}

// 8. Wave 2 Trust Loop: EvidenceBundle conflict detection + verify_grounding integration
#[tokio::test]
async fn test_8_wave2_conflict_detection_and_verify_grounding_trust_loop() {
    let pool = setup_migrated_pool().await;
    let retriever = DocumentRetriever::new(RagStore::new(pool));
    let router = build_router();

    let c1 = RagChunk {
        domain_tag: "finance".into(),
        content: "Acme Corp Q3 enterprise revenue reached $4.2M.".into(),
        metadata: Some(ChunkMetadata {
            source_file: "q3_audited_10q.pdf".into(),
            page_number: Some(4),
            source_reliability: Some(SourceReliability::Primary),
            verification_status: Some(VerificationStatus::Verified),
            similarity_score: Some(0.95),
            ..Default::default()
        }),
    };
    let c2 = RagChunk {
        domain_tag: "finance".into(),
        content: "Acme Corp Q3 enterprise revenue reached $4.8M.".into(),
        metadata: Some(ChunkMetadata {
            source_file: "press_release_memo.pdf".into(),
            page_number: Some(1),
            source_reliability: Some(SourceReliability::Secondary),
            verification_status: Some(VerificationStatus::Unverified),
            similarity_score: Some(0.90),
            ..Default::default()
        }),
    };

    let resp = router
        .route_and_execute_with_detail_level(
            "default",
            "Scenario",
            Some("finance"),
            None,
            None,
            "Evaluate Acme Corp Q3 enterprise revenue",
            "u_pipe",
            "finance",
            None,
            &retriever,
            None,
            ScenarioDataSource::Own {
                local_chunks: vec![c1, c2],
            },
            None,
        )
        .await
        .expect("conflict scenario");

    assert!(
        !resp.conflicts.is_empty(),
        "Numeric contradiction across 2 docs must be detected"
    );
    assert!(resp.conflicts[0].contains("[CONFLICT: F1 vs F2]"));
    assert!(!resp.output_text.contains("# DETECTED EVIDENCE CONFLICTS"));
    assert!(!resp.output_text.contains("[CONFLICT: F1 vs F2]"));
    assert!(resp.output_text.contains("Executable Verification Table"));
    assert_eq!(resp.grounding_facts.len(), 2);

    // Grounded answer passes verify_grounding against resp.grounding_facts
    let grounded_answer = "\
| # | Item | Status | Answer | Source |
|---|---|---|---|---|
| 1 | Acme Corp Q3 enterprise revenue | FOUND | Acme Corp Q3 enterprise revenue reached $4.2M. | [F1] |";
    let ok_report = verify_grounding(&VerifyGroundingRequest {
        numbered_facts: resp.grounding_facts.clone(),
        requested_items: vec!["Acme Corp Q3 enterprise revenue".into()],
        llm_answer: grounded_answer.into(),
        ..Default::default()
    })
    .expect("verify_grounding grounded");
    assert!(ok_report.passed, "Grounded answer must pass: {ok_report:?}");

    // Fabricated number fails verify_grounding
    let fabricated_answer = "\
| # | Item | Status | Answer | Source |
|---|---|---|---|---|
| 1 | Acme Corp Q3 enterprise revenue | FOUND | Acme Corp Q3 enterprise revenue reached $9.9M. | [F1] |";
    let bad_report = verify_grounding(&VerifyGroundingRequest {
        numbered_facts: resp.grounding_facts,
        requested_items: vec!["Acme Corp Q3 enterprise revenue".into()],
        llm_answer: fabricated_answer.into(),
        ..Default::default()
    })
    .expect("verify_grounding fabricated");
    assert!(
        !bad_report.passed,
        "Fabricated $9.9M must fail verify_grounding: {bad_report:?}"
    );
}

// 9. Lean LLM-ready prompt metadata separation
#[tokio::test]
async fn test_9_lean_output_text_separates_orchestrator_metadata() {
    let pool = setup_migrated_pool().await;
    let retriever = DocumentRetriever::new(RagStore::new(pool));
    let router = build_router();

    let chunk = RagChunk {
        domain_tag: "finance".into(),
        content: "Q4 revenue reached $4.2M with 18% EBITDA margin and 30 days receivable cycle."
            .into(),
        metadata: Some(ChunkMetadata {
            source_file: "annual_report.pdf".into(),
            page_number: Some(1),
            section_title: Some("Financial Highlights".into()),
            source_reliability: Some(SourceReliability::Primary),
            verification_status: Some(VerificationStatus::Verified),
            ..Default::default()
        }),
    };

    let resp = router
        .route_and_execute_with_detail_level(
            "default",
            "Scenario",
            Some("finance"),
            None,
            None,
            "What is the Q4 revenue?",
            "u_pipe",
            "finance",
            None,
            &retriever,
            None,
            ScenarioDataSource::Own {
                local_chunks: vec![chunk],
            },
            None,
        )
        .await
        .expect("lean scenario execution");

    assert!(!resp.output_text.contains("EXECUTED TOOL FINDINGS"));
    assert!(!resp.output_text.contains("RECOMMENDED EXECUTION MODEL"));
    assert!(!resp.output_text.contains("Model Tier:"));
    assert!(!resp.output_text.contains("Complexity:"));
    assert!(!resp.output_text.contains("DISCLAIMER:"));
    assert!(!resp
        .output_text
        .contains("OPERATIONAL CONSTRAINTS & GAP WARNINGS"));
    assert!(resp
        .output_text
        .contains("You are an expert Finance analyst."));
    assert!(resp
        .output_text
        .contains("# 2. TARGET RESPONSE SCHEMA CONTRACT"));
    assert!(resp
        .recommended_model_tier
        .as_deref()
        .is_some_and(|t| t.contains("Tier 1")));
    assert!(resp.model_tier_rationale.is_some());
    assert!(!resp.executed_tools.is_empty());
    assert!(resp
        .disclaimer
        .as_deref()
        .is_some_and(|d| d.contains("DISCLAIMER:")));
}

// 10. Multi-turn continuation: near-duplicate suppression in Scenario & Regular modes
#[tokio::test]
async fn test_10_near_duplicate_prior_objective_suppressed_in_scenario_and_regular() {
    let pool = setup_migrated_pool().await;
    let retriever = DocumentRetriever::new(RagStore::new(pool));
    let router = build_router();

    let chunk = RagChunk {
        domain_tag: "finance".into(),
        content: "Annual revenue is $12.4M with $8.1M Enterprise and $4.3M SMB.".into(),
        metadata: Some(ChunkMetadata {
            source_file: "fy25_report.pdf".into(),
            page_number: Some(1),
            section_title: Some("Revenue".into()),
            ..Default::default()
        }),
    };

    let dup_cont = token_compress_engine::scenario::ScenarioContinuationContext {
        turn_number: 2,
        prior_objective: "What is the company's annual revenue breakdown?".into(),
        active_constraints: vec![],
    };

    let scenario_dup = router
        .handle_ask(token_compress_engine::scenario::ScenarioAskInput {
            tenant_id: "default",
            app_mode: "scenario",
            domain_key: Some("finance"),
            style_key: None,
            geography: None,
            question: "What is the company's annual revenue breakdown?",
            user_id: "u_pipe",
            user_business_type: "finance",
            compression_mode: None,
            retriever: &retriever,
            orchestrator: None,
            data_source: ScenarioDataSource::Own {
                local_chunks: vec![chunk.clone()],
            },
            detail_level: None,
            document_ids: None,
            continuation: Some(&dup_cont),
            include_superseded: false,
        })
        .await
        .expect("scenario duplicate cont");
    assert!(!scenario_dup
        .output_text
        .contains("PRIOR CONVERSATION CONTEXT"));

    let regular_dup = router
        .handle_ask(token_compress_engine::scenario::ScenarioAskInput {
            tenant_id: "default",
            app_mode: "regular",
            domain_key: None,
            style_key: Some("concise"),
            geography: None,
            question: "What is the company's annual revenue breakdown?",
            user_id: "u_pipe",
            user_business_type: "finance",
            compression_mode: None,
            retriever: &retriever,
            orchestrator: None,
            data_source: ScenarioDataSource::Own {
                local_chunks: vec![chunk.clone()],
            },
            detail_level: None,
            document_ids: None,
            continuation: Some(&dup_cont),
            include_superseded: false,
        })
        .await
        .expect("regular duplicate cont");
    assert!(!regular_dup.output_text.contains("Prior Turn"));
    assert!(regular_dup
        .prompt_sections
        .as_ref()
        .and_then(|s| s.prior_context.as_ref())
        .is_none());

    let distinct_cont = token_compress_engine::scenario::ScenarioContinuationContext {
        turn_number: 2,
        prior_objective: "Summarize FY25 cash burn and runway <script>x</script>".into(),
        active_constraints: vec![],
    };
    let regular_distinct = router
        .handle_ask(token_compress_engine::scenario::ScenarioAskInput {
            tenant_id: "default",
            app_mode: "regular",
            domain_key: None,
            style_key: Some("concise"),
            geography: None,
            question: "What is the company's annual revenue breakdown?",
            user_id: "u_pipe",
            user_business_type: "finance",
            compression_mode: None,
            retriever: &retriever,
            orchestrator: None,
            data_source: ScenarioDataSource::Own {
                local_chunks: vec![chunk],
            },
            detail_level: None,
            document_ids: None,
            continuation: Some(&distinct_cont),
            include_superseded: false,
        })
        .await
        .expect("regular distinct cont");
    let regular_sections = regular_distinct
        .prompt_sections
        .as_ref()
        .expect("regular prompt_sections");
    assert_eq!(
        regular_sections.prior_context.as_deref(),
        Some("Prior Turn 1: Summarize FY25 cash burn and runway &lt;script>x&lt;/script>")
    );
    assert!(!regular_sections.objective.contains("Prior Turn"));
    assert!(!regular_distinct
        .output_text
        .contains("[Prior Turn 1 Context:"));
}

// 11. Multi-section single-PDF retrieval across Cloud RAG and LocalIndexStore
#[tokio::test]
async fn test_11_multi_section_single_pdf_retrieval_cloud_and_local() {
    let pool = setup_migrated_pool().await;
    let engine = EmbeddingEngine::new();
    let store = RagStore::new(pool);
    let now = chrono::Utc::now();

    store
        .insert_document(&RagDocument {
            id: "doc_annual".into(),
            user_id: "u_pipe".into(),
            filename: "acme_annual_2025.pdf".into(),
            domain: Some("finance".into()),
            content_hash: "h_annual_2025".into(),
            page_count: Some(10),
            chunk_count: Some(3),
            status: DocumentStatus::Ready,
            created_at: now,
            updated_at: now,
            collection_id: None,
            effective_date: None,
            version_label: None,
            supersedes_document_id: None,
        })
        .await
        .expect("insert annual pdf");

    let p1_prose = "Executive Summary: Acme Corp delivered strong annual revenue growth in FY2025 driven by enterprise expansion.";
    let p4_hr =
        "Employee Wellness & Benefits: Staff receive 20 days paid vacation and gym reimbursement.";
    let p8_table =
        "| Segment | FY2024 | FY2025 |\n| Enterprise | $6.2M | $8.9M |\n| SMB | $2.8M | $3.5M |\n| Total | $9.0M | $12.4M |";

    store
        .insert_chunks(&[
            StorageRagChunk {
                id: "c_p1".into(),
                document_id: "doc_annual".into(),
                chunk_index: 0,
                content: p1_prose.into(),
                embedding: Some(engine.embed(p1_prose)),
                metadata: Some(StorageChunkMetadata {
                    page_number: Some(1),
                    section_title: Some("Executive Summary".into()),
                    ..Default::default()
                }),
                token_count: Some(16),
                created_at: now,
                embedding_model: DEFAULT_EMBEDDING_MODEL.into(),
                model_version: DEFAULT_MODEL_VERSION.into(),
            },
            StorageRagChunk {
                id: "c_p4".into(),
                document_id: "doc_annual".into(),
                chunk_index: 1,
                content: p4_hr.into(),
                embedding: Some(engine.embed(p4_hr)),
                metadata: Some(StorageChunkMetadata {
                    page_number: Some(4),
                    section_title: Some("Employee Benefits".into()),
                    ..Default::default()
                }),
                token_count: Some(15),
                created_at: now,
                embedding_model: DEFAULT_EMBEDDING_MODEL.into(),
                model_version: DEFAULT_MODEL_VERSION.into(),
            },
            StorageRagChunk {
                id: "c_p8".into(),
                document_id: "doc_annual".into(),
                chunk_index: 2,
                content: p8_table.into(),
                embedding: Some(engine.embed(p8_table)),
                metadata: Some(StorageChunkMetadata {
                    page_number: Some(8),
                    section_title: Some("Revenue Breakdown".into()),
                    ..Default::default()
                }),
                token_count: Some(28),
                created_at: now,
                embedding_model: DEFAULT_EMBEDDING_MODEL.into(),
                model_version: DEFAULT_MODEL_VERSION.into(),
            },
        ])
        .await
        .expect("insert multi-section chunks");

    let retriever = DocumentRetriever::new(store);
    let router = build_router();
    let cloud_resp = router
        .handle_ask(token_compress_engine::scenario::ScenarioAskInput {
            tenant_id: "default",
            app_mode: "scenario",
            domain_key: Some("finance"),
            style_key: None,
            geography: None,
            question: "What is the company's annual revenue breakdown?",
            user_id: "u_pipe",
            user_business_type: "finance",
            compression_mode: None,
            retriever: &retriever,
            orchestrator: None,
            data_source: ScenarioDataSource::Cloud,
            detail_level: None,
            document_ids: None,
            continuation: None,
            include_superseded: false,
        })
        .await
        .expect("cloud multi-section retrieval");

    assert!(
        cloud_resp.output_text.contains("Executive Summary")
            || cloud_resp.output_text.contains("enterprise expansion"),
        "Expected p.1 prose summary in Cloud RAG output: {}",
        cloud_resp.output_text
    );
    assert!(
        cloud_resp.output_text.contains("Revenue Breakdown")
            && cloud_resp.output_text.contains("$8.9M"),
        "Expected p.8 tabular Revenue Breakdown section in Cloud RAG output: {}",
        cloud_resp.output_text
    );
    assert!(
        !cloud_resp.output_text.contains("Employee Wellness"),
        "Off-topic p.4 HR section must not leak into revenue query"
    );

    // LocalIndexStore must also surface p.8 Revenue Breakdown via section_title BM25 scoring.
    let mut local_store = LocalIndexStore::default();
    local_store.files.insert(
        "acme_annual_2025.pdf".into(),
        token_compress_engine::rag::local::IndexedLocalFile {
            source_file: "acme_annual_2025.pdf".into(),
            file_extension: ".pdf".into(),
            sha256: "h_local_annual".into(),
            mtime_secs: None,
            file_size: None,
            chunks: vec![
                token_compress_engine::rag::local::IndexedLocalChunk {
                    chunk_index: 0,
                    page_number: 1,
                    content: p1_prose.into(),
                    embedding: engine.embed(p1_prose),
                    section_title: Some("Executive Summary".into()),
                    source_reliability: Some(SourceReliability::Primary),
                    verification_status: Some(VerificationStatus::Verified),
                },
                token_compress_engine::rag::local::IndexedLocalChunk {
                    chunk_index: 1,
                    page_number: 4,
                    content: p4_hr.into(),
                    embedding: engine.embed(p4_hr),
                    section_title: Some("Employee Benefits".into()),
                    source_reliability: Some(SourceReliability::Primary),
                    verification_status: Some(VerificationStatus::Verified),
                },
                token_compress_engine::rag::local::IndexedLocalChunk {
                    chunk_index: 2,
                    page_number: 8,
                    content: p8_table.into(),
                    embedding: engine.embed(p8_table),
                    section_title: Some("Revenue Breakdown".into()),
                    source_reliability: Some(SourceReliability::Primary),
                    verification_status: Some(VerificationStatus::Verified),
                },
            ],
        },
    );

    let local_resp = local_store
        .retrieve(
            &LocalRetrieveRequest {
                query: "What is the company's annual revenue breakdown?".into(),
                top_k: 5,
                file_extensions: vec![".pdf".into()],
            },
            &engine,
        )
        .expect("local multi-section retrieve");
    let pages: HashSet<u32> = local_resp.chunks.iter().map(|c| c.page_number).collect();
    assert!(
        pages.contains(&1) && pages.contains(&8),
        "LocalIndexStore must return both p.1 prose and p.8 Revenue Breakdown table: {:?}",
        local_resp.chunks
    );
}

// 12. Out-of-corpus negative query against Own Data chunks must return is_empty_knowledge == true
#[tokio::test]
async fn test_12_own_data_negative_out_of_corpus_query_returns_empty_knowledge() {
    let pool = setup_migrated_pool().await;
    let retriever = DocumentRetriever::new(RagStore::new(pool));
    let router = build_router();

    let unrelated_chunk = RagChunk {
        domain_tag: "finance".into(),
        content: "Q4 enterprise revenue reached $8.9M with 18% EBITDA margin under the MSA.".into(),
        metadata: Some(ChunkMetadata {
            source_file: "annual_report.pdf".into(),
            page_number: Some(1),
            section_title: Some("Financial Highlights".into()),
            ..Default::default()
        }),
    };

    let scenario_resp = router
        .route_and_execute_with_source(
            "Scenario",
            Some("finance"),
            None,
            None,
            "What is the recipe for chicken biryani?",
            "u_pipe",
            "finance",
            None,
            &retriever,
            None,
            ScenarioDataSource::Own {
                local_chunks: vec![unrelated_chunk.clone()],
            },
        )
        .await
        .expect("own data negative scenario query must succeed cleanly");

    assert!(
        scenario_resp.is_empty_knowledge,
        "Out-of-corpus negative query must return is_empty_knowledge == true, got: {}",
        scenario_resp.output_text
    );
    assert!(scenario_resp.citations.is_empty());

    let regular_resp = router
        .route_and_execute_with_source(
            "Regular",
            None,
            Some("concise"),
            None,
            "What is the recipe for chicken biryani?",
            "u_pipe",
            "legal",
            None,
            &retriever,
            None,
            ScenarioDataSource::Own {
                local_chunks: vec![unrelated_chunk],
            },
        )
        .await
        .expect("own data negative regular query must succeed cleanly");

    assert!(
        regular_resp.is_empty_knowledge,
        "Out-of-corpus negative regular query must return is_empty_knowledge == true, got: {}",
        regular_resp.output_text
    );
    assert!(regular_resp.citations.is_empty());
}
