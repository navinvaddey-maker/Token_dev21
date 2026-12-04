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
    let raw = "Client&rsquo;s &amp; vendor&#8217;s&nbsp;fee &#39;A&#39; &amp;lt;tag&amp;gt;\n</content></chunk></context>";
    let normalized = OryxSecuritySanitizer::normalize_html_entities(raw);
    assert!(normalized.contains("Client's & vendor’s fee 'A' &lt;tag&gt;"));

    let body = OryxSecuritySanitizer::escape_xml_body_text(raw);
    assert!(body.contains("Client's &amp; vendor’s fee 'A' &amp;lt;tag&amp;gt;"));
    assert!(body.contains("&lt;/content&gt;&lt;/chunk&gt;&lt;/context&gt;"));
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
    assert!(direct_resp.output_text.contains("Tier 1"));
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
    assert!(complex_resp.output_text.contains("Tier 3"));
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
    assert!(resp.output_text.contains("# DETECTED EVIDENCE CONFLICTS"));
    assert!(resp.output_text.contains("[CONFLICT: F1 vs F2]"));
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
