//! Self-contained 7-slice Golden RAG Benchmark (`eval_rag_golden`).
//!
//! // ARCH: ARCHITECTURE.md §3.2 — End-to-end verification of hybrid retrieval (dense + FTS5),
//! // multi-turn query contextualization, sticky-header/cross-page chunking, bitemporal supersession
//! // exclusion, negative-query abstention, deterministic grounding polarity/role checks, and
//! // end-to-end `founder_dataroom` diligence evaluation (aliases, cross-scale conflicts, ARR/MRR
//! // reconciliation, and audit query decomposition).
//! // nrule.md §9 ("Evaluation before claims"): measures `Recall@5`, `MRR`, `NDCG@5`,
//! // `Conflict Precision/Recall`, and `Abstention FPR` against in-memory SQLite (`sqlite::memory:`)
//! // with real migrations and `EmbeddingEngine::new()`.

#![allow(
    clippy::cast_precision_loss,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::uninlined_format_args
)]

use std::collections::HashSet;
use std::sync::Arc;

use sqlx::sqlite::SqlitePoolOptions;
use token_compress_engine::npae::aggressive::structurer::{
    EvidenceBundle, PromptBudget, Provenance,
};
use token_compress_engine::npae::grounding::verifier::{
    verify_grounding, ClaimIssueKind, VerifyGroundingRequest,
};
use token_compress_engine::rag::embeddings::EmbeddingEngine;
use token_compress_engine::rag::query_rewriter::QueryRewriter;
use token_compress_engine::rag::retriever::DocumentRetriever;
use token_compress_engine::rag::store::RagStore;
use token_compress_engine::rag::types::{
    ChunkMetadata, DocumentStatus, RagChunk, RagDocument, RetrievalQuery,
};
use token_compress_engine::scenario::pipeline::detect_scenario_conflicts;
use token_compress_engine::scenario::{
    NumericReconcilerTool, ScenarioAskInput, ScenarioDataSource, ScenarioDomainConfig,
    ScenarioDomainRegistry, ScenarioEgressGuard, ScenarioModeRouter, ScenarioNamespaceGuard,
    ScenarioStyleRegistry, ScenarioToolExecutor,
};
use token_compress_engine::types::{
    ChunkMetadata as PipelineChunkMetadata, RagChunk as PipelineRagChunk,
};
use token_compress_engine::utils::chunker::{ChunkingOptions, OryxTextChunker};

const TEST_TENANT: &str = "default";
const TEST_USER: &str = "u_golden_eval";
const TOP_K: usize = 5;

struct SeedChunkSpec<'a> {
    chunk_id: &'a str,
    chunk_index: i64,
    page_number: i64,
    section_title: &'a str,
    content: &'a str,
}

async fn setup_migrated_pool() -> sqlx::SqlitePool {
    let pool = SqlitePoolOptions::new()
        .max_connections(1)
        .connect("sqlite::memory:")
        .await
        .expect("connect in-memory sqlite");
    sqlx::migrate!("./migrations")
        .run(&pool)
        .await
        .expect("run migrations");
    sqlx::query(
        "INSERT INTO users (id, username, password_hash, email) VALUES ($1, $2, 'x', 'golden@test.local')",
    )
    .bind(TEST_USER)
    .bind(TEST_USER)
    .execute(&pool)
    .await
    .expect("seed user");
    pool
}

#[allow(clippy::too_many_arguments)]
async fn seed_document_with_chunks(
    store: &RagStore,
    engine: &EmbeddingEngine,
    doc_id: &str,
    filename: &str,
    domain: &str,
    supersedes_document_id: Option<&str>,
    chunks: &[SeedChunkSpec<'_>],
) {
    let now = chrono::Utc::now();
    store
        .insert_document_with_tenant(
            &RagDocument {
                id: doc_id.to_string(),
                user_id: TEST_USER.to_string(),
                filename: filename.to_string(),
                domain: Some(domain.to_string()),
                content_hash: format!("hash_{doc_id}"),
                page_count: Some(1),
                chunk_count: Some(i64::try_from(chunks.len()).unwrap_or(0)),
                status: DocumentStatus::Ready,
                created_at: now,
                updated_at: now,
                collection_id: None,
                effective_date: None,
                version_label: None,
                supersedes_document_id: supersedes_document_id.map(str::to_string),
            },
            TEST_TENANT,
        )
        .await
        .expect("insert document");

    let contextual_texts: Vec<String> = chunks
        .iter()
        .map(|spec| {
            OryxTextChunker::format_contextual_embedding_text(
                filename,
                Some(spec.section_title),
                Some(spec.page_number),
                None,
                spec.content,
            )
        })
        .collect();
    let text_refs: Vec<&str> = contextual_texts.iter().map(String::as_str).collect();
    let (vectors, model_name, model_version) = engine.embed_batch_with_model(&text_refs);

    let rows: Vec<RagChunk> = chunks
        .iter()
        .zip(vectors)
        .map(|(spec, vec)| RagChunk {
            id: spec.chunk_id.to_string(),
            document_id: doc_id.to_string(),
            chunk_index: spec.chunk_index,
            content: spec.content.to_string(),
            embedding: Some(vec),
            metadata: Some(ChunkMetadata {
                page_number: Some(spec.page_number),
                section_title: Some(spec.section_title.to_string()),
                ..Default::default()
            }),
            token_count: Some(i64::try_from(spec.content.split_whitespace().count()).unwrap_or(0)),
            created_at: now,
            embedding_model: model_name.to_string(),
            model_version: model_version.to_string(),
        })
        .collect();

    store.insert_chunks(&rows).await.expect("insert chunks");
}

fn compute_ir_metrics(
    ranked_ids: &[String],
    gold_ids: &HashSet<&str>,
    k: usize,
) -> (f64, f64, f64) {
    let top_k: Vec<&str> = ranked_ids.iter().take(k).map(String::as_str).collect();
    let first_hit_rank = top_k.iter().position(|id| gold_ids.contains(id));

    let recall = if first_hit_rank.is_some() { 1.0 } else { 0.0 };
    let mrr = first_hit_rank.map_or(0.0, |idx| 1.0 / ((idx + 1) as f64));

    let mut dcg = 0.0;
    for (idx, id) in top_k.iter().enumerate() {
        if gold_ids.contains(id) {
            dcg += 1.0 / ((idx + 2) as f64).log2();
        }
    }
    let ideal_hits = gold_ids.len().min(k);
    let mut idcg = 0.0;
    for idx in 0..ideal_hits {
        idcg += 1.0 / ((idx + 2) as f64).log2();
    }
    let ndcg = if idcg > 0.0 { dcg / idcg } else { 0.0 };

    (recall, mrr, ndcg)
}

#[tokio::test]
async fn slice_1_hybrid_precision_acronyms_and_paraphrase() {
    let pool = setup_migrated_pool().await;
    let engine = EmbeddingEngine::new();
    let store = RagStore::new(pool);

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_fin_q1",
        "q1_finance_report.pdf",
        "financial_records",
        None,
        &[SeedChunkSpec {
            chunk_id: "fin_arr_ebitda",
            chunk_index: 0,
            page_number: 1,
            section_title: "Q1 ARR and EBITDA Performance",
            content: "Q1 Annual Recurring Revenue (ARR) reached $18.4M, up 32% YoY, while adjusted EBITDA margin expanded to 21.5% due to cloud infrastructure savings.",
        }],
    )
    .await;

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_legal_ip",
        "us_master_services_agreement.pdf",
        "legal_docs",
        None,
        &[SeedChunkSpec {
            chunk_id: "legal_ip_indemnity",
            chunk_index: 0,
            page_number: 4,
            section_title: "US Intellectual Property Indemnification",
            content: "Under US law, Vendor shall defend and indemnify Customer against third-party IP infringement claims, subject to a US IP indemnification cap of $3,000,000.",
        }],
    )
    .await;

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_ai_sla",
        "ai_ml_platform_sla_q1.pdf",
        "general",
        None,
        &[SeedChunkSpec {
            chunk_id: "ai_sla_uptime",
            chunk_index: 0,
            page_number: 2,
            section_title: "Q1 AI/ML Inference SLA Guarantees",
            content: "Production AI and ML inference endpoints guarantee 99.95% monthly uptime in Q1, with service credits issued if p99 latency exceeds 400ms for over 15 minutes.",
        }],
    )
    .await;

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_hr_leave",
        "employee_hr_leave_policy_2026.pdf",
        "general",
        None,
        &[SeedChunkSpec {
            chunk_id: "hr_pto_policy",
            chunk_index: 0,
            page_number: 1,
            section_title: "HR Paid Time Off & Parental Leave Policy",
            content: "Full-time employees accrue 20 days of paid annual vacation leave per year, may carry over up to 5 unused PTO days into January, and receive 16 weeks of paid parental leave.",
        }],
    )
    .await;

    let retriever = DocumentRetriever::new(store);
    let eval_cases: &[(&str, &str)] = &[
        // Stopword-heavy query
        ("What are the Q1 AI SLA uptime guarantees?", "ai_sla_uptime"),
        // 2-char acronym query
        ("US IP indemnification cap", "legal_ip_indemnity"),
        // Acronym + metric query
        ("Q1 ARR EBITDA margin", "fin_arr_ebitda"),
        // Paraphrase: finance operating profitability & recurring sales
        (
            "How much recurring revenue and operating profit margin did Q1 achieve?",
            "fin_arr_ebitda",
        ),
        // Paraphrase: HR unused vacation rollover
        (
            "How many unused vacation days can staff carry over into the new year?",
            "hr_pto_policy",
        ),
        // Paraphrase: AI service credit latency threshold
        (
            "When do machine learning inference API customers receive SLA credits?",
            "ai_sla_uptime",
        ),
    ];

    let mut recall_sum = 0.0;
    let mut mrr_sum = 0.0;
    let mut ndcg_sum = 0.0;

    for &(query_text, gold_id) in eval_cases {
        let hits = retriever
            .retrieve_scoped(
                TEST_TENANT,
                &RetrievalQuery {
                    query_text: query_text.to_string(),
                    user_id: TEST_USER.to_string(),
                    document_ids: None,
                    top_k: TOP_K,
                    min_similarity: 0.05,
                    ..Default::default()
                },
                None,
            )
            .await
            .expect("retrieve slice 1");

        let ranked_ids: Vec<String> = hits.into_iter().map(|h| h.chunk.id).collect();
        let gold: HashSet<&str> = HashSet::from([gold_id]);
        let (r, mrr, ndcg) = compute_ir_metrics(&ranked_ids, &gold, TOP_K);
        recall_sum += r;
        mrr_sum += mrr;
        ndcg_sum += ndcg;
    }

    let n = eval_cases.len() as f64;
    let recall_at_5 = recall_sum / n;
    let mrr = mrr_sum / n;
    let ndcg_at_5 = ndcg_sum / n;

    println!(
        "[Slice 1] Hybrid Precision (n={}, neural={}): Recall@5={:.4}, MRR={:.4}, NDCG@5={:.4}",
        eval_cases.len(),
        retriever.is_neural_active(),
        recall_at_5,
        mrr,
        ndcg_at_5
    );

    assert!(
        recall_at_5 >= 0.80,
        "Slice 1 Recall@5 {recall_at_5:.4} fell below 0.80"
    );
    assert!(mrr >= 0.65, "Slice 1 MRR {mrr:.4} fell below 0.65");
}

#[tokio::test]
async fn slice_2_multiturn_coreference_retrieval() {
    let pool = setup_migrated_pool().await;
    let engine = EmbeddingEngine::new();
    let store = RagStore::new(pool);

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_acme_b",
        "acme_corp_series_b_term_sheet.pdf",
        "financial_records",
        None,
        &[
            SeedChunkSpec {
                chunk_id: "acme_voting",
                chunk_index: 0,
                page_number: 1,
                section_title: "Acme Corp Series B Board & Voting Rights",
                content: "Acme Corp Series B Preferred holders elect two directors and vote together with common stock on an as-converted basis.",
            },
            SeedChunkSpec {
                chunk_id: "acme_anti_dilution",
                chunk_index: 1,
                page_number: 2,
                section_title: "Acme Corp Series B Anti-Dilution Protection",
                content: "Acme Corp Series B anti-dilution clause applies broad-based weighted-average conversion price adjustment upon any down-round issuance.",
            },
        ],
    )
    .await;

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_beta_a",
        "beta_labs_series_a_term_sheet.pdf",
        "financial_records",
        None,
        &[
            SeedChunkSpec {
                chunk_id: "beta_voting",
                chunk_index: 0,
                page_number: 1,
                section_title: "Beta Labs Series A Board & Voting Rights",
                content: "Beta Labs Series A Preferred holders elect one director and retain protective veto rights over debt issuance.",
            },
            SeedChunkSpec {
                chunk_id: "beta_anti_dilution",
                chunk_index: 1,
                page_number: 2,
                section_title: "Beta Labs Series A Anti-Dilution Protection",
                content: "Beta Labs Series A anti-dilution clause grants full-ratchet price protection for eighteen months post-closing.",
            },
        ],
    )
    .await;

    let prior_objective = "Analyze Acme Corp Series B liquidation preference";
    let followup_query = "What about their anti-dilution clause?";
    let contextualized_query =
        QueryRewriter::contextualize_followup_query(followup_query, Some(prior_objective), &[]);

    assert!(
        contextualized_query.contains("Acme") && contextualized_query.contains("Series"),
        "Expected contextualized query to carry Acme Series B context, got: {contextualized_query}"
    );

    let retriever = DocumentRetriever::new(store);
    let hits = retriever
        .retrieve_scoped(
            TEST_TENANT,
            &RetrievalQuery {
                query_text: contextualized_query.clone(),
                user_id: TEST_USER.to_string(),
                document_ids: None,
                top_k: TOP_K,
                min_similarity: 0.05,
                ..Default::default()
            },
            None,
        )
        .await
        .expect("retrieve slice 2");

    assert!(!hits.is_empty(), "Slice 2 must return hits");
    println!(
        "[Slice 2] Contextualized='{contextualized_query}' -> top1_id={}, top1_doc={}",
        hits[0].chunk.id, hits[0].document_filename
    );
    assert_eq!(
        hits[0].chunk.id,
        "acme_anti_dilution",
        "Expected Acme Corp's anti-dilution chunk to rank #1, got: {:?}",
        hits.iter().map(|h| &h.chunk.id).collect::<Vec<_>>()
    );
}

#[test]
fn slice_3_sticky_table_headers_and_cross_page_chunking() {
    // (a) 15-row financial table exceeding target_words -> continuation chunks retain header row.
    let mut table_lines = vec![
        "# Quarterly Financial Summary".to_string(),
        "| Metric | FY24 | FY25 |".to_string(),
        "|---|---|---|".to_string(),
    ];
    for i in 1..=15 {
        table_lines.push(format!(
            "| Segment {i:02} Operating Revenue | ${}.{}M | ${}.{}M |",
            10 + i,
            i % 9,
            14 + i,
            (i + 3) % 9
        ));
    }
    let table_page = table_lines.join("\n");

    let table_chunks = OryxTextChunker::chunk_pages(
        &[table_page],
        "fy25_financial_schedule.pdf",
        &ChunkingOptions {
            target_words: 45,
            max_words: 65,
            overlap_words: 8,
            min_chunk_words: 5,
        },
    );

    assert!(
        table_chunks.len() >= 2,
        "Expected 15-row financial table to split into >= 2 chunks, got {}",
        table_chunks.len()
    );
    for (idx, chunk) in table_chunks.iter().enumerate() {
        assert!(
            chunk.content.contains("Metric | FY24 | FY25"),
            "Table chunk #{idx} missing sticky header `Metric | FY24 | FY25`: {}",
            chunk.content
        );
    }

    // (b) 2-page contract clause under the same section -> Page 2's first chunk carries overlap from Page 1.
    let page_1 = concat!(
        "# 4. Confidentiality & Survival\n",
        "Receiving Party shall hold all Proprietary Information in strict confidence using at least reasonable care. ",
        "Confidentiality obligations survive expiration or termination of this Agreement for five full years."
    );
    let page_2 = concat!(
        "Disclosures compelled by court order require prompt prior written notice where legally permissible. ",
        "Upon written request, Receiving Party shall certify destruction of all copies."
    );

    let contract_chunks = OryxTextChunker::chunk_pages(
        &[page_1.to_string(), page_2.to_string()],
        "executed_nda_2026.pdf",
        &ChunkingOptions {
            target_words: 60,
            max_words: 80,
            overlap_words: 18,
            min_chunk_words: 5,
        },
    );

    let page_2_first_chunk = contract_chunks
        .iter()
        .find(|c| c.page_number == 2)
        .expect("Page 2 must produce at least one chunk");

    assert!(
        page_2_first_chunk
            .content
            .contains("Confidentiality obligations survive expiration or termination of this Agreement for five full years."),
        "Expected Page 2 first chunk to carry trailing overlap from Page 1, got: {}",
        page_2_first_chunk.content
    );
    assert!(
        page_2_first_chunk
            .content
            .contains("Disclosures compelled by court order"),
        "Expected Page 2 first chunk to retain Page 2 content"
    );

    println!(
        "[Slice 3] Table chunks={} (all sticky-header verified), Page-2 cross-page overlap verified",
        table_chunks.len()
    );
}

#[tokio::test]
async fn slice_4_bitemporal_supersession_exclusion() {
    let pool = setup_migrated_pool().await;
    let engine = EmbeddingEngine::new();
    let store = RagStore::new(pool);

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_msa_v1",
        "msa_v1.pdf",
        "legal_docs",
        None,
        &[SeedChunkSpec {
            chunk_id: "msa_v1_cap",
            chunk_index: 0,
            page_number: 5,
            section_title: "Limitation of Liability",
            content: "Under MSA v1, aggregate liability cap for all claims shall not exceed $1M.",
        }],
    )
    .await;

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_msa_v2",
        "msa_v2.pdf",
        "legal_docs",
        Some("doc_msa_v1"),
        &[SeedChunkSpec {
            chunk_id: "msa_v2_cap",
            chunk_index: 0,
            page_number: 5,
            section_title: "Amended Limitation of Liability",
            content:
                "Under amended MSA v2, aggregate liability cap for all claims is increased to $5M.",
        }],
    )
    .await;

    let query_text = "liability cap";
    let query_vec = engine.embed(query_text);
    let model_name = engine.active_model_name();
    let model_version = engine.active_model_version();

    // Direct dense channel check
    let dense_hits = store
        .search_filtered_scoped_for_model(
            TEST_TENANT,
            &query_vec,
            TEST_USER,
            None,
            TOP_K,
            0.05,
            model_name,
            model_version,
            &|_| true,
        )
        .await
        .expect("dense search");
    assert!(
        dense_hits
            .iter()
            .any(|h| h.document_filename == "msa_v2.pdf"),
        "Dense channel must return msa_v2.pdf"
    );
    assert!(
        dense_hits
            .iter()
            .all(|h| h.document_filename != "msa_v1.pdf"),
        "Dense channel must exclude superseded msa_v1.pdf"
    );

    // Direct FTS5 channel check
    let fts_hits = store
        .search_fts_scoped(TEST_TENANT, query_text, TEST_USER, None, TOP_K)
        .await
        .expect("fts search");
    assert!(
        fts_hits.iter().any(|h| h.document_filename == "msa_v2.pdf"),
        "FTS5 channel must return msa_v2.pdf"
    );
    assert!(
        fts_hits.iter().all(|h| h.document_filename != "msa_v1.pdf"),
        "FTS5 channel must exclude superseded msa_v1.pdf"
    );

    // Unified DocumentRetriever::retrieve_scoped check
    let retriever = DocumentRetriever::new(store);
    let unified_hits = retriever
        .retrieve_scoped(
            TEST_TENANT,
            &RetrievalQuery {
                query_text: query_text.to_string(),
                user_id: TEST_USER.to_string(),
                document_ids: None,
                top_k: TOP_K,
                min_similarity: 0.05,
                ..Default::default()
            },
            None,
        )
        .await
        .expect("retrieve_scoped slice 4");

    assert!(
        unified_hits
            .iter()
            .any(|h| h.document_filename == "msa_v2.pdf" && h.chunk.content.contains("$5M")),
        "DocumentRetriever must return msa_v2.pdf ($5M liability cap)"
    );
    assert!(
        unified_hits
            .iter()
            .all(|h| h.document_filename != "msa_v1.pdf"),
        "DocumentRetriever must return 0 hits from superseded msa_v1.pdf"
    );

    println!(
        "[Slice 4] Supersession verified: dense_hits={}, fts_hits={}, unified_hits={} (all msa_v2.pdf, 0 msa_v1.pdf)",
        dense_hits.len(),
        fts_hits.len(),
        unified_hits.len()
    );
}

#[tokio::test]
async fn slice_5_abstention_negative_queries() {
    let pool = setup_migrated_pool().await;
    let engine = EmbeddingEngine::new();
    let store = RagStore::new(pool);

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_corp_legal",
        "corporate_msa_2026.pdf",
        "legal_docs",
        None,
        &[SeedChunkSpec {
            chunk_id: "corp_indemnity",
            chunk_index: 0,
            page_number: 3,
            section_title: "Indemnification and Liability",
            content: "Vendor indemnifies Buyer against third-party intellectual property infringement claims up to $2M.",
        }],
    )
    .await;

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_corp_fin",
        "fy26_financial_highlights.pdf",
        "financial_records",
        None,
        &[SeedChunkSpec {
            chunk_id: "corp_ebitda",
            chunk_index: 0,
            page_number: 1,
            section_title: "Revenue and EBITDA Summary",
            content: "Consolidated annual revenue totaled $42.5M with GAAP gross margin of 74.2% and adjusted EBITDA of $9.1M.",
        }],
    )
    .await;

    let retriever = DocumentRetriever::new(store);
    let neural_active = retriever.is_neural_active();

    let negative_queries = [
        "chicken biryani recipe",
        "kubernetes ingress controller yaml",
        "offside rule in football",
        "best sourdough bread hydration",
    ];

    let mut false_positives = 0usize;
    for &neg_query in &negative_queries {
        let dense_filter = |res: &token_compress_engine::rag::types::SearchResult| {
            let dense_score = neural_active.then_some(res.similarity_score);
            ScenarioNamespaceGuard::is_chunk_relevant_with_semantic_floor(
                neg_query,
                &res.chunk.content,
                res.chunk
                    .metadata
                    .as_ref()
                    .and_then(|m| m.section_title.as_deref()),
                dense_score,
            )
        };
        let sparse_filter = |res: &token_compress_engine::rag::types::SearchResult| {
            ScenarioNamespaceGuard::is_chunk_relevant_with_semantic_floor(
                neg_query,
                &res.chunk.content,
                res.chunk
                    .metadata
                    .as_ref()
                    .and_then(|m| m.section_title.as_deref()),
                None,
            )
        };

        let hits = retriever
            .retrieve_split_filtered_scoped(
                TEST_TENANT,
                &RetrievalQuery {
                    query_text: neg_query.to_string(),
                    user_id: TEST_USER.to_string(),
                    document_ids: None,
                    top_k: TOP_K,
                    min_similarity: 0.42,
                    ..Default::default()
                },
                None,
                &dense_filter,
                &sparse_filter,
            )
            .await
            .expect("retrieve negative query");

        if !hits.is_empty() {
            false_positives += 1;
        }
    }

    let abstention_fpr = (false_positives as f64) / (negative_queries.len() as f64);
    println!(
        "[Slice 5] Negative queries={}, false_positives={}, Abstention FPR={:.4}",
        negative_queries.len(),
        false_positives,
        abstention_fpr
    );
    assert_eq!(
        abstention_fpr, 0.0,
        "Expected Abstention FPR == 0.0, got {abstention_fpr:.4}"
    );
}

#[test]
fn slice_6_adversarial_polarity_and_role_swap_verification() {
    // (a) Negation flip: "Vendor is liable for $1M" citing "Vendor is not liable for $1M"
    let negation_flip_req = VerifyGroundingRequest {
        facts: vec!["[F1] Vendor is not liable for $1M".to_string()],
        requested_items: vec!["Vendor Liability".to_string()],
        llm_answer: concat!(
            "| # | Item | Status | Answer | Source |\n",
            "|---|---|---|---|---|\n",
            "| 1 | Vendor Liability | FOUND | Vendor is liable for $1M | [F1] |"
        )
        .to_string(),
        ..Default::default()
    };
    let negation_report =
        verify_grounding(&negation_flip_req).expect("verify_grounding negation flip");
    assert!(
        !negation_report.passed,
        "Negation flip must fail grounding verification"
    );
    assert_eq!(negation_report.unsupported_claims.len(), 1);
    assert_eq!(
        negation_report.unsupported_claims[0].issue,
        ClaimIssueKind::PolarityOrRoleMismatch
    );

    // (b) Entity role swap: "Seller pays Buyer $1M" citing "Buyer pays Seller $1M"
    let role_swap_req = VerifyGroundingRequest {
        facts: vec!["[F1] Buyer pays Seller $1M".to_string()],
        requested_items: vec!["Payment Direction".to_string()],
        llm_answer: concat!(
            "| # | Item | Status | Answer | Source |\n",
            "|---|---|---|---|---|\n",
            "| 1 | Payment Direction | FOUND | Seller pays Buyer $1M | [F1] |"
        )
        .to_string(),
        ..Default::default()
    };
    let role_swap_report =
        verify_grounding(&role_swap_req).expect("verify_grounding entity role swap");
    assert!(
        !role_swap_report.passed,
        "Entity role swap must fail grounding verification"
    );
    assert_eq!(role_swap_report.unsupported_claims.len(), 1);
    assert_eq!(
        role_swap_report.unsupported_claims[0].issue,
        ClaimIssueKind::PolarityOrRoleMismatch
    );

    // (c) Accurately grounded claim: "Buyer pays Seller $1M" citing "Buyer pays Seller $1M"
    let accurate_req = VerifyGroundingRequest {
        facts: vec!["[F1] Buyer pays Seller $1M".to_string()],
        requested_items: vec!["Payment Direction".to_string()],
        llm_answer: concat!(
            "| # | Item | Status | Answer | Source |\n",
            "|---|---|---|---|---|\n",
            "| 1 | Payment Direction | FOUND | Buyer pays Seller $1M | [F1] |"
        )
        .to_string(),
        ..Default::default()
    };
    let accurate_report = verify_grounding(&accurate_req).expect("verify_grounding accurate claim");
    assert!(
        accurate_report.passed,
        "Accurately grounded claim must pass: {:?}",
        accurate_report.unsupported_claims
    );
    assert_eq!(accurate_report.grounded.len(), 1);
    assert!(accurate_report.unsupported_claims.is_empty());

    println!(
        "[Slice 6] Adversarial Polarity/Role Swap: negation_flip=PolarityOrRoleMismatch, role_swap=PolarityOrRoleMismatch, accurate=PASSED (score={:.2})",
        accurate_report.grounding_score
    );
}

fn build_founder_scenario_router() -> ScenarioModeRouter {
    ScenarioModeRouter::new(
        Arc::new(
            ScenarioDomainRegistry::load_from_file("config/scenario/domains.json")
                .expect("load config/scenario/domains.json"),
        ),
        Arc::new(
            ScenarioStyleRegistry::load_from_file("config/scenario/styles.json", "prompts/styles")
                .expect("load config/scenario/styles.json"),
        ),
        Arc::new(
            ScenarioEgressGuard::load_from_file("config/scenario/egress.json")
                .expect("load config/scenario/egress.json"),
        ),
        "prompts/styles".to_string(),
    )
}

fn make_pipeline_chunk(source_file: &str, domain_tag: &str, content: &str) -> PipelineRagChunk {
    PipelineRagChunk {
        domain_tag: domain_tag.to_string(),
        content: content.to_string(),
        metadata: Some(PipelineChunkMetadata {
            source_file: source_file.to_string(),
            page_number: Some(1),
            ..Default::default()
        }),
    }
}

fn has_evidence_conflict_pair(fact_a: &str, fact_b: &str) -> bool {
    let mut bundle = EvidenceBundle::new();
    bundle.push_fact(
        fact_a,
        Provenance::RagDocument {
            source_file: "doc_a.pdf".to_string(),
            page_number: Some(1),
            score: 0.9,
        },
        0.9,
    );
    bundle.push_fact(
        fact_b,
        Provenance::RagDocument {
            source_file: "doc_b.pdf".to_string(),
            page_number: Some(1),
            score: 0.9,
        },
        0.9,
    );
    !bundle.pack(&PromptBudget::default()).conflicts.is_empty()
}

fn has_evidence_conflict_triple(facts: &[&str]) -> bool {
    let mut bundle = EvidenceBundle::new();
    for (idx, fact) in facts.iter().enumerate() {
        bundle.push_fact(
            fact,
            Provenance::RagDocument {
                source_file: format!("doc_{idx}.pdf"),
                page_number: Some(1),
                score: 0.9,
            },
            0.9,
        );
    }
    !bundle.pack(&PromptBudget::default()).conflicts.is_empty()
}

fn has_arr_mrr_mismatch_pair(
    fact_a: &str,
    fact_b: &str,
    founder_domain: &ScenarioDomainConfig,
) -> bool {
    let chunks = vec![
        make_pipeline_chunk("board_update_q3.pdf", "business", fact_a),
        make_pipeline_chunk("financial_model_q3.pdf", "accounting-tax", fact_b),
    ];
    NumericReconcilerTool
        .execute(founder_domain, "Reconcile ARR and MRR", &chunks)
        .is_some_and(|out| out.contains("ARR/MRR mismatch"))
}

#[tokio::test]
async fn slice_7_founder_dataroom_end_to_end_diligence() {
    let pool = setup_migrated_pool().await;
    let store = RagStore::new(pool);
    let engine = EmbeddingEngine::new();
    let router = build_founder_scenario_router();
    let founder_domain = router
        .domain_registry
        .get_domain("founder_dataroom")
        .expect("founder_dataroom domain config")
        .clone();

    // 1. Seed 6-doc Founder Data Room corpus + consumer gaming decoy
    seed_document_with_chunks(
        &store,
        &engine,
        "doc_founder_pitch",
        "pitch_deck_q3.pdf",
        "software",
        None,
        &[SeedChunkSpec {
            chunk_id: "pitch_c1",
            chunk_index: 0,
            page_number: 2,
            section_title: "SaaS Operating KPIs",
            content: "Q3 2026 ARR reached $4.2M with 91% GRR, $24,000 ACV, net burn of $180K/month, and 18 months of cash runway.",
        }],
    )
    .await;

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_founder_model",
        "financial_model_q3.pdf",
        "accounting-tax",
        None,
        &[
            SeedChunkSpec {
                chunk_id: "model_c1",
                chunk_index: 0,
                page_number: 1,
                section_title: "ARR Schedule & Margins",
                content: "Q3 2026 ARR totaled $4.8M after $1.1M in Q1 2026 ARR and $1.5M in Q2 2026 ARR, with 72% gross margin and 18% operating margin.",
            },
            SeedChunkSpec {
                chunk_id: "model_c2",
                chunk_index: 1,
                page_number: 3,
                section_title: "India Subsidiary Revenue",
                content: "FY26 subsidiary revenue for India operations totaled ₹10 crore across commercial contracts.",
            },
        ],
    )
    .await;

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_founder_safe",
        "safe_term_sheet.pdf",
        "legal",
        None,
        &[SeedChunkSpec {
            chunk_id: "safe_c1",
            chunk_index: 0,
            page_number: 1,
            section_title: "Post-Money SAFE Terms",
            content: "Financing uses a post-money SAFE with a $15M valuation cap, 20% discount rate, pro-rata rights, and an MFN clause.",
        }],
    )
    .await;

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_founder_board",
        "board_update_q3.pdf",
        "business",
        None,
        &[
            SeedChunkSpec {
                chunk_id: "board_c1",
                chunk_index: 0,
                page_number: 1,
                section_title: "Segment ARR & Cash Treasury",
                content: "Enterprise ARR reached $3.0M and SMB ARR reached $1.2M; cash balance sits at $2M across treasury accounts.",
            },
            SeedChunkSpec {
                chunk_id: "board_c2",
                chunk_index: 1,
                page_number: 2,
                section_title: "MRR Run-Rate Snapshot",
                content: "Commercial snapshot logs Q3 2026 MRR of $100K alongside annualized ARR of $1.8M.",
            },
        ],
    )
    .await;

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_founder_soc2",
        "soc2_security_report.pdf",
        "cybersecurity",
        None,
        &[SeedChunkSpec {
            chunk_id: "soc2_c1",
            chunk_index: 0,
            page_number: 1,
            section_title: "SOC 2 Type II Attestation",
            content: "Independent SOC 2 Type II audit report recorded zero critical findings following the annual penetration test.",
        }],
    )
    .await;

    seed_document_with_chunks(
        &store,
        &engine,
        "doc_founder_gaming_decoy",
        "consumer_gaming_decoy.pdf",
        "gaming",
        None,
        &[SeedChunkSpec {
            chunk_id: "gaming_c1",
            chunk_index: 0,
            page_number: 1,
            section_title: "Mobile Loot Box Economy",
            content: "Consumer gaming loot boxes drove seasonal burn, virtual currency revenue spikes, and ARR estimates in mobile RPG titles.",
        }],
    )
    .await;

    let retriever = DocumentRetriever::new(store);

    // 2. End-to-end ScenarioModeRouter check on the canonical Founder audit preset
    let preset_query = "Audit our pitch deck, financial model, and SAFE/term sheet for ARR, burn, runway, and valuation cap discrepancies. Flag any missing investor KPIs.";
    let preset_resp = router
        .handle_ask(ScenarioAskInput {
            tenant_id: TEST_TENANT,
            app_mode: "scenario",
            domain_key: Some("founder_dataroom"),
            style_key: None,
            geography: None,
            question: preset_query,
            user_id: TEST_USER,
            user_business_type: "business",
            compression_mode: Some("balanced"),
            retriever: &retriever,
            orchestrator: None,
            data_source: ScenarioDataSource::Cloud,
            detail_level: None,
            document_ids: None,
            continuation: None,
            include_superseded: false,
        })
        .await
        .expect("founder_dataroom preset ScenarioModeRouter execution");

    assert!(
        !preset_resp.is_empty_knowledge,
        "founder_dataroom preset must retrieve multi-domain chunks"
    );
    let preset_citations_joined = preset_resp.citations.join("\n");
    for expected_doc in [
        "pitch_deck_q3.pdf",
        "financial_model_q3.pdf",
        "safe_term_sheet.pdf",
    ] {
        assert!(
            preset_citations_joined.contains(expected_doc),
            "preset citations must include {expected_doc}; got: {preset_citations_joined}"
        );
    }
    assert!(
        !preset_citations_joined.contains("consumer_gaming_decoy.pdf"),
        "gaming decoy must be isolated by founder_dataroom aliases: {preset_citations_joined}"
    );
    assert!(
        !preset_resp.conflicts.is_empty(),
        "ScenarioModeRouter must surface deterministic Q3 2026 ARR conflict ($4.2M vs $4.8M)"
    );

    // 3. Alias-domain & Founder acronym/synonym IR evaluation (Recall@5, MRR, NDCG@5)
    let eval_cases: Vec<(&str, &[&str])> = vec![
        (
            preset_query,
            &[
                "pitch_deck_q3.pdf",
                "financial_model_q3.pdf",
                "safe_term_sheet.pdf",
            ],
        ),
        ("What is our GRR and ACV?", &["pitch_deck_q3.pdf"]),
        (
            "What is the monthly net burn and cash runway?",
            &["pitch_deck_q3.pdf"],
        ),
        (
            "What is the SAFE valuation cap and MFN clause?",
            &["safe_term_sheet.pdf"],
        ),
        (
            "Summarize SOC 2 security findings",
            &["soc2_security_report.pdf"],
        ),
    ];

    let mut sum_recall = 0.0;
    let mut sum_mrr = 0.0;
    let mut sum_ndcg = 0.0;

    for (q, expected_docs) in &eval_cases {
        let resp = router
            .handle_ask(ScenarioAskInput {
                tenant_id: TEST_TENANT,
                app_mode: "scenario",
                domain_key: Some("founder_dataroom"),
                style_key: None,
                geography: None,
                question: q,
                user_id: TEST_USER,
                user_business_type: "business",
                compression_mode: Some("balanced"),
                retriever: &retriever,
                orchestrator: None,
                data_source: ScenarioDataSource::Cloud,
                detail_level: None,
                document_ids: None,
                continuation: None,
                include_superseded: false,
            })
            .await
            .expect("founder_dataroom eval query");

        let mut ranked_docs: Vec<String> = Vec::new();
        for item in &resp.evidence_items {
            assert!(
                !item.filename.contains("consumer_gaming_decoy.pdf"),
                "gaming decoy leaked into query '{q}': {}",
                item.filename
            );
            if !ranked_docs.contains(&item.filename) {
                ranked_docs.push(item.filename.clone());
            }
        }
        let gold: HashSet<&str> = expected_docs.iter().copied().collect();
        let (r5, mrr, ndcg5) = compute_ir_metrics(&ranked_docs, &gold, TOP_K);
        sum_recall += r5;
        sum_mrr += mrr;
        sum_ndcg += ndcg5;
    }

    let n_eval = eval_cases.len() as f64;
    let recall_at_5 = sum_recall / n_eval;
    let mrr = sum_mrr / n_eval;
    let ndcg_at_5 = sum_ndcg / n_eval;
    println!(
        "[Slice 7] Founder Retrieval ({} queries): Recall@5={recall_at_5:.4}, MRR={mrr:.4}, NDCG@5={ndcg_at_5:.4}",
        eval_cases.len()
    );
    assert!(
        recall_at_5 >= 0.80,
        "Expected Slice 7 Recall@5 >= 0.80, got {recall_at_5:.4}"
    );
    assert!(mrr >= 0.65, "Expected Slice 7 MRR >= 0.65, got {mrr:.4}");

    // 4. Conflict & Reconciliation Precision/Recall (3 TP, 5 TN)
    let tp_results = [
        has_evidence_conflict_pair("Q3 2026 ARR was $4.2M", "Q3 2026 ARR was $4.8M"),
        has_evidence_conflict_pair(
            "FY26 subsidiary revenue was ₹10 crore",
            "FY26 subsidiary revenue was ₹1,200 lakh",
        ),
        has_arr_mrr_mismatch_pair(
            "Q3 2026 ARR was $1.8M",
            "Q3 2026 MRR was $100K",
            &founder_domain,
        ),
    ];
    let tn_results = [
        has_evidence_conflict_triple(&[
            "Cash balance was $2M",
            "Cash balance was $2,000K",
            "Cash balance was $2,000,000",
        ]),
        has_evidence_conflict_pair("Q1 2026 ARR was $1.1M", "Q2 2026 ARR was $1.5M"),
        has_evidence_conflict_pair("Gross margin was 72%", "Operating margin was 18%"),
        has_evidence_conflict_pair("Enterprise ARR was $3.0M", "SMB ARR was $1.2M"),
        has_evidence_conflict_pair("FY26 ARR was $4.2M", "2026 ARR was $4.2M"),
    ];

    // Also exercise detect_scenario_conflicts directly on pipeline RagChunks
    let direct_conflicts = detect_scenario_conflicts(
        &[
            make_pipeline_chunk("pitch_deck_q3.pdf", "software", "Q3 2026 ARR was $4.2M."),
            make_pipeline_chunk(
                "financial_model_q3.pdf",
                "accounting-tax",
                "Q3 2026 ARR was $4.8M.",
            ),
        ],
        None,
    );
    assert_eq!(
        direct_conflicts.len(),
        1,
        "detect_scenario_conflicts must flag Q3 2026 ARR mismatch"
    );

    let tp = tp_results.iter().filter(|&&v| v).count();
    let fn_count = tp_results.len() - tp;
    let fp = tn_results.iter().filter(|&&v| v).count();
    let tn = tn_results.len() - fp;
    let precision = if tp + fp == 0 {
        0.0
    } else {
        (tp as f64) / ((tp + fp) as f64)
    };
    let conflict_recall = if tp + fn_count == 0 {
        0.0
    } else {
        (tp as f64) / ((tp + fn_count) as f64)
    };
    println!(
        "[Slice 7] Conflict TP={tp}, FP={fp}, TN={tn}, FN={fn_count}, Precision={precision:.4}, Recall={conflict_recall:.4}"
    );
    assert_eq!(precision, 1.0, "Expected Conflict Precision == 1.0");
    assert_eq!(conflict_recall, 1.0, "Expected Conflict Recall == 1.0");

    // 5. Abstention FPR check via ScenarioModeRouter
    let abstention_resp = router
        .handle_ask(ScenarioAskInput {
            tenant_id: TEST_TENANT,
            app_mode: "scenario",
            domain_key: Some("founder_dataroom"),
            style_key: None,
            geography: None,
            question: "What is the sourdough starter hydration schedule?",
            user_id: TEST_USER,
            user_business_type: "business",
            compression_mode: Some("balanced"),
            retriever: &retriever,
            orchestrator: None,
            data_source: ScenarioDataSource::Cloud,
            detail_level: None,
            document_ids: None,
            continuation: None,
            include_superseded: false,
        })
        .await
        .expect("founder_dataroom abstention query");

    let abstention_fp =
        usize::from(!abstention_resp.is_empty_knowledge || !abstention_resp.citations.is_empty());
    let abstention_fpr = abstention_fp as f64;
    println!("[Slice 7] Founder Abstention FPR={abstention_fpr:.4}");
    assert!(
        abstention_resp.is_empty_knowledge,
        "Unrelated culinary query must trigger empty knowledge abstention"
    );
    assert!(
        abstention_resp.citations.is_empty(),
        "Abstention response must emit zero citations"
    );
    assert_eq!(
        abstention_fpr, 0.0,
        "Expected Founder Abstention FPR == 0.0"
    );
}
