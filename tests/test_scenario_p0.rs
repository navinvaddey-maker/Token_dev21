//! P0 regression tests for the scenario pipeline (bugs D1–D3 from
//! `scenario_functionality_analysis.md`).
//!
//! Each test was written to FAIL against the pre-fix code and pass after the fix.
//! All SQL-touching tests run against a real, migrated in-memory SQLite (rules §7: no mocks).

use std::sync::Arc;

use sqlx::sqlite::{SqlitePool, SqlitePoolOptions};
use token_compress_engine::rag::embeddings::EmbeddingEngine;
use token_compress_engine::rag::retriever::DocumentRetriever;
use token_compress_engine::rag::store::RagStore;
use token_compress_engine::rag::types::embedding_to_bytes;
use token_compress_engine::scenario::{
    ScenarioDomainRegistry, ScenarioEgressGuard, ScenarioModeRouter, ScenarioNamespaceGuard,
    ScenarioStyleRegistry,
};

const USER: &str = "user-p0";

/// Opens a single-connection in-memory pool.
///
/// `max_connections(1)` is required: every SQLite `:memory:` connection is a separate
/// database, so a multi-connection pool would see empty, unmigrated databases.
async fn memory_pool() -> SqlitePool {
    SqlitePoolOptions::new()
        .max_connections(1)
        .connect("sqlite::memory:")
        .await
        .expect("in-memory sqlite must open")
}

/// Memory pool with all repo migrations applied plus one test user (FK target for rag_documents).
async fn migrated_pool() -> SqlitePool {
    let pool = memory_pool().await;
    sqlx::migrate!("./migrations")
        .run(&pool)
        .await
        .expect("migrations must apply to a fresh db");
    sqlx::query("INSERT INTO users (id, username, password_hash, email) VALUES ($1, $1, 'x', $2)")
        .bind(USER)
        .bind(format!("{USER}@test.local"))
        .execute(&pool)
        .await
        .expect("insert test user");
    pool
}

/// Inserts one ready document with a single embedded chunk.
async fn insert_doc_with_chunk(
    pool: &SqlitePool,
    engine: &EmbeddingEngine,
    doc_id: &str,
    filename: &str,
    domain: &str,
    content: &str,
) {
    sqlx::query(
        "INSERT INTO rag_documents (id, user_id, filename, domain, content_hash, status)
         VALUES ($1, $2, $3, $4, $1, 'ready')",
    )
    .bind(doc_id)
    .bind(USER)
    .bind(filename)
    .bind(domain)
    .execute(pool)
    .await
    .expect("insert document");

    let blob = embedding_to_bytes(&engine.embed(content));
    sqlx::query(
        "INSERT INTO rag_chunks (id, document_id, chunk_index, content, embedding, metadata, token_count)
         VALUES ($1, $2, 0, $3, $4, '{\"page_number\":1}', 10)",
    )
    .bind(format!("{doc_id}-c0"))
    .bind(doc_id)
    .bind(content)
    .bind(blob)
    .execute(pool)
    .await
    .expect("insert chunk");
}

fn router() -> ScenarioModeRouter {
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

// ── D1 ────────────────────────────────────────────────────────────────────

/// D1: the relevance filter stemmed terms with a byte slice (`&term[..len-1]`), which panics
/// when the last char is multi-byte (e.g. Devanagari). Must not panic and must still match.
#[test]
fn d1_relevance_filter_handles_non_ascii_terms_without_panic() {
    let query = "संपत्ति बंटवारा";
    let chunk = "पिता की संपत्ति का बंटवारा हिंदू उत्तराधिकार अधिनियम के अनुसार होता है";
    let unrelated = "Stalking 354D Theft 379 Defamation 499";

    assert!(ScenarioNamespaceGuard::is_chunk_content_relevant(
        query, chunk
    ));
    assert!(!ScenarioNamespaceGuard::is_chunk_content_relevant(
        query, unrelated
    ));
}

// ── D2 ────────────────────────────────────────────────────────────────────

/// D2: namespace filtering ran AFTER top-k truncation, so a relevant in-namespace chunk was
/// crowded out by higher-ranked chunks from another domain → false "Not found".
#[tokio::test]
async fn d2_in_namespace_chunk_not_crowded_out_by_other_domains() {
    let pool = migrated_pool().await;
    let engine = EmbeddingEngine::new();
    let question = "Tenant eviction notice period under the rental agreement termination clause";

    // 12 out-of-namespace chunks that match the question exactly (outrank everything,
    // and exceed the internal candidate window of top_k * 2 = 10).
    for i in 0..12 {
        insert_doc_with_chunk(
            &pool,
            &engine,
            &format!("biz-{i}"),
            &format!("strategy_{i}.pdf"),
            "business_strategy",
            question,
        )
        .await;
    }
    // One in-namespace chunk: relevant, but ranked below the 12 above.
    insert_doc_with_chunk(
        &pool,
        &engine,
        "legal-1",
        "lease_act.pdf",
        "legal_docs",
        "Tenant eviction notice period under the rental agreement termination clause. \
         Section 106 of the Transfer of Property Act requires fifteen days notice.",
    )
    .await;

    let retriever = DocumentRetriever::new(RagStore::new(pool));
    let resp = router()
        .route_and_execute(
            "Scenario",
            Some("legal"),
            None,
            None,
            question,
            USER,
            "legal",
            None,
            &retriever,
            None,
        )
        .await
        .expect("scenario request must succeed");

    assert!(
        !resp.is_empty_knowledge,
        "in-namespace chunk was dropped: {}",
        resp.output_text
    );
    assert!(resp.citations.iter().any(|c| c.contains("lease_act.pdf")));
    assert!(
        resp.citations.iter().all(|c| !c.contains("strategy_")),
        "out-of-namespace chunk leaked: {:?}",
        resp.citations
    );
}

// ── D3 ────────────────────────────────────────────────────────────────────

/// D3: a retrieval/DB failure was swallowed with `unwrap_or_default()` and reported to the user
/// as "Not found in the internal knowledge base". It must surface as an error.
#[tokio::test]
async fn d3_retrieval_failure_is_an_error_not_empty_knowledge() {
    // Unmigrated db → rag tables do not exist → the store query fails.
    let retriever = DocumentRetriever::new(RagStore::new(memory_pool().await));
    let r = router();

    let scenario = r
        .route_and_execute(
            "Scenario",
            Some("legal"),
            None,
            None,
            "Tenant eviction notice period in Telangana",
            USER,
            "legal",
            None,
            &retriever,
            None,
        )
        .await;
    let err = scenario.expect_err("scenario mode must not hide a DB failure as 'not found'");
    assert!(err.contains("Retrieval Error"), "unexpected error: {err}");

    let regular = r
        .route_and_execute(
            "Regular",
            None,
            Some("balanced"),
            None,
            "Tenant eviction notice period in Telangana",
            USER,
            "legal",
            None,
            &retriever,
            None,
        )
        .await;
    let err = regular.expect_err("regular mode must not hide a DB failure as 'not found'");
    assert!(err.contains("Retrieval Error"), "unexpected error: {err}");
}

/// Guard against over-correction of D3: a healthy but empty knowledge base is still a
/// legitimate "Not found" (rules §9: no context → "I don't know"), not an error.
#[tokio::test]
async fn d3_empty_but_healthy_kb_still_returns_not_found() {
    let retriever = DocumentRetriever::new(RagStore::new(migrated_pool().await));
    let resp = router()
        .route_and_execute(
            "Scenario",
            Some("legal"),
            None,
            None,
            "Tenant eviction notice period in Telangana",
            USER,
            "legal",
            None,
            &retriever,
            None,
        )
        .await
        .expect("empty kb is not an error");
    assert!(resp.is_empty_knowledge);
    assert!(resp
        .output_text
        .contains("Not found in the internal knowledge base"));
}

// ── D5 ────────────────────────────────────────────────────────────────────

/// D5: retrieved knowledge in scenario mode must use unified `[F1]` XML fencing without
/// legacy `<evidence_chunk>` wrappers or duplicated `### Key Evidence [i]` lines inside `<content>`.
#[tokio::test]
async fn d5_retrieved_evidence_clean_markdown_no_xml_tags() {
    let pool = migrated_pool().await;
    let engine = EmbeddingEngine::new();
    let question = "How is residential rent deposit refunded under Andhra tenancy rules?";

    let chunk = "Standard deposit is 3 months under statutory rental terms.";
    insert_doc_with_chunk(
        &pool,
        &engine,
        "legal-clean",
        "tenancy_act.pdf",
        "legal_docs",
        chunk,
    )
    .await;

    let retriever = DocumentRetriever::new(RagStore::new(pool));
    let resp = router()
        .route_and_execute(
            "Scenario",
            Some("legal"),
            None,
            None,
            question,
            USER,
            "legal",
            None,
            &retriever,
            None,
        )
        .await
        .expect("scenario request must succeed");

    assert!(!resp.is_empty_knowledge);
    assert!(
        resp.output_text
            .contains("<chunk id=\"F1\" source=\"tenancy_act.pdf\""),
        "Output must format evidence using unified [F1] chunk attributes"
    );
    assert!(
        !resp.output_text.contains("### Key Evidence ["),
        "Output must NOT duplicate provenance inside <content>"
    );
    assert!(
        !resp.output_text.contains("<evidence_chunk"),
        "Output must NOT contain <evidence_chunk> XML tags"
    );
    assert!(
        !resp.output_text.contains("</evidence_chunk>"),
        "Output must NOT contain </evidence_chunk> XML tags"
    );
    assert_eq!(resp.grounding_facts.len(), 1);
    assert_eq!(resp.grounding_facts[0].id, "F1");
}

// ── D6 ────────────────────────────────────────────────────────────────────

/// Runs a Scenario query for `domain_key` against one document stored under `doc_domain`.
/// Returns the response so callers can assert on retrieval outcome.
async fn scenario_with_doc_domain(
    domain_key: &str,
    business_type: &str,
    doc_domain: &str,
    filename: &str,
    content: &str,
    question: &str,
) -> token_compress_engine::scenario::ScenarioResponse {
    let pool = migrated_pool().await;
    let engine = EmbeddingEngine::new();
    insert_doc_with_chunk(&pool, &engine, "d6-doc", filename, doc_domain, content).await;
    let retriever = DocumentRetriever::new(RagStore::new(pool));
    router()
        .route_and_execute(
            "Scenario",
            Some(domain_key),
            None,
            None,
            question,
            USER,
            business_type,
            None,
            &retriever,
            None,
        )
        .await
        .expect("scenario request must succeed")
}

/// D6: ingestion (`rag::ingest::detect_domain`) stores taxonomy values such as `legal`, but the
/// scenario namespace is `legal_docs`. The guard required the filename to contain `legal_docs`,
/// so every normally ingested legal document was dropped → false "Not found".
#[tokio::test]
async fn d6_ingested_legal_domain_is_retrievable_in_legal_scenario() {
    let question = "Tenant eviction notice period under the rental agreement termination clause";
    let resp = scenario_with_doc_domain(
        "legal",
        "legal",
        "legal", // exactly what ingest writes for a legal PDF
        "master_agreement.pdf",
        "Tenant eviction notice period under the rental agreement termination clause. \
         Section 106 requires fifteen days notice.",
        question,
    )
    .await;
    assert!(
        !resp.is_empty_knowledge,
        "ingested `legal` doc was dropped by namespace guard: {}",
        resp.output_text
    );
    assert!(resp
        .citations
        .iter()
        .any(|c| c.contains("master_agreement.pdf")));
}

/// D6 (finance): `financial_records` does not even share a prefix with `finance`, so the guard's
/// prefix rule can never match; an explicit alias is required.
#[tokio::test]
async fn d6_ingested_finance_domain_is_retrievable_in_finance_scenario() {
    let question = "Quarterly ledger reconciliation audit trail for invoice receipts";
    let resp = scenario_with_doc_domain(
        "finance",
        "finance",
        "finance", // exactly what ingest writes for a finance PDF
        "q3_ledger.pdf",
        "Quarterly ledger reconciliation audit trail for invoice receipts is maintained by treasury.",
        question,
    )
    .await;
    assert!(
        !resp.is_empty_knowledge,
        "ingested `finance` doc was dropped by namespace guard: {}",
        resp.output_text
    );
}

/// D6 isolation guard: aliasing must not weaken domain isolation. A `legal`-domain document
/// must never be served to a Finance scenario.
#[tokio::test]
async fn d6_alias_does_not_leak_legal_doc_into_finance_scenario() {
    let question = "Tenant eviction notice period under the rental agreement termination clause";
    let resp = scenario_with_doc_domain(
        "finance",
        "finance",
        "legal",
        "master_agreement.pdf",
        "Tenant eviction notice period under the rental agreement termination clause.",
        question,
    )
    .await;
    assert!(
        resp.is_empty_knowledge,
        "legal doc leaked into finance scenario: {:?}",
        resp.citations
    );
}

// ── D7 ────────────────────────────────────────────────────────────────────

/// D7: Scenario output must be a single-pass, deduplicated, structured prompt contract
/// with unified `[F1]` evidence fencing, executed-only tool findings, and deterministic model tiering.
#[tokio::test]
async fn d7_scenario_prompt_contract_has_actionable_prompt_structure() {
    let question =
        "Tenant eviction notice period under the rental agreement termination clause in Telangana";
    let resp = scenario_with_doc_domain(
        "legal",
        "legal",
        "legal_docs",
        "tenancy_act.pdf",
        "Section 106 of the Transfer of Property Act requires fifteen days notice for tenancy termination.",
        question,
    )
    .await;

    assert!(!resp.is_empty_knowledge);
    let out = &resp.output_text;

    // Must contain demarcated API-ready blocks
    assert!(
        out.contains("=== SYSTEM PROMPT ==="),
        "Missing system prompt block header"
    );
    assert!(
        out.contains("=== USER PROMPT ==="),
        "Missing user prompt block header"
    );

    // Must contain sequential, deduplicated prompt contract sections
    assert!(
        out.contains("# 1. SYSTEM DIRECTIVE & SPECIALIZED ROLE"),
        "Missing role directive section"
    );
    assert!(
        out.contains("# 2. OPERATIONAL CONSTRAINTS & GAP WARNINGS"),
        "Missing constraints & gap section"
    );
    assert!(
        out.contains("# 3. TARGET RESPONSE SCHEMA CONTRACT"),
        "Missing target schema section"
    );
    assert!(
        !out.contains("EXECUTED TOOL FINDINGS"),
        "Executed tool findings must be separated out of output_text"
    );
    assert!(
        !out.contains("RECOMMENDED EXECUTION MODEL"),
        "Recommended execution model must be separated out of output_text"
    );
    assert!(
        !out.contains("Model Tier:"),
        "Model Tier telemetry must be separated out of output_text"
    );
    assert!(
        !out.contains("Complexity:"),
        "Complexity telemetry line must be removed from output_text"
    );
    assert!(
        !out.contains("DISCLAIMER:"),
        "Compliance disclaimer must be separated out of output_text"
    );
    assert!(
        !resp.executed_tools.is_empty(),
        "ScenarioResponse.executed_tools must carry executed tool metadata"
    );
    assert!(
        resp.recommended_model_tier
            .as_deref()
            .is_some_and(|t| t.contains("Tier")),
        "ScenarioResponse.recommended_model_tier must be populated"
    );
    assert!(
        resp.model_tier_rationale.is_some(),
        "ScenarioResponse.model_tier_rationale must be populated"
    );
    assert!(
        resp.disclaimer
            .as_deref()
            .is_some_and(|d| d.contains("DISCLAIMER:")),
        "ScenarioResponse.disclaimer must be populated"
    );
    assert!(
        out.contains("# USER SCENARIO OBJECTIVE"),
        "Missing user scenario objective section"
    );
    assert!(
        out.contains("# VERIFIED GROUNDING EVIDENCE"),
        "Missing grounded evidence section"
    );
    assert!(
        out.contains("<chunk id=\"F1\" source=\"tenancy_act.pdf\""),
        "Missing unified F1 evidence chunk"
    );
    assert!(
        !out.contains("<metadata_gaps>"),
        "Duplicate metadata_gaps block must be eliminated"
    );
    assert!(
        !out.contains("not executed"),
        "Unexecuted tool noise must be eliminated"
    );
}
