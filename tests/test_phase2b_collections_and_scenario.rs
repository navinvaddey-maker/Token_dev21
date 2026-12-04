//! Integration tests for Phase 2B: RAG collections, bitemporal document metadata,
//! flagship persona scenario packs (`founder_dataroom`, `policy_legislative`),
//! `collection_id` scoping, and multi-turn `PromptStateLedger` in `/api/scenario/ask`.

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use dashmap::DashMap;
use sqlx::sqlite::SqlitePoolOptions;
use std::sync::Arc;
use tokio::sync::{Mutex, Semaphore};
use tower::util::ServiceExt;

use learning_engine::TenantLearningPool;
use token_compress_engine::npae::aggressive::config::{ConfigHandle, ConfigLoader};
use token_compress_engine::npae::ory::OryEngine;
use token_compress_engine::pipeline::orchestrator::PipelineOrchestrator;
use token_compress_engine::rag::types::{
    ChunkMetadata, DocumentStatus, RagChunk, RagDocument, DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MODEL_VERSION,
};
use token_compress_engine::AppState;

async fn setup_test_router() -> Result<(axum::Router, AppState, sqlx::SqlitePool), String> {
    let pool = SqlitePoolOptions::new()
        .max_connections(4)
        .connect("sqlite::memory:")
        .await
        .map_err(|e| e.to_string())?;
    sqlx::migrate!("./migrations")
        .run(&pool)
        .await
        .map_err(|e| e.to_string())?;

    let config = ConfigLoader::load("config/unified.json").map_err(|e| e.to_string())?;
    let npae_config = Arc::new(ConfigHandle::new(config));
    let ory_engine = Arc::new(Mutex::new(OryEngine::new()));
    let schema_priors = Arc::new(DashMap::new());
    let pipeline = Arc::new(PipelineOrchestrator::build_with_pool(
        schema_priors,
        npae_config.clone(),
        ory_engine.clone(),
        Some(pool.clone()),
    ));
    let embedding_engine = Arc::new(token_compress_engine::rag::embeddings::EmbeddingEngine::new());
    let domain_registry = Arc::new(
        token_compress_engine::scenario::ScenarioDomainRegistry::load_from_file(
            "config/scenario/domains.json",
        )?,
    );
    let style_registry = Arc::new(
        token_compress_engine::scenario::ScenarioStyleRegistry::load_from_file(
            "config/scenario/styles.json",
            "prompts/styles",
        )?,
    );
    let egress_guard = Arc::new(
        token_compress_engine::scenario::ScenarioEgressGuard::load_from_file(
            "config/scenario/egress.json",
        )?,
    );
    let scenario_router = Arc::new(token_compress_engine::scenario::ScenarioModeRouter::new(
        domain_registry,
        style_registry,
        egress_guard,
        "prompts/styles".to_string(),
    ));

    std::env::set_var(
        "JWT_SECRET",
        "test_phase2b_collections_secret_key_32_bytes_min",
    );

    let state = AppState {
        pool: pool.clone(),
        learning_pool: Arc::new(TenantLearningPool::new(pool.clone(), 64)),
        pipeline,
        npae_config,
        ory_engine,
        rag_store: Arc::new(token_compress_engine::rag::store::RagStore::new(
            pool.clone(),
        )),
        sessions: Arc::new(DashMap::new()),
        prompt_ledgers: Arc::new(DashMap::new()),
        embedding_engine,
        scenario_router,
        pdf_ingest_sem: Arc::new(Semaphore::new(4)),
        aggressive_sem: Arc::new(Semaphore::new(16)),
        compress_sem: Arc::new(Semaphore::new(16)),
    };

    let router = token_compress_engine::api::router(state.clone());
    Ok((router, state, pool))
}

async fn seed_user(
    pool: &sqlx::SqlitePool,
    username: &str,
    tenant_id: &str,
) -> Result<(String, String), String> {
    let user_id = uuid::Uuid::new_v4().to_string();
    let pw_hash = bcrypt::hash("Phase2bPass123!", 4).map_err(|e| e.to_string())?;
    token_compress_engine::data::Repository::create_user_scoped(
        pool,
        &user_id,
        username,
        &pw_hash,
        &format!("{username}@example.com"),
        "business",
        "user",
        tenant_id,
    )
    .await
    .map_err(|e| e.to_string())?;
    let jwt = token_compress_engine::domain::create_jwt_for_user(&user_id, tenant_id, "user")
        .map_err(|e| e.to_string())?;
    Ok((user_id, jwt))
}

async fn json_request(
    router: &axum::Router,
    method: &str,
    uri: &str,
    jwt: &str,
    body: Option<serde_json::Value>,
) -> Result<(StatusCode, serde_json::Value), String> {
    let builder = Request::builder()
        .method(method)
        .uri(uri)
        .header("authorization", format!("Bearer {jwt}"))
        .header("content-type", "application/json");
    let req_body = match body {
        Some(v) => Body::from(serde_json::to_vec(&v).map_err(|e| e.to_string())?),
        None => Body::empty(),
    };
    let req = builder.body(req_body).map_err(|e| e.to_string())?;
    let resp = router
        .clone()
        .oneshot(req)
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .map_err(|e| e.to_string())?;
    let val = if bytes.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::from_slice(&bytes).map_err(|e| e.to_string())?
    };
    Ok((status, val))
}

#[tokio::test]
async fn test_http_collections_metadata_and_scenario_ledger_end_to_end() -> Result<(), String> {
    let (router, state, pool) = setup_test_router().await?;
    let (user_a, jwt_a) = seed_user(&pool, "founder_a", "tenant_a").await?;
    let (user_b, jwt_b) = seed_user(&pool, "founder_b", "tenant_b").await?;

    // 1. Create empty collection and primary data room collection
    let (status, empty_col) = json_request(
        &router,
        "POST",
        "/api/rag/collections",
        &jwt_a,
        Some(serde_json::json!({ "name": "Empty Room", "default_domain": "founder_dataroom" })),
    )
    .await?;
    assert_eq!(status, StatusCode::CREATED);
    let empty_col_id = empty_col["id"]
        .as_str()
        .ok_or_else(|| "missing empty_col id".to_string())?
        .to_string();

    let (status, room_col) = json_request(
        &router,
        "POST",
        "/api/rag/collections",
        &jwt_a,
        Some(serde_json::json!({ "name": "Series A Room", "default_domain": "founder_dataroom" })),
    )
    .await?;
    assert_eq!(status, StatusCode::CREATED);
    let room_col_id = room_col["id"]
        .as_str()
        .ok_or_else(|| "missing room_col id".to_string())?
        .to_string();

    // Tenant B cannot see Tenant A's collections
    let (status, list_b) =
        json_request(&router, "GET", "/api/rag/collections", &jwt_b, None).await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        list_b.as_array().map_or(99, Vec::len),
        0,
        "tenant_b must see zero tenant_a collections"
    );

    // 2. Seed two documents for user_a in tenant_a (only one assigned to Series A Room)
    let now = chrono::Utc::now();
    for (doc_id, fname, domain, text) in [
        (
            "doc_in_room",
            "series_a_kpi_memo.pdf",
            "business",
            "Q4 ARR is $3.6M with monthly burn of $150k and 24 months runway.",
        ),
        (
            "doc_outside",
            "old_draft_memo.pdf",
            "business",
            "Legacy ARR is $900k with monthly burn of $220k and 6 months runway.",
        ),
    ] {
        state
            .rag_store
            .insert_document_with_tenant(
                &RagDocument {
                    id: doc_id.to_string(),
                    user_id: user_a.clone(),
                    filename: fname.to_string(),
                    domain: Some(domain.to_string()),
                    content_hash: format!("hash_{doc_id}"),
                    page_count: Some(1),
                    chunk_count: Some(1),
                    status: DocumentStatus::Ready,
                    created_at: now,
                    updated_at: now,
                    collection_id: None,
                    effective_date: None,
                    version_label: None,
                    supersedes_document_id: None,
                },
                "tenant_a",
            )
            .await
            .map_err(|e| e.to_string())?;
        let emb = state.embedding_engine.embed(text);
        state
            .rag_store
            .insert_chunks(&[RagChunk {
                id: format!("chunk_{doc_id}"),
                document_id: doc_id.to_string(),
                chunk_index: 0,
                content: text.to_string(),
                embedding: Some(emb),
                metadata: Some(ChunkMetadata {
                    page_number: Some(1),
                    section_title: Some("Metrics".to_string()),
                    char_offset_start: Some(0),
                    char_offset_end: Some(text.len()),
                    source_reliability: None,
                    verification_status: None,
                }),
                token_count: Some(14),
                created_at: now,
                embedding_model: DEFAULT_EMBEDDING_MODEL.to_string(),
                model_version: DEFAULT_MODEL_VERSION.to_string(),
            }])
            .await
            .map_err(|e| e.to_string())?;
    }

    // Reject invalid effective_date via PATCH metadata
    let (bad_status, _) = json_request(
        &router,
        "PATCH",
        "/api/rag/documents/doc_in_room/metadata",
        &jwt_a,
        Some(serde_json::json!({ "effective_date": "not-a-date" })),
    )
    .await?;
    assert_eq!(bad_status, StatusCode::BAD_REQUEST);

    // Assign doc_in_room to room_col_id with bitemporal metadata
    let (patch_status, patched) = json_request(
        &router,
        "PATCH",
        "/api/rag/documents/doc_in_room/metadata",
        &jwt_a,
        Some(serde_json::json!({
            "collection_id": room_col_id,
            "effective_date": "2026-08-15",
            "version_label": "v2-audited",
            "supersedes_document_id": "doc_outside"
        })),
    )
    .await?;
    assert_eq!(patch_status, StatusCode::OK);
    assert_eq!(
        patched["document"]["effective_date"].as_str(),
        Some("2026-08-15")
    );
    assert_eq!(
        patched["document"]["version_label"].as_str(),
        Some("v2-audited")
    );

    // Seed a document owned by tenant_b and verify cross-tenant supersedes_document_id is rejected (404)
    state
        .rag_store
        .insert_document_with_tenant(
            &RagDocument {
                id: "doc_tenant_b".to_string(),
                user_id: user_b.clone(),
                filename: "secret_b.pdf".to_string(),
                domain: Some("business".to_string()),
                content_hash: "hash_doc_tenant_b".to_string(),
                page_count: Some(1),
                chunk_count: Some(1),
                status: DocumentStatus::Ready,
                created_at: now,
                updated_at: now,
                collection_id: None,
                effective_date: None,
                version_label: None,
                supersedes_document_id: None,
            },
            "tenant_b",
        )
        .await
        .map_err(|e| e.to_string())?;
    let (x_sup_status, _) = json_request(
        &router,
        "PATCH",
        "/api/rag/documents/doc_in_room/metadata",
        &jwt_a,
        Some(serde_json::json!({ "supersedes_document_id": "doc_tenant_b" })),
    )
    .await?;
    assert_eq!(x_sup_status, StatusCode::NOT_FOUND);

    // 3. Query /api/scenario/ask against the EMPTY collection -> must return empty knowledge cleanly!
    let (status, empty_resp) = json_request(
        &router,
        "POST",
        "/api/scenario/ask",
        &jwt_a,
        Some(serde_json::json!({
            "app_mode": "scenario",
            "domain": "founder_dataroom",
            "question": "What is our ARR and monthly burn?",
            "data_source": "cloud",
            "collection_id": empty_col_id
        })),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(empty_resp["is_empty_knowledge"].as_bool(), Some(true));

    // 4. Turn 1 against room_col_id -> retrieves only doc_in_room, returns ledger_id + continuation_turn = 1
    let (status, turn1_resp) = json_request(
        &router,
        "POST",
        "/api/scenario/ask",
        &jwt_a,
        Some(serde_json::json!({
            "app_mode": "scenario",
            "domain": "founder_dataroom",
            "question": "Summarize our ARR, burn, and runway; must include 24 months runway check.",
            "data_source": "cloud",
            "collection_id": room_col_id
        })),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(turn1_resp["is_empty_knowledge"].as_bool(), Some(false));
    assert_eq!(turn1_resp["continuation_turn"].as_u64(), Some(1));
    let ledger_id = turn1_resp["ledger_id"]
        .as_str()
        .ok_or_else(|| "missing ledger_id on Turn 1".to_string())?
        .to_string();
    let out1 = turn1_resp["output_text"]
        .as_str()
        .ok_or_else(|| "missing output_text".to_string())?;
    assert!(out1.contains("$3.6M"));
    assert!(!out1.contains("$900k"));
    assert!(out1.contains("KPI Matrix [F#]"));

    // 5. Turn 2 with parent_id = ledger_id -> increments continuation_turn = 2 & includes prior context
    let (status, turn2_resp) = json_request(
        &router,
        "POST",
        "/api/scenario/ask",
        &jwt_a,
        Some(serde_json::json!({
            "app_mode": "scenario",
            "domain": "founder_dataroom",
            "question": "What is the monthly burn and runway sensitivity?",
            "data_source": "cloud",
            "collection_id": room_col_id,
            "parent_id": ledger_id
        })),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(turn2_resp["ledger_id"].as_str(), Some(ledger_id.as_str()));
    assert_eq!(turn2_resp["continuation_turn"].as_u64(), Some(2));
    let out2 = turn2_resp["output_text"]
        .as_str()
        .ok_or_else(|| "missing out2".to_string())?;
    assert!(out2.contains("PRIOR CONVERSATION CONTEXT (TURN 1 -> TURN 2)"));

    // 5b. Turn 2+ follow-up that yields empty knowledge preserves healthy Turn 2 ledger unchanged
    let (status, empty_followup_resp) = json_request(
        &router,
        "POST",
        "/api/scenario/ask",
        &jwt_a,
        Some(serde_json::json!({
            "app_mode": "scenario",
            "domain": "founder_dataroom",
            "question": "Check empty collection follow-up",
            "data_source": "cloud",
            "collection_id": empty_col_id,
            "parent_id": ledger_id
        })),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        empty_followup_resp["is_empty_knowledge"].as_bool(),
        Some(true)
    );
    assert_eq!(
        empty_followup_resp["ledger_id"].as_str(),
        Some(ledger_id.as_str())
    );
    assert_eq!(empty_followup_resp["continuation_turn"].as_u64(), Some(2));
    let persisted_after_empty = token_compress_engine::data::ledgers::fetch_prompt_ledger_scoped(
        &pool, "tenant_a", &user_a, &ledger_id,
    )
    .await
    .map_err(|e| e.to_string())?
    .ok_or_else(|| "missing ledger after empty follow-up".to_string())?;
    let parsed_ledger: token_compress_engine::npae::continuation::PromptStateLedger =
        serde_json::from_str(&persisted_after_empty.0).map_err(|e| e.to_string())?;
    assert_eq!(parsed_ledger.turn_count, 2);
    assert_eq!(
        parsed_ledger.objective,
        "What is the monthly burn and runway sensitivity?"
    );
    assert!(!parsed_ledger.objective.contains(" | "));
    assert!(!parsed_ledger
        .objective
        .contains("Check empty collection follow-up"));

    // 5b-ii. Turn 3 follow-up stores only Turn 3 objective (zero Turn 1 | Turn 2 | Turn 3 snowballing)
    let (status, turn3_resp) = json_request(
        &router,
        "POST",
        "/api/scenario/ask",
        &jwt_a,
        Some(serde_json::json!({
            "app_mode": "scenario",
            "domain": "founder_dataroom",
            "question": "Check NRR retention and ARR growth drivers.",
            "data_source": "cloud",
            "collection_id": room_col_id,
            "parent_id": ledger_id
        })),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(turn3_resp["continuation_turn"].as_u64(), Some(3));
    let out3 = turn3_resp["output_text"]
        .as_str()
        .ok_or_else(|| "missing out3".to_string())?;
    assert!(out3.contains("PRIOR CONVERSATION CONTEXT (TURN 2 -> TURN 3)"));
    assert!(!out3.contains(" | What is the monthly burn"));
    let persisted_turn3 = token_compress_engine::data::ledgers::fetch_prompt_ledger_scoped(
        &pool, "tenant_a", &user_a, &ledger_id,
    )
    .await
    .map_err(|e| e.to_string())?
    .ok_or_else(|| "missing ledger after turn 3".to_string())?;
    let parsed_turn3: token_compress_engine::npae::continuation::PromptStateLedger =
        serde_json::from_str(&persisted_turn3.0).map_err(|e| e.to_string())?;
    assert_eq!(parsed_turn3.turn_count, 3);
    assert_eq!(
        parsed_turn3.objective,
        "Check NRR retention and ARR growth drivers."
    );
    assert!(!parsed_turn3.objective.contains(" | "));

    // 5c. Domain mismatch with parent_id starts a fresh Turn 1 ledger without cross-domain bleed
    let (status, domain_mismatch_resp) = json_request(
        &router,
        "POST",
        "/api/scenario/ask",
        &jwt_a,
        Some(serde_json::json!({
            "app_mode": "scenario",
            "domain": "policy_legislative",
            "question": "What are the statutory effective dates?",
            "data_source": "cloud",
            "parent_id": ledger_id
        })),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(domain_mismatch_resp["continuation_turn"].as_u64(), Some(1));
    assert_ne!(
        domain_mismatch_resp["ledger_id"].as_str(),
        Some(ledger_id.as_str())
    );

    // 6. Cross-tenant parent_id cannot access tenant_a's ledger (starts fresh Turn 1 for tenant_b)
    let (status, tenant_b_resp) = json_request(
        &router,
        "POST",
        "/api/scenario/ask",
        &jwt_b,
        Some(serde_json::json!({
            "app_mode": "scenario",
            "domain": "policy_legislative",
            "question": "What are the statutory effective dates?",
            "data_source": "cloud",
            "parent_id": ledger_id
        })),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(tenant_b_resp["continuation_turn"].as_u64(), Some(1));
    assert_ne!(
        tenant_b_resp["ledger_id"].as_str(),
        Some(ledger_id.as_str())
    );

    // 7. Delete collection -> succeeds and unassigns doc_in_room.collection_id -> None
    let (del_status, _) = json_request(
        &router,
        "DELETE",
        &format!("/api/rag/collections/{room_col_id}"),
        &jwt_a,
        None,
    )
    .await?;
    assert_eq!(del_status, StatusCode::OK);

    let refreshed = state
        .rag_store
        .get_document_scoped("tenant_a", &user_a, "doc_in_room")
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "doc_in_room missing after collection delete".to_string())?;
    assert_eq!(refreshed.collection_id, None);
    assert_eq!(refreshed.version_label.as_deref(), Some("v2-audited"));

    Ok(())
}
