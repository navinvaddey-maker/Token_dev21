pub mod expertise;
pub mod intent_rule;
pub mod signal;
pub mod similarity;

use crate::rag::embeddings::EmbeddingEngine;
use expertise::detect_expertise_from_query;
use intent_rule::{hash_margin_allows, resolve_prompt_rules};
use signal::{ScenarioRow, ScenarioSignal};
use similarity::{
    compute_confidence_from_rankings, deserialize_vector_blob, select_top_k_archetypes,
};
use sqlx::SqlitePool;

use once_cell::sync::Lazy;
use std::sync::RwLock;

/// In-memory cache of seeded `scenario_index` archetypes to avoid querying SQLite on every request.
static ARCHETYPE_CACHE: Lazy<RwLock<Option<Vec<ScenarioRow>>>> = Lazy::new(|| RwLock::new(None));

/// Number of archetypes to rank during top-k selection.
const ARCHETYPE_TOP_K: usize = 3;

/// Minimum confidence below which the classifier returns None,
/// deferring entirely to PredictiveCoding in Stage 2.
const MIN_CONFIDENCE_THRESHOLD: f32 = 0.60;

/// The ScenarioClassifier runs inside the Domain Layer, before the PipelineOrchestrator.
pub struct ScenarioClassifier<'a> {
    pool: &'a SqlitePool,
    engine: &'a EmbeddingEngine,
}

impl<'a> ScenarioClassifier<'a> {
    pub fn new(pool: &'a SqlitePool, engine: &'a EmbeddingEngine) -> Self {
        Self { pool, engine }
    }

    /// Classifies a raw user query into a typed ScenarioSignal.
    pub async fn classify_query_into_scenario(&self, raw_query: &str) -> Option<ScenarioSignal> {
        if let Some(verdict) = resolve_prompt_rules(raw_query) {
            let detected_expertise = detect_expertise_from_query(raw_query).to_string();
            return Some(ScenarioSignal {
                domain: verdict.pipeline_domain().to_string(),
                task_type: verdict.task_type().to_string(),
                expertise: detected_expertise,
                intent_class: verdict.intent_class().to_string(),
                confidence: 0.95,
                secondary_domain: verdict.secondary_domain().map(|s| s.to_string()),
                primary_role: Some(verdict.primary_role.to_string()),
                rule_locked: true,
                legal_as_constraint: verdict.legal_as_constraint,
            });
        }

        // Step 1: Vectorize the raw query on a worker thread to avoid blocking Tokio.
        // ARCH: §6 Rust Rules & Workstream 3 — CPU-bound embedding computation offloaded to spawn_blocking.
        let engine = *self.engine;
        let q = raw_query.to_string();
        let query_vec = tokio::task::spawn_blocking(move || engine.embed(&q))
            .await
            .ok()?;

        // Step 2: Load all seeded archetypes from the scenario_index table.
        let rows = self
            .load_seeded_archetype_rows()
            .await
            .map_err(|e| {
                tracing::warn!("ScenarioClassifier: failed to load archetypes: {}", e);
            })
            .ok()?;

        if rows.is_empty() {
            tracing::warn!("ScenarioClassifier: scenario_index is empty — returning None");
            return None;
        }

        // Step 3: Build candidate list for top-k comparison.
        let candidates: Vec<(Vec<f32>, String, String, String, String)> = rows
            .iter()
            .filter(|row| !row.vector_blob.is_empty())
            .map(|row| {
                (
                    deserialize_vector_blob(&row.vector_blob),
                    row.domain.clone(),
                    row.task_type.clone(),
                    row.expertise.clone(),
                    row.intent_class.clone(),
                )
            })
            .collect();

        // Step 4: Rank archetypes by cosine similarity to the query vector.
        let ranked = select_top_k_archetypes(&query_vec, &candidates, ARCHETYPE_TOP_K);

        if ranked.is_empty() {
            return None;
        }

        // Step 5: Compute weighted confidence from top-k scores.
        let confidence = compute_confidence_from_rankings(&ranked);
        let second = ranked.get(1).map(|r| r.score);

        if !hash_margin_allows(ranked[0].score, second, MIN_CONFIDENCE_THRESHOLD)
            || confidence < MIN_CONFIDENCE_THRESHOLD
        {
            tracing::debug!(
                "ScenarioClassifier: abstaining (confidence {:.2}, top {:.2}, second {:?})",
                confidence,
                ranked[0].score,
                second
            );
            return None;
        }

        // Step 6: Take the top-ranked archetype as the base signal.
        let best = &ranked[0];

        // Step 7: Override expertise using the rule-based detector.
        let detected_expertise = detect_expertise_from_query(raw_query).to_string();

        Some(ScenarioSignal {
            domain: best.domain.clone(),
            task_type: best.task_type.clone(),
            expertise: detected_expertise,
            intent_class: best.intent_class.clone(),
            confidence,
            secondary_domain: None,
            primary_role: None,
            rule_locked: false,
            legal_as_constraint: false,
        })
    }

    /// Seeds the `scenario_index` table by embedding all unseeded or model/version-mismatched
    /// archetype example queries on blocking worker threads.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail or if the `spawn_blocking` embedding task fails.
    ///
    /// # Panics
    /// Never.
    pub async fn seed_archetype_vectors_on_startup(
        &self,
    ) -> Result<(), Box<dyn std::error::Error>> {
        // FIX: H-2 — Use active model name/version from EmbeddingEngine instead of hardcoded MiniLM constants.
        let active_model = self.engine.active_model_name();
        let active_version = self.engine.active_model_version();

        let unseeded_rows = sqlx::query_as::<_, (i64, String)>(
            "SELECT id, example_query FROM scenario_index
             WHERE length(vector_blob) = 0 OR embedding_model != $1 OR model_version != $2",
        )
        .bind(active_model)
        .bind(active_version)
        .fetch_all(self.pool)
        .await?;

        let count = unseeded_rows.len();
        for (id, example_query) in unseeded_rows {
            // ARCH: §6 Async Rules — Offload CPU-bound embedding inference to spawn_blocking.
            let engine = *self.engine;
            let query_owned = example_query;
            let vector = tokio::task::spawn_blocking(move || engine.embed(&query_owned)).await?;
            let blob = crate::rag::types::embedding_to_bytes(&vector);
            sqlx::query(
                "UPDATE scenario_index SET vector_blob = ?1, embedding_model = ?2, model_version = ?3 WHERE id = ?4",
            )
            .bind(blob)
            .bind(active_model)
            .bind(active_version)
            .bind(id)
            .execute(self.pool)
            .await?;
        }

        if count > 0 {
            tracing::info!(
                model = active_model,
                version = active_version,
                "ScenarioClassifier: seeded/updated {} archetype vectors",
                count
            );
        }
        // Invalidate cache so next lookup loads fresh vectors
        if let Ok(mut guard) = ARCHETYPE_CACHE.write() {
            *guard = None;
        }
        Ok(())
    }

    async fn load_seeded_archetype_rows(&self) -> Result<Vec<ScenarioRow>, sqlx::Error> {
        if let Ok(guard) = ARCHETYPE_CACHE.read() {
            if let Some(ref cached) = *guard {
                return Ok(cached.clone());
            }
        }

        let active_model = self.engine.active_model_name();
        let active_version = self.engine.active_model_version();
        let rows = sqlx::query_as::<_, (String, String, String, String, String, Vec<u8>)>(
            "SELECT label, domain, task_type, expertise, intent_class, vector_blob
             FROM scenario_index
             WHERE length(vector_blob) > 0 AND embedding_model = $1 AND model_version = $2",
        )
        .bind(active_model)
        .bind(active_version)
        .fetch_all(self.pool)
        .await?;

        let mapped: Vec<ScenarioRow> = rows
            .into_iter()
            .map(
                |(label, domain, task_type, expertise, intent_class, vector_blob)| ScenarioRow {
                    label,
                    domain,
                    task_type,
                    expertise,
                    intent_class,
                    vector_blob,
                },
            )
            .collect();

        if let Ok(mut guard) = ARCHETYPE_CACHE.write() {
            *guard = Some(mapped.clone());
        }

        Ok(mapped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sqlx::sqlite::SqlitePoolOptions;

    #[tokio::test]
    async fn seed_and_load_archetypes_use_active_engine_model_and_version() {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .expect("connect sqlite");
        sqlx::migrate!("./migrations")
            .run(&pool)
            .await
            .expect("run migrations");

        // Force stale/mismatched model metadata on existing seeded rows so startup seeding re-embeds them.
        sqlx::query(
            "UPDATE scenario_index SET embedding_model = 'stale-model', model_version = '0.0'",
        )
        .execute(&pool)
        .await
        .expect("mark stale");

        let engine = EmbeddingEngine::new();
        let classifier = ScenarioClassifier::new(&pool, &engine);
        classifier
            .seed_archetype_vectors_on_startup()
            .await
            .expect("seed archetypes");

        let rows = classifier
            .load_seeded_archetype_rows()
            .await
            .expect("load seeded archetypes");
        assert!(!rows.is_empty());

        let mismatched_count: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM scenario_index WHERE embedding_model != ?1 OR model_version != ?2 OR length(vector_blob) = 0",
        )
        .bind(engine.active_model_name())
        .bind(engine.active_model_version())
        .fetch_one(&pool)
        .await
        .expect("check model parity");
        assert_eq!(mismatched_count, 0);
    }
}
