//! Tenant- and user-scoped document lifecycle filtering for superseded RAG versions.
//!
//! // ARCH: ARCHITECTURE.md §3.2, §7 — Prevents stale superseded `rag_documents` versions from
//! // polluting retrieval results while enforcing allowlist-checked SQL aliases and `(tenant_id, user_id)` isolation.

use std::collections::HashSet;

use sqlx::SqlitePool;

/// Allowlisted SQL table aliases permitted in [`DocumentLifecycleFilter::active_only_sql_clause`].
const ALLOWED_DOC_ALIASES: &[&str] = &["d", "rag_documents"];

/// Maximum bound `document_id` parameters per SQLite `IN (...)` batch.
const MAX_ID_BATCH_SIZE: usize = 500;

/// Stateless helper enforcing active-only (non-superseded) document lifecycle filtering.
///
/// // ARCH: ARCHITECTURE.md §3.2 — Complements migration `0019` (`supersedes_document_id`) so
/// // older versions superseded by another `ready` document in the same `(tenant_id, user_id)` scope
/// // are excluded from active retrieval.
#[derive(Debug, Clone, Copy, Default)]
pub struct DocumentLifecycleFilter;

impl DocumentLifecycleFilter {
    /// Returns a validated SQL `NOT EXISTS (...)` predicate filtering out documents superseded by a
    /// newer `ready` document within the same `(tenant_id, user_id)` scope.
    ///
    /// Strictly validates `doc_alias` against the allowlist `["d", "rag_documents"]` to prevent
    /// arbitrary identifier interpolation.
    ///
    /// # Arguments
    /// * `doc_alias` - Table alias or table name in the outer `rag_documents` query (`"d"` or `"rag_documents"`).
    ///
    /// # Errors
    /// Returns `Err(String)` if `doc_alias` is not in the allowlist `["d", "rag_documents"]`.
    ///
    /// # Panics
    /// Never.
    pub fn active_only_sql_clause(doc_alias: &str) -> Result<String, String> {
        let Some(&alias) = ALLOWED_DOC_ALIASES.iter().find(|&&a| a == doc_alias) else {
            return Err(format!(
                "Invalid document alias '{doc_alias}': expected one of {ALLOWED_DOC_ALIASES:?}"
            ));
        };

        Ok(format!(
            "NOT EXISTS (SELECT 1 FROM rag_documents newer WHERE newer.tenant_id = {alias}.tenant_id AND newer.user_id = {alias}.user_id AND newer.status = 'ready' AND newer.supersedes_document_id = {alias}.id)"
        ))
    }

    /// Queries all `ready` document IDs owned by `(tenant_id, user_id)` that are superseded by
    /// another `ready` document in the exact same `(tenant_id, user_id)` scope.
    ///
    /// When `document_ids` is `Some(&[])`, returns an empty [`HashSet`] immediately without
    /// executing a query. Large `document_ids` slices are chunked to stay safely below SQLite's
    /// bound parameter ceiling.
    ///
    /// # Arguments
    /// * `pool` - Shared SQLite connection pool.
    /// * `tenant_id` - Owning tenant identifier.
    /// * `user_id` - Owning user identifier.
    /// * `document_ids` - Optional slice restricting which candidate document IDs are checked.
    ///
    /// # Errors
    /// Returns `sqlx::Error` on any database query failure.
    ///
    /// # Panics
    /// Never.
    pub async fn resolve_superseded_ids_scoped(
        pool: &SqlitePool,
        tenant_id: &str,
        user_id: &str,
        document_ids: Option<&[String]>,
    ) -> Result<HashSet<String>, sqlx::Error> {
        // ARCH: ARCHITECTURE.md §3.2 — Tenant-and-user-scoped lifecycle resolution.
        if let Some(doc_ids) = document_ids {
            if doc_ids.is_empty() {
                return Ok(HashSet::new());
            }

            let mut superseded = HashSet::new();
            for chunk in doc_ids.chunks(MAX_ID_BATCH_SIZE) {
                let placeholders: Vec<String> =
                    (0..chunk.len()).map(|i| format!("${}", i + 3)).collect();
                let in_clause = placeholders.join(", ");
                let query_str = format!(
                    "SELECT DISTINCT d.id
                     FROM rag_documents d
                     WHERE d.tenant_id = $1
                       AND d.user_id = $2
                       AND d.status = 'ready'
                       AND d.id IN ({in_clause})
                       AND EXISTS (
                           SELECT 1 FROM rag_documents newer
                           WHERE newer.tenant_id = d.tenant_id
                             AND newer.user_id = d.user_id
                             AND newer.status = 'ready'
                             AND newer.supersedes_document_id = d.id
                       )"
                );
                let mut query = sqlx::query_scalar::<_, String>(&query_str)
                    .bind(tenant_id)
                    .bind(user_id);
                for id in chunk {
                    query = query.bind(id);
                }
                let rows = query.fetch_all(pool).await?;
                superseded.extend(rows);
            }
            return Ok(superseded);
        }

        let rows = sqlx::query_scalar::<_, String>(
            "SELECT DISTINCT d.id
             FROM rag_documents d
             WHERE d.tenant_id = $1
               AND d.user_id = $2
               AND d.status = 'ready'
               AND EXISTS (
                   SELECT 1 FROM rag_documents newer
                   WHERE newer.tenant_id = d.tenant_id
                     AND newer.user_id = d.user_id
                     AND newer.status = 'ready'
                     AND newer.supersedes_document_id = d.id
               )",
        )
        .bind(tenant_id)
        .bind(user_id)
        .fetch_all(pool)
        .await?;

        Ok(rows.into_iter().collect())
    }
}

/// Convenience wrapper for [`DocumentLifecycleFilter::active_only_sql_clause`].
///
/// # Errors
/// Returns `Err(String)` if `doc_alias` is not in the allowlist `["d", "rag_documents"]`.
///
/// # Panics
/// Never.
pub fn active_only_sql_clause(doc_alias: &str) -> Result<String, String> {
    DocumentLifecycleFilter::active_only_sql_clause(doc_alias)
}

/// Convenience wrapper for [`DocumentLifecycleFilter::resolve_superseded_ids_scoped`].
///
/// # Errors
/// Returns `sqlx::Error` on any database query failure.
///
/// # Panics
/// Never.
pub async fn resolve_superseded_ids_scoped(
    pool: &SqlitePool,
    tenant_id: &str,
    user_id: &str,
    document_ids: Option<&[String]>,
) -> Result<HashSet<String>, sqlx::Error> {
    DocumentLifecycleFilter::resolve_superseded_ids_scoped(pool, tenant_id, user_id, document_ids)
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_only_sql_clause_enforces_strict_alias_allowlist() {
        let d_clause = DocumentLifecycleFilter::active_only_sql_clause("d");
        assert!(d_clause.is_ok());
        let d_sql = d_clause.unwrap_or_default();
        assert!(d_sql.contains("newer.supersedes_document_id = d.id"));
        assert!(d_sql.contains("newer.tenant_id = d.tenant_id"));
        assert!(d_sql.contains("newer.user_id = d.user_id"));

        let table_clause = active_only_sql_clause("rag_documents");
        assert!(table_clause.is_ok());
        assert!(table_clause
            .unwrap_or_default()
            .contains("newer.supersedes_document_id = rag_documents.id"));

        assert!(DocumentLifecycleFilter::active_only_sql_clause("d; DROP TABLE users").is_err());
        assert!(DocumentLifecycleFilter::active_only_sql_clause("").is_err());
        assert!(DocumentLifecycleFilter::active_only_sql_clause("doc").is_err());
    }

    #[tokio::test]
    async fn resolve_superseded_ids_scoped_respects_tenant_user_and_status() {
        let pool = match SqlitePool::connect("sqlite::memory:").await {
            Ok(pool) => pool,
            Err(err) => {
                assert!(
                    err.to_string().is_empty(),
                    "sqlite::memory connect failed: {err}"
                );
                return;
            }
        };
        let ddl = "
            CREATE TABLE rag_documents (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                status TEXT NOT NULL,
                supersedes_document_id TEXT
            );
        ";
        assert!(sqlx::query(ddl).execute(&pool).await.is_ok());

        // d1 superseded by ready d2 in same (t1, u1)
        // d3 superseded only by processing d4 in (t1, u1) -> NOT superseded
        // d5 superseded by ready d6 in DIFFERENT user (t1, u2) -> NOT superseded in (t1, u1)
        let inserts = [
            ("d1", "t1", "u1", "ready", None),
            ("d2", "t1", "u1", "ready", Some("d1")),
            ("d3", "t1", "u1", "ready", None),
            ("d4", "t1", "u1", "processing", Some("d3")),
            ("d5", "t1", "u1", "ready", None),
            ("d6", "t1", "u2", "ready", Some("d5")),
        ];
        for (id, tenant, user, status, sup) in inserts {
            let res = sqlx::query(
                "INSERT INTO rag_documents (id, tenant_id, user_id, status, supersedes_document_id)
                 VALUES ($1, $2, $3, $4, $5)",
            )
            .bind(id)
            .bind(tenant)
            .bind(user)
            .bind(status)
            .bind(sup)
            .execute(&pool)
            .await;
            assert!(res.is_ok());
        }

        let all_res = resolve_superseded_ids_scoped(&pool, "t1", "u1", None).await;
        assert!(all_res.is_ok());
        let all_set = all_res.unwrap_or_default();
        assert_eq!(all_set.len(), 1);
        assert!(all_set.contains("d1"));

        let scoped_ids = vec!["d3".to_string(), "d5".to_string()];
        let filtered_res = DocumentLifecycleFilter::resolve_superseded_ids_scoped(
            &pool,
            "t1",
            "u1",
            Some(&scoped_ids),
        )
        .await;
        assert!(filtered_res.is_ok());
        assert!(filtered_res.unwrap_or_default().is_empty());

        let empty_res = resolve_superseded_ids_scoped(&pool, "t1", "u1", Some(&[])).await;
        assert!(empty_res.is_ok());
        assert!(empty_res.unwrap_or_default().is_empty());
    }
}
