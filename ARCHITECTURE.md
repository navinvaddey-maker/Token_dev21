# token_compress_engine — Canonical Architecture

```
Project      : token_compress_engine
Stack        : Rust | Axum | SQLite → PostgreSQL (GAP-15 migration path)
Scale        : Monolithic service, designed for millions of records
Owner        : navinvaddey
Version      : 3.15.0 (Asymmetric BGE-small-en-v1.5 Support, Auto-Cached BGE Cross-Encoder Reranker & Tenant-Scoped DocumentReembedder)
Last updated : 2026-12-12 by Antigravity
Status       : Single Canonical Source of Truth (consolidated from v1, v2, v3, and recent implementations)
```

---

## Purpose of This Document

v1 and v2 architecture documents describe **what was designed**.
This document captures **what actually exists in code**, the gaps between spec and implementation,
a precise audit of whether RAG is used correctly, and a fine-tuning strategy to eliminate
hallucination risk.

---

## 1. Reality Check: What Actually Exists in Code

### 1.1 Three Parallel Pipeline Implementations (The Biggest Structural Gap)

The codebase has **three distinct pipeline systems** — all partially wired, none of them the sole authority:

| Implementation | File | Status |
|---|---|---|
| `PipelineOrchestrator` | `src/pipeline/orchestrator.rs` | **Active Canonical Engine** — used in `/api/compress` |
| `engine/pipeline.rs::run()` | `src/engine/pipeline.rs` | **Legacy (Deprecated v1)** — retained only for historical regression tests |
| `engine/neuro/` | `src/engine/neuro/` | **Internal Subroutine** — topology router used by Stage 1; dead `neuro/*` drafts removed |

`PipelineOrchestrator` is the single canonical active execution engine across all modes.

### 1.2 Actual Pipeline Stages Implemented

The active `PipelineOrchestrator` implements the following real stages:

```
Stage -1  : TokenReconstructor         → src/engine/reconstruction/
Stage 0A  : NormalizationPrePass       → src/pipeline/stage0_normalize.rs
Stage 0B  : TopologyClassifier        → src/pipeline/stage0b_topology.rs
Stage 1   : Stage1 (Signal Reduction) → src/pipeline/stage1.rs
Stage 2   : Stage2 (Mode Routing)     → src/pipeline/stage2.rs
Stage 3   : Stage3 (Context Mgmt)     → src/pipeline/stage3.rs
Stage 4   : Stage4 (Schema Filling)   → src/pipeline/stage4.rs
Stage 4B  : FieldTypeValidator        → src/algorithms/field_validator.rs
Stage 5   : Stage5 (Scope Injection)  → src/pipeline/stage5.rs
Stage 6A  : Stage6a (Generation)      → src/pipeline/stage6a.rs
Stage 6B  : Stage6b (Correction Loop) → src/pipeline/stage6b.rs
Guard     : HallucinationGuard        → src/npae/hallucination/guard.rs
OryEngine : Pattern Memory Orchestrator→ src/npae/ory/
```

**Stage 6B is implemented in `src/pipeline/stage6b.rs`** as a dedicated modular correction loop used by the orchestrator.

### 1.3 The Dual Routing Split (Critical Architecture Reality)

The orchestrator has a **binary routing fork at Stage 3** output:

```
Mode = Aggressive → NPAE path (Fully Guarded & Scored)
  ├─ npae::compression::pipeline::run_parallel_pipeline()
  ├─ AggressiveEngine::run()
  ├─ OryEngine (meta-orchestrator with pattern memory)
  ├─ HallucinationGuard (tri-layer) + Stage 6B Correction Loop (up to 3 cycles)
  ├─ Scoring (TES + SFS + SCS computed)
  └─ Returns OrchestratorResponse::Aggressive

Mode = Balanced | Gentle → Legacy path
  ├─ Stage 4 → 4B → 5 → 6A
  ├─ HallucinationGuard (tri-layer)
  ├─ Scoring (TES + SFS + SCS)
  ├─ Correction loop (6B, inline)
  └─ Returns OrchestratorResponse::Legacy
```

**Both paths enforce identical quality guardrails, Scoring (TES, SFS, SCS), HallucinationGuard, and Stage 6B correction iterations.**

### 1.4 Scenario Classification, 3-Axis Intent Tensor ($D \times P \times I$) & Intent × Vertical Role Composition

To eliminate domain, role, and perspective hallucination (e.g., classifying residential homebuying as real-estate brokerage licensing, venture building in pharma as software/finance development, or non-finance prompts containing `"learn"`/`"$500k"`/`"appraisal"` as `"Wealth-Engineering"` or `"Digital Product"`), a deterministic Intent × Vertical rule layer and **3-Axis Intent Tensor** $(D \times P \times I) = (\text{Domain} \times \text{ActorPerspective} \times \text{IntentClass})$ execute prior to and inside NPAE / Pipeline processing:

```
raw prompt
    │
    ├─ 1. Intent detect (rules, synonym classes: GoalIntent::WealthBuild, GoalIntent::LegalQuery)
    ├─ 2. Vertical detect (rules, synonym classes: pharma, fintech, energy, real-estate, software, ecommerce)
    ├─ 3. 3-Axis Intent Tensor (Domain × ActorPerspective × IntentClass):
    │       - ActorPerspective distinguishes:
    │           • Consumer     : Buyer, patient, student, citizen, or personal end-user
    │           • Practitioner : Agent, broker, engineer, clinician, counsel, or operator
    │           • Investor     : Deal underwriter, capital allocator, or portfolio strategist
    │       - Word/phrase-boundary detection (`has_word_or_phrase`) with domain-aware tie-breaking
    │       - Perspective-aware role synthesis (`generate_role_for_perspective`):
    │           • real-estate + Consumer     → "Residential Home-Buying & Mortgage Advisor"
    │           • real-estate + Practitioner → "Real Estate Agent" / brokerage specialist
    │           • real-estate + Investor     → "Real Estate Investment & Underwriting Strategist"
    │           • legal / finance / medical / education + Consumer → consumer-tailored advisor roles
    ├─ 4. Strict Domain-Conditioned Feature Gating & Word-Boundary Matching:
    │       - `detect_business_type`: returns `None` immediately for `ActorPerspective::Consumer` and
    │         uses strict word-boundary phrases (`"mobile app"`, `"web app"`, `"digital product"`) instead
    │         of raw substring `.contains("app")` — preventing `"appraisal"`, `"appreciate"`, `"apply"`,
    │         or `"apartment"` from triggering `"Digital Product"`.
    │       - `is_wealth_engineering_query` / `is_enterprise_business_query`: gates `"Wealth-Engineering"`
    │         and `"Income ≠ Revenue"` strictly to non-consumer `finance`/`business` wealth-build intents
    │         with whole-word triggers — preventing `"learn"` (containing `"earn"`) or homebuyer budgets
    │         (`"$500k"`) from hijacking `real-estate`, `education`, `travel`, or `software` prompts.
    ├─ 5. Role compose & Precedence:
    │       - generic primary = f(intent, perspective), secondary = vertical
    │       - legal owns role only if question is legal; regulations on wealth paths act as constraints
    │         (wealth + FDA/licensing → primary="Business Strategist", legal_as_constraint=true)
    ├─ 6. Cached Exemplar + Centroid Classifier (in `spawn_blocking`):
    │       - sentence-level domain exemplars + cached keyword centroids + whole-word hit density
    │       - raw-cosine margin gate (HASH_MARGIN_GAP = 0.05) + multi-label secondary domain extraction
    │       - Ory domain override guarded by `!rule_locked` and canonicalized via `normalize_domain`
    ├─ 7. Verbatim Constraint Spans, `# TASK / INSTRUCTION:` Pruning & Domain Required Slots:
    │       - `constraints.rs`: captures verbatim exclusions (`no X`, `without X`) & numeric bounds (`1800 cal`, `2000 usd`, `$500k`)
    │       - `prune_task_instruction`: strips duplicate leading `# TASK:` / `# INSTRUCTION:` headers and
    │         conversational politeness prefixes (`"I would really appreciate it if you could please help me"`, etc.)
    │         while preserving 100% of budgets, locations, domain terms, and negations
    │       - `ambiguity.rs` + `questions.rs`: checks per-domain required slots → targeted clarifying questions
    └─ 8. In-Memory Taxonomy & Exemplar Fallback (When SQLite `scenario_index` Abstains):
            - When `ScenarioClassifier` abstains (`output.scenario == None`, e.g., empty or un-seeded `scenario_index`), `PipelineOrchestrator::process()` runs a deterministic in-memory fallback against `ConfigHandle` (`config/unified.json`):
              (a) `resolve_prompt_rules(input)` for Intent × Vertical rule composition, then
              (b) `detect_domain_with_confidence(input, &cfg.domain_taxonomy)` (with `conf >= 0.45`), deriving `task_type` (`creation`, `analysis`, `planning`, `troubleshooting`, `optimization`, `explanation`), `expertise`, and perspective-aware `primary_role` (`generate_role`) without SQLite round-trips.
```

The resulting `ScenarioSignal` and NPAE rule profile inject:
- **`primary_role`**: Intent- and `ActorPerspective`-driven role scaling across N verticals.
- **`secondary`**: Title-cased industry vertical (surfaced in `PromptRole.secondary` and `# ROLE:` rendering).
- **`persona_anchor`**: Specialized vertical and perspective-aware persona anchor.
- **`legal_as_constraint`**: Keeps legal/regulatory lenses as constraints without hijacking the primary role.
- **Fast-path stage routing & Perspective-Keyed Templates**:
  - `Stage 0B`: Uses `(domain, task_type)` across all canonical domains and task types to fast-path topology classification (`Hierarchical`, `Network`, `Linear`).
  - `Stage 4` & `SchemaRegistry`: Resolves domain-accurate `CompressionSchema` in-memory via `SchemaRegistry` (`config/unified.json` / `ConfigHandle`), supporting perspective-prefixed keys (`"consumer:build"`, `"practitioner:build"`, `"investor:analyze"`, etc.) alongside canonical task keys, and merges non-destructively with `SchemaFilling` and `ScenarioSignal`.
  - `Aggressive Mode` & `OryEngine` Calibration: `Structurer` resolves perspective-keyed `phase_templates` (`"{perspective}:{intent}"` → `"{perspective}"` → `"{intent}"` → `"default"`) from `config/unified.json` first. `FlowRegistry::audit` checks `has_structurer_templates_with_config`, and `OryEngine` restricts `BlueprintStrategy::DomainTransfer` to genuinely novel/unconfigured domains (`!ExactMatch && !SynonymMatch`), preventing `"DomainTransfer"` telemetry leaks on all 22 configured canonical domains.

### 1.5 The Balanced Mode Contract (Canonical Specification — GAP-F1)

`Mode::Balanced` is the measured pruning and structured fidelity path ("Measured pruning with full context fidelity"). Unlike `Aggressive` (which expands prompts into a comprehensive multi-phase NPAE blueprint) and `Gentle` (which performs conservative light cleanup), `Balanced` is governed by an explicit end-to-end contract across Stages 1, 2, 6A, and 6B:

1. **Target Savings Band**:
   - Achieves **30–55% token reduction** on conversational or verbose prompts (`input_tokens ≥ 15`) while guaranteeing **100% preservation** of hard constraints, negations, and numerical bounds.
   - Output is strictly capped within the input token budget (`output_token_count ≤ input_token_count`), preventing structured expansion from degrading token efficiency.

2. **Protected Token Classes (Stage 1 Sparse Coding)**:
   - **Negations & Modals**: `not`, `no`, `never`, `without`, `don't`, `dont`, `cannot`, `can't`, `avoid`, `exclude` are locked at salience `1.0` and unconditionally added to `survivors`.
   - **Comparative & Bound Qualifiers**: `under`, `over`, `below`, `above`, `must`, `only`, `least`, `most` are locked at salience `1.0`.
   - **Numerical Values & Units**: Any token containing ASCII digits or currency/unit markers adjacent to digits (e.g., `1800`, `80`, `200`, `usd`, `cal`, `words`) is locked at salience `1.0`.
   - **Multi-Word Constraint Locks (`constraint_locks`)**: Multi-word `ConstraintToken` phrases extracted in Stage -1 (e.g., `"no dairy"`, `"must not use pandas"`, `"under 80 usd"`) are matched via contiguous subsequence span matching (case-insensitive, punctuation-stripped) as well as significant constituent lock tokens in both `apply()` and `apply_tree()`, locking every constituent token at salience `1.0`.

3. **Conversational Filler Stripping (Stage 1 Salience)**:
   - Greeting and sign-off filler tokens (`hi`, `hello`, `hey`, `there`, `basically`, `wondering`, `please`, `help`, `really`, `thanks`, `thank`, `advance`, `much`, `appreciated`, `kindly`, `could`, `would`) are down-weighted (`0.05` conversational stop-list) and excluded from the positional lead/trail bonus (`i < 3 || i >= total - 3`), ensuring conversational fluff is pruned first rather than protected by position.
   - `syntactic_score` and `domain_specificity` operate on lowercased tokens (boosting action verbs, technical/domain terms, numbers, and structural nouns) so Stage 0A/lexical lowercasing does not zero out salience features.

4. **Mode-Aware Routing & Stage 1 Keep Ratio Consistency (Stages 1 & 2)**:
   - **Case-Insensitive Mode Normalization**: `forced_mode` is normalized via `.to_lowercase()` in both `PipelineOrchestrator` and `Stage1::run()`, ensuring `"Balanced"`, `"BALANCED"`, and `"balanced"` all apply the canonical **45% base keep ratio** (plus protected lock survivors).
   - **Unconditional Stage 2 Predictive Coding**: Even when `forced_mode` is explicitly provided, `Stage2::run()` executes predictive error calculation so `delta_tokens` and `error_score` are always populated for Layer 2 schema filling and continuous `update_schema()` learning, before applying the normalized `forced_mode` override.
   - **Auto-Selected Balanced Re-Run**: When `forced_mode` is `None` and Stage 2 auto-selects `Mode::Balanced` (after Stage 1 initially ran with a topology proxy ratio), Stage 1 re-runs with `Some("balanced")` so `Balanced` always receives its canonical 45% keep ratio.
   - **Tree-Mode Original Index Tracking**: `SparseCoding::apply_tree()` tracks original token indices across descending salience sorts and preserves exact token positions in both `apply()` and `apply_tree()`.

5. **Budgeted Structured Rendering (Stage 6A) & Honest Quality Scoring (Stage 6B)**:
   - **Budgeted Structured Prompt (Stage 6A)**: Instead of pasting the unpruned `user_prompt` into `**Task:**` and appending verbose boilerplate sections that exceed the input token count, `Stage6a::run()` constructs `**Task:**` from the compressed sparse core (`sparse_tokens`) and selectively includes `**Constraints:**` (for any lock not already verbatim in `Task`) and `**Deliverables:**` within the input token budget, omitting verbose `**Inferred Context:**`, `**Warnings:**`, or redundant `**Role:**` headers when they would cause token expansion.
   - **Constraint-Safe Compact Fallback**: If `force_compact_generation` is triggered by Stage 6B, `Stage6a` builds the compact prompt from `sparse_tokens` and explicitly appends any missing `constraint_locks` (`; Constraints: <missing locks>`), ensuring compact mode never degrades into an ungrounded bag of words that drops constraints.
   - **Consistent `estimate_tokens` Units in TES**: `TokenEfficiencyScorer` (TES) and `Stage6b` evaluate `input_token_count` and `output_token_count` in identical `estimate_tokens()` units (`words × 1.3`), eliminating unit mismatch between raw word counts and BPE token estimates.
   - **Active-Output Verification in SCS & SFS**: `SemanticCompletenessScorer` (SCS) verifies `constraint_locks` directly against the active shipped output (`sparse_tokens` + `resolved_schema.constraints` in compact mode, or rendered `schema_text` in structured mode) rather than falling back to pre-sparse `clean_tokens`. `SemanticFidelityScorer` (SFS) penalizes any dropped negation or boundary lock.
   - **Best-Candidate Tracking & Loop Remediation in Stage 6B**: `Stage6b` runs `remediate_hallucination` inside correction iterations whenever `!new_report.passed` and tracks the highest-scoring non-expanding candidate across cycles so a later correction iteration never overwrites a superior candidate.

---

## 2. Full Component Map (What Really Exists)

```
User → API (Axum + CORS/SecurityHeaders/Timeout/BodyLimit) → Auth+TenantRateLimit → Domain
                                       ├─ RAG Retrieval (when rag_enabled)
                                       ├─ ScenarioClassifier (Intent × Vertical Rule + Hash/Margin)
                                       │    └─ ScenarioSignal (domain, task_type, primary_role, secondary, rule_locked)
                                       └─ PipelineOrchestrator (+ In-Memory Taxonomy & Exemplar Fallback via ConfigHandle)
                                             │
                                       Stage -1: TokenReconstructor
                                       Stage 0A: Normalization
                                       Stage 0B: Topology (fast-path via ScenarioSignal across canonical domains)
                                       Stage 1: Signal Reduction
                                       Stage 2: Mode Router ──────────────────────┐
                                             │                                    │
                                       Mode: Balanced/Gentle               Mode: Aggressive
                                       Stage 3: Context Mgmt               NPAE path:
                                       Stage 4: Schema Filling               compression::pipeline
                                         ├─ SchemaRegistry (in-memory         AggressiveEngine::run()
                                         │    3-tier ConfigHandle lookup,     Structurer (canonical domain
                                         │    zero SQLite queries)              templates > Ory blueprints)
                                         └─ Non-destructive merge with        OryEngine (pattern memory)
                                            SchemaFilling + ScenarioSignal    ↓
                                       Stage 4B: Field Validation          AggressiveResponse
                                       Stage 5: Scope Injection            (fully guarded & scored)
                                       Stage 6A: Generation
                                       HallucinationGuard (tri-layer)
                                       Scoring: TES+SFS+SCS
                                       Stage 6B: Correction (inline)
                                             │
                                       LearningEngine.update()
                                       OryEngine.record_outcome()
                                       SQLite write
```

### 2.1 Ask RAG Data Source Boundary (Cloud Data vs Own Data)

The Ask (RAG) workspace (`static/index.html`, `static/app.js`, `static/rag_workspace.js`, `src/scenario/router.rs`) enforces an exclusive two-mode data source toggle (`data_source: "cloud" | "own"`):

- **Cloud Data (`"cloud"`, default):** Preserves the existing workflow verbatim — documents are uploaded via `/api/rag/upload`, indexed into SQLite (`rag_documents`, `rag_chunks`, `rag_chunks_fts`), and retrieved server-side by `DocumentRetriever`.
- **Own Data (`"own"`):** Raw files remain strictly on the user's device via a robust 3-tier on-device local folder architecture:
  - **Tier 1 — Desktop OS Folder (Windows/macOS/Linux Chromium via File System Access API):** `OryxLocalVault` (`static/local_vault.js`) lets authenticated users either create a new permissioned folder (default `Oryx-Docs`, editable & sanitized) via `showDirectoryPicker` + `getDirectoryHandle(..., { create: true })` or connect an existing OS folder, persisting the `FileSystemDirectoryHandle` in IndexedDB (`oryx_local_vault_db`) with 1-click reconnect (`requestPermission`).
  - **Tier 2 — Mobile & Cross-Browser On-Device Folder (iOS/iPadOS/Android/Safari/Firefox via OPFS):** With explicit user consent, requests `navigator.storage.persist()` and creates a private on-device `Oryx-Docs` folder in the Origin Private File System (`navigator.storage.getDirectory()`), allowing users to add documents from iOS Files / iCloud Drive / Android Files / Desktop pickers. Raw files never leave the device.
  - **On-Device Extraction & Local Indexing (`OryxLocalVault`):** Parses `.txt`, `.md`, `.docx` (native ZIP + `DecompressionStream('deflate-raw')` + `DOMParser` with 16 MiB XML cap), and `.pdf` (lazy-loaded self-hosted `static/vendor/pdfjs/pdf.min.mjs` + `pdf.worker.min.mjs` under `worker-src 'self'` CSP), deduplicating via Web Crypto SHA-256 and serving local BM25 + phrase-boost top-$k$ retrieval in the exact `LocalRetrievedChunk` JSON schema.
  - **Tier 3 — Optional Desktop Neural Accelerator (`src/bin/rag.rs` on `127.0.0.1:49152`):** Preserved intact inside a collapsible Advanced drawer for desktop power users wanting background OS watching + local `all-MiniLM-L6-v2` ONNX embeddings.
- **Zero Cloud Storage:** The frontend queries local storage / companion and sends only the retrieved top-$k$ `local_chunks` to `POST /api/scenario/ask` (`data_source = "own"`). `ScenarioModeRouter` skips server-side `DocumentRetriever` and assembles the prompt strictly from `local_chunks`.

---

## 3. RAG Correctness Audit

### 3.1 RAG Module Summary

| Component | File | What it does |
|---|---|---|
| `EmbeddingModelRegistry` | `src/rag/model_registry.rs` | Offline-safe model resolution (`bge-small-en-v1.5` 512-token asymmetric or `all-MiniLM-L6-v2`), BGE query instruction prefixing, and auto-cached `bge-reranker-base` gating. |
| `EmbeddingEngine` & `OryxReranker` | `src/rag/embeddings.rs` | Local 384-dim L2-normalized ONNX embeddings (`bge-small-en-v1.5` / `all-MiniLM-L6-v2`) with FNV-1a fallback, asymmetric `embed_query()`, and optional `BAAI/bge-reranker-base` cross-encoder reranking. |
| `QueryEmbeddingCache` & `EmbeddingWindowBudget` | `src/rag/embed_cache.rs` | Bounded `DashMap` query vector cache keyed by `(active_model_name, query)` using `embed_query()`, plus per-model chunk word budgets (`140` MiniLM / `320` BGE). |
| `DocumentIngester` | `src/rag/ingest.rs` | PDF extraction → `OryxTextChunker` contextual headers + model-aware word caps → `embed_batch_with_model` → transactional SQLite BLOB + FTS5 sync. |
| `DocumentReembedder` | `src/rag/reembed.rs` | Tenant-scoped (`(tenant_id, user_id)`) batch re-embedding of stale/hash chunks to the active neural model in `spawn_blocking` + atomic DB transactions. |
| `RagStore` | `src/rag/store.rs` | Tenant/user/model-scoped CRUD + split dense cosine & FTS5 BM25 RRF (`k=60`) hybrid search, bitemporal supersession filtering, and `±1` sibling stitching. |
| `DocumentRetriever` | `src/rag/retriever.rs` | Query rewriting/decomposition → cached `embed_query()` → hybrid search → optional `OryxReranker` calibration → `QueryDiagnostics` + `rag_retrieval_logs`. |

### 3.2 Is RAG Used Correctly? VERDICT: YES — Hybrid Dense + Sparse FTS5, Reranked & Pipeline-Grounded

#### ✅ What RAG Does Correctly

| Criterion | Status | Evidence |
|---|---|---|
| Boundary-aware contextual chunking | ✅ | `OryxTextChunker` sentence/table-aware splitting, `EmbeddingWindowBudget` caps, and `[Doc \| Section \| Page \| Date]` contextual headers |
| Content deduplication & bitemporal lifecycle | ✅ | SHA-256 hash + partial unique index (`0018`), `Processing → Ready → Failed` state machine, and `supersedes_document_id` exclusion (`0019`) |
| Model-isolated hybrid retrieval | ✅ | Model-stamped BLOBs (`(embedding_model, model_version)`), split dense cosine + FTS5 BM25 (`0021`) RRF fusion, and `DocumentReembedder` upgrade backfill |
| Asymmetric BGE + Cross-encoder reranking | ✅ | `EmbeddingModelRegistry` activates cached `bge-small-en-v1.5` (`BGE_QUERY_PREFIX`) & `bge-reranker-base` without offline downloads |
| Retrieval logging & PII scrubbing | ✅ | Every query logs latency, count, and top similarity to `rag_retrieval_logs` with regex PII/secret scrubbing |
| Tenant & User-scoping | ✅ | All queries, re-embedding, and collections filter strictly by `(tenant_id, user_id)`; untrusted chunks XML-escaped inside `<facts trust="untrusted">` |
| Security | ✅ | `HttpStructurer::pre_validate()` blocks XSS/SQLi patterns; PDF magic-byte/MIME/ZIP-bomb caps enforced |

#### Open Scale Note

| Item | Severity | Details |
|---|---|---|
| **Full-table dense scan (<10K chunks target)** | 🟡 Medium | `RagStore::search_filtered_scoped_for_model_with_lifecycle()` filters by `(tenant_id, user_id, embedding_model, model_version)` in SQL and scores cosine in `spawn_blocking` (`GAP-39` tracks `usearch` ANN index if per-user corpus exceeds 10K chunks). |

### 3.3 RAG Data Flow (v3.15.0 Hybrid Architecture)

```
Ingest:
  PDF → DocumentIngester → OryxTextChunker (EmbeddingWindowBudget: 140w MiniLM / 320w BGE)
      → format_contextual_embedding_text() → EmbeddingEngine.embed_batch_with_model()
      → RagStore transactional commit (BLOB + embedding_model + model_version + FTS5 metadata trigger)

Query & Grounding:
  User Query → QueryRewriter (subquery decomposition) + QueryEmbeddingCache (embed_query() w/ BGE prefix)
      → RagStore split dense (model-filtered) + FTS5 BM25 → HybridRankFuser (RRF k=60)
      → OryxReranker (auto-enabled when bge-reranker-base cached locally)
      → ±1 sibling stitching & deduplication → EnrichmentContext / ScenarioPromptBuilder (<facts trust="untrusted">)
      → PipelineOrchestrator / AggressiveEngine → HallucinationGuard / verify_grounding ([F#] citations)
```

---

## 4. v1 → v2 → v3 Comparison Table

| Component | v1 (Spec) | v2 (Spec) | v3 (Reality - Updated) |
|---|---|---|---|
| Pipeline stages | 7 (0A–6B) | 8 (−1, 0A–6B) | 8 stages present; dual paths share identical scoring and quality guardrails |
| Embedding model | None | None mentioned | Unified 384-dim FNV-1a feature hashing engine shared between RAG and ORY classification |
| RAG integration | Not present | Not present | **Wired (GAP-31 Fixed)**: `EnrichmentContext` retrieved in `domain.rs` & rendered in Stage 6A |
| Mode differentiation | Dead code (v1 bug) | Fixed via composite routing | Aggressive→NPAE path; Gentle/Balanced→Budgeted Legacy path with Balanced Mode Contract (§1.5). Both fully guarded. |
| Scoring | TES + SFS | TES + SFS + SCS | **Unified & Honest (GAP-33, GAP-47 Fixed)**: TES (consistent `estimate_tokens` units) + SFS (negation/lock fidelity) + SCS (active output verification) on all paths |
| HallucinationGuard | Not present | Not present | **Unified (GAP-33, GAP-47 Fixed)**: Tri-layer guard + Stage 6B correction loop with in-loop remediation and best-candidate retention |
| OryEngine | Not present | Not present | Exists in `src/npae/ory/` — meta-orchestrator with PatternMemory. Unified with RAG embeddings. |
| Stage 6B | `stage6b.rs` (spec) | `stage6b.rs` (spec) | **Implemented (`src/pipeline/stage6b.rs`)**: Dedicated modular correction loop with best-candidate tracking across cycles. |
| CorrectionCycle | Real correction | Targeted per-axis | **Implemented (GAP-014 Fixed)**: `calculate_improvement_delta()` calculates empirical pre- vs post-correction score deltas. |
| Learning loop | Hebbian/Competitive | Same | FeedbackDetector wired (GAP-017 fixed). LearningEngine functional. |
| CONSTRAINT_LOCK | Stage 1 | All stages | Stored in `output.constraint_locks`. Multi-word phrases, negations, qualifiers, and numbers locked at salience `1.0` in Stage 1 (`GAP-43`, `GAP-44`) & verified against active output in Stage 6A/6B (`GAP-46`, `GAP-47`). |
| Role & Domain Classification | None / Heuristic | Stage 0B Pattern | **Implemented (GAP-41)**: 5-Layer Intent × Vertical composition (`intent_rule.rs`) + Gated Centroid Embedding Fallback (`detect_domain` + `ScenarioClassifier`) |

---

## 5. New Gaps (v3 Audit Findings)

| Gap ID | Description | Severity | Location / Status |
|---|---|---|---|
| GAP-31 | RAG EnrichmentContext always None — zero retrieval grounding | ✅ **RESOLVED** | `domain.rs` & `orchestrator.rs` — Wired into Stage 6A |
| GAP-32 | Two incompatible hash-embedding spaces (rag vs ory) | ✅ **RESOLVED** | `npae/ory/embeddings.rs` — Unified on `EmbeddingEngine` |
| GAP-33 | Aggressive path exits before Scoring, HallucinationGuard, SCS | ✅ **RESOLVED** | `npae/aggressive/engine.rs` — Guardrails & 6B loop added |
| GAP-014 / GAP-34 | CorrectionCycle placeholder | ✅ **RESOLVED** | `types.rs` — Replaced with `calculate_improvement_delta()` |
| GAP-040 | Un-wired legacy pipeline drafts | ✅ **RESOLVED** | `orchestrator.rs` marked canonical engine; drafts deprecated |
| GAP-41 | Role mismatch across vertical boundaries (e.g. venture asks in pharma mapped to dev roles) | ✅ **RESOLVED** | `classifier/intent_rule.rs`, `npae/aggressive/role.rs`, `structurer.rs` |
| GAP-35 | OryEngine.process() called on Aggressive path but result not used for output routing | ✅ **RESOLVED** | `npae/aggressive/engine.rs` & `structurer.rs` — DynamicBlueprint phases, validation steps, and rationale wired into StructuredPrompt |
| GAP-36 | HallucinationGuard remediation is hardcoded string replacement, not semantic | 🟠 High | `npae/hallucination/guard.rs:62-78` |
| GAP-37 | `detect_domain()` reads config file on every PDF ingest — no caching | ✅ **RESOLVED** | `rag/ingest.rs` uses shared `Arc<ConfigHandle>` |
| GAP-38 | PatternMemory lost on restart unless `save_to_db()` explicitly called | ✅ **RESOLVED** | `main.rs` & `npae/ory/memory.rs` — Background periodic flush (every 5 min) + graceful shutdown hook |
| GAP-39 | No ANN index — full-table cosine scan degrades beyond 10K chunks | 🟡 Medium | `rag/store.rs:212` |
| GAP-42 | LLM answers not grounded/verified; HallucinationGuard checks only our prompt, not the LLM output | ✅ **RESOLVED** | `npae/aggressive/structurer.rs` (harness renderer), `npae/grounding/verifier.rs`, `POST /api/npae/verify` |
| GAP-43 | Balanced Mode Sparse Coding: unprotected negations/qualifiers/numbers & positional bias keeping conversational filler (Gaps B1, B4, B5) | ✅ **RESOLVED** | `algorithms/sparse_coding.rs` — Negations, modal qualifiers, and numeric tokens locked at salience `1.0`; conversational filler down-weighted (`0.05`) without positional bonus; lowercase syntactic/domain scoring |
| GAP-44 | Multi-Word Constraint Lock Protection: single-token matching dropped multi-word `ConstraintToken` phrases (Gap B2) | ✅ **RESOLVED** | `algorithms/sparse_coding.rs` — Contiguous subsequence phrase matching & constituent token locking in `apply()` and `apply_tree()` |
| GAP-45 | Tree-Mode Index Misalignment & Position Tracking: `apply_tree` indexed `tokens` with sorted `scored` indices, dropping highest-salience tokens (Gaps B3, B7) | ✅ **RESOLVED** | `algorithms/sparse_coding.rs` — Original token index tracking in `apply()` and `apply_tree()` |
| GAP-46 | Budgeted Stage 6A Structured Rendering & Constraint-Safe Compact Fallback (Gaps A1, A2, A4, F1) | ✅ **RESOLVED** | `pipeline/stage6a.rs` — Sparse-core `**Task:**` construction, token-budgeted `**Constraints:**` / `**Deliverables:**` sections, and lock-preserving compact mode |
| GAP-47 | Honest TES/SCS/SFS Scoring & Stage 6B Best-Candidate Tracking: SCS checked pre-sparse `clean_tokens`, SFS ignored negation loss, TES mixed word/token units (Gaps E1–E5) | ✅ **RESOLVED** | `scoring/scs.rs`, `scoring/sfs.rs`, `scoring/tes.rs`, `pipeline/stage6b.rs` — Active-output SCS/SFS verification, unified `estimate_tokens` units in TES, loop hallucination remediation, and best-candidate retention |
| GAP-48 | Stage 1/2 Mode Routing & Case Consistency: case-sensitive `"Balanced"` match, skipped Stage 2 `delta_tokens` when forced, and missing 45% re-run on auto-selected Balanced (Gaps C1, C2, C4) | ✅ **RESOLVED** | `pipeline/stage1.rs`, `pipeline/orchestrator.rs` — Case-insensitive mode normalization, unconditional Stage 2 predictive error computation, and Stage 1 45% re-run when Stage 2 auto-selects `Mode::Balanced` |

---

## 6. Target Architecture (Unified v3)

### Key Architectural Changes Required

1. **Wire RAG before Stage -1** — Call `RAGRetriever.retrieve()` before the pipeline starts. Pass result as `EnrichmentContext` to Stage 0A and Stage 4.

2. **Move NPAE to Stage 6A renderer, not exit point** — `AggressiveEngine` becomes the rendering engine called from Stage 6A, not an alternative pipeline exit. All modes go through Stage 4, 4B, 5, 6A, HallucinationGuard, Scoring.

3. **Single unified embedding model** — Replace both hash engines with `fastembed-rs` or `ort` + `all-MiniLM-L6-v2`. One model, shared between RAG retrieval and OryEngine pattern matching.

4. **Extract Stage 6B** — Move inline correction loop from orchestrator to `src/pipeline/stage6b.rs`. Implement real `analyze_corrections()` using CONSTRAINT_LOCK coverage as the correction signal.

5. **Semantic HallucinationGuard** — Replace string-literal L1/L2/L3 checks with:
   - L1: Cosine similarity between output claims and RAG source chunks (contradiction = low similarity to any source)
   - L2: Hedge detector using lexical patterns on factual claims without RAG backing
   - L3: CONSTRAINT_LOCK token coverage check on output

6. **Unified Config-Backed SchemaRegistry (`src/db/schema_registry.rs`), 3-Axis Intent Tensor ($D \times P \times I$) & Non-Destructive Stage 4 Merge**:
   - **In-Memory 3-Tier Resolution (Zero SQLite Queries)**: `SchemaRegistry` resolves `CompressionSchema` directly in-memory from `ConfigHandle` (`config/unified.json` — `domain_taxonomy`, `roles`, `constraints`) with a `once_cell::sync::Lazy<Arc<ConfigHandle>>` fallback so `SchemaRegistry::without_pool()`, `new()`, `with_optional_pool()`, and `with_config()` all resolve domain schemas without querying an empty SQLite `schema_index` table.
   - **Perspective-Keyed Template Lookup (`"consumer:build"`, `"practitioner:build"`, `"investor:analyze"`, etc.)**:
     - Both `SchemaRegistry` and `Structurer` support composite `"{perspective}:{intent_or_task}"` lookup keys across `phase_templates`, `task_templates`, and `default_deliverables` in `config/unified.json`.
     - When a perspective-prefixed task type is supplied (e.g. `"consumer:build"`, `"practitioner:build"`, `"investor:analyze"`) or resolved via `ActorPerspective`, lookup checks `"<perspective>:<phase_or_task>"` first, then `"<perspective>"`, then canonical `"<phase_or_task>"` (`"build"`, `"analyze"`, `"creation"`, `"planning"`, etc.), and finally `"default"`.
   - **3-Tier Lookup**:
     - **Tier 1 (`find_exact_schema_match`)**: Normalizes `key.domain` via `normalize_domain` (resolving aliases such as `"tech"` → `"software"` case-insensitively), normalizes optional perspective prefix + `task_type`, selects the highest-priority `RoleRule` (modulated by `ActorPerspective` and `expertise`: `"expert"`/`"advanced"` → `"Principal <Role>"` or `persona_template`, `"beginner"` → `"<Role> (Guided Mode)"`), maps `context_fields`, selects `task_templates` by perspective/task key, collects domain `constraints`, and derives `output` deliverables from `default_deliverables` or `phase_templates`.
     - **Tier 2 (`find_domain_level_schema`)**: Matches normalized `domain` + `task_type` (including perspective-prefixed keys or `"default"` task/phase template) independent of expertise level.
     - **Tier 3 (`get_general_fallback_schema`)**: Returns a clean, deterministic general fallback `CompressionSchema`.
   - **Non-Destructive Stage 4 Merge (`src/pipeline/stage4.rs`)**: `Stage4::run()` merges `SchemaFilling::fill()` output non-destructively with `ScenarioSignal` and `SchemaRegistry`: composing `signal.primary_role` + `signal.secondary_domain` (e.g., `"Business Strategist (Pharma)"`), preserving registry `role`, `context`, and `task` when `SchemaFilling` produces generic/empty values, and merging deduplicated constraints and deliverables (capped at 3 concise items to honor the Balanced Mode token budget).
   - **Canonical Domain Precedence, Strict Feature Gating & Ory `DomainTransfer` Calibration (`src/npae/aggressive/structurer.rs`, `src/npae/ory/`)**:
     - In Aggressive mode, `build_with_blueprint()` resolves perspective-keyed domain `phase_templates` (`"consumer:build"`, `"practitioner:build"`, `"investor:analyze"`, `"build"`, `"analyze"`, `"default"`) and perspective-aware validation/success criteria first, preferring canonical domain templates over generic `OryEngine` `DynamicBlueprint` phases and keeping `execution_phases` empty on `DeliverableType::Content` or pure `Explain` prompts.
     - Strict domain-conditioned feature gating and word-boundary matching prevent substring false positives (`"appraisal"` / `"appreciate"` never trigger `"Digital Product"`, and `"learn"` / `"$500k"` never hijack non-finance prompts into `"Wealth-Engineering"`).
     - `prune_task_instruction()` deterministically strips duplicate `# TASK:` / `# INSTRUCTION:` headers and conversational politeness prefixes before rendering `# TASK / INSTRUCTION:`.
     - **Single-Pass `BuildContext` & `O(1)` Taxonomy Indexing (Phase 1 Efficiency)**: `build_with_blueprint()` precomputes a per-request `BuildContext` (`raw_lower`, `word_count`, `is_long_narrative`, `rule_verdict`, `canonical_domain`, `domain_in_config_taxonomy`, `is_wealth_query`, `is_enterprise_business`) once rather than re-running `resolve_prompt_rules(raw)` and repeated lowercasing across helpers. `ConfigHandle` maintains an `O(1)` lowercase domain/alias index (`DomainIndex`) rebuilt on load/swap plus `read_arc()`, `HttpStructurer::pre_validate` uses a compiled `Lazy<RegexSet>`, and CRISP/Minimal renderers write directly into pre-sized `String` buffers via `std::fmt::Write`.
     - **Modular `structurer/` Layout & Config-Driven Domain Packs (Phase 2)**: `src/npae/aggressive/structurer.rs` is decomposed into focused submodules under `src/npae/aggressive/structurer/` (`mod.rs`, `ingest.rs`, `prune.rs`, `evidence.rs`, `render.rs`, `builder.rs`, `templates.rs`) preserving 100% of public re-exports. `DomainTaxonomy` (`src/npae/aggressive/config.rs` / `config/unified.json`) supports optional, perspective-keyed data-driven templates (`validation_templates`, `success_criteria_templates`, `assumption_templates`, `dynamic_instructions`, `output_blueprints`, `persona_guardrails`) resolved first via `"{perspective}:{intent}"` → `"{perspective}"` → `"{intent}"` → `"default"`, with Rust fallbacks retained only for unconfigured domains or tests running without config.
     - **Provenance-Tagged `EvidenceBundle`, Conflict Detection & Token-Budgeted Packing (Phase 3)**: `src/npae/aggressive/structurer/evidence.rs` provides a typed `EvidenceBundle` supporting multi-source untrusted data (`Fact`, `KeyValue`, `TableRow`) with mandatory `Provenance` (`UserVerbatim`, `RagDocument { source_file, page_number, score }`, `StructuredRecord { source_id, record_key }`), deterministic numeric/date contradiction flagging (`[CONFLICT: F# vs F#]`), and token-budgeted priority packing (`PromptBudget` via `crate::utils::tokens::estimate_tokens`) that explicitly reports omitted lower-priority items (`omitted_count`) so downstream LLMs never guess missing data.
     - **Canonical Domain Pack Migration & Structured `EnrichmentContext` Ingestion (Phase 4)**: Canonical domains in `config/unified.json` carry data-driven `validation_templates`, `success_criteria_templates`, `assumption_templates`, `dynamic_instructions`, `output_blueprints`, and `persona_guardrails` (with wealth-engineering / enterprise-business gates preserved ahead of generic `finance`/`business` config defaults). `EnrichmentContext` (`src/types.rs`) accepts optional `structured_records: Option<Vec<StructuredKeyValue>>` and `structured_tables: Option<Vec<StructuredTable>>`, which `AggressiveEngine::run()` ingests directly into `EvidenceBundle` with `Provenance::StructuredRecord` for automatic injection screening, XML escaping, conflict detection, and token-budget packing.
     - `FlowRegistry::audit()` passes `Some(config)` to `has_structurer_templates_with_config()`, and `OryEngine` (`select_strategy` / `build_with_blueprint`) restricts `BlueprintStrategy::DomainTransfer` and `Architecture Strategy` rationale injection to genuinely unconfigured/novel domains, eliminating `DomainTransfer` telemetry leaks on all 22 canonical domains.

---

7. **Stateful Parent → Continuation Structural Prompting (`src/npae/continuation/`, `src/npae/aggressive/structurer/render.rs`, `src/npae/aggressive/engine.rs`, `src/lib.rs`, `src/domain/`, `src/api/`, `src/data/ledgers.rs`)**:
   - **Tenant-Scoped Persistent `PromptStateLedger` (`migrations/0017_create_prompt_ledgers.sql`, `src/data/ledgers.rs`, `AppState.prompt_ledgers`)**: Bounded in-memory `DashMap` (`MAX_PROMPT_LEDGERS = 10_000`) keyed by `(tenant_id, user_id, parent_id)`, backed by write-through and read-through SQLite persistence (`migrations/0017_create_prompt_ledgers.sql`, `src/data/ledgers.rs`, 7-day default TTL with 5-minute periodic expiry pruning in `src/main.rs`). Stores `parent_raw_prompt`, `locked_axis` (`Domain × ActorPerspective × IntentClass`, `rule_locked`), `ConstraintLedger` (`Active` / `Superseded` / `Revoked` for `SL-1`), `PhaseCursor`, `resolved_slots`, and append-only `FactRegistry` (`[F1..Fk]` for `SL-3`). Exposed for authenticated session resume via `GET /api/ledgers/recent` while keeping `/api/demo/compress` strictly stateless.
   - **Dual-Path Continuation Diffing (`ParentMatcher` + `ContinuationRouter`)**: Supports both **Path A (delta-only follow-up)** and **Path B (retyped/edited full raw prompt)** by computing a normalized clause diff against `parent_raw_prompt`. Classifies deltas into `SlotFill`, `ConstraintPatch` (`Add` / `Override` / `Revoke`), `PhaseStep`, `EvidenceDrill`, `ArtifactTransform`, or `TopicReset` (with `SL-2` hysteresis preventing dollar/keyword hijacks on locked domains).
   - **Dual-Output Rendering (`optimized_prompt` + `ContinuationMeta.delta_prompt`) & Repair Loop**: `optimized_prompt` carries the clean rehydrated single-turn prompt (pruning superseded Turn 1 constraints and expanding only the active phase) while `ContinuationMeta.delta_prompt` carries the KV-cache-friendly delta prompt (`[CONSTRAINTS_PATCH]`, `[PHASE_CURSOR]`, `[NEW_FACTS]`, `[TASK]`), alongside deterministic `Verifier → RepairPrompt` synthesis from `GroundingReport` failures. `HallucinationGuard` (`L3`) validates against reconciled `Active` constraints only.
   - **Guest Statelessness**: Unauthenticated `/api/demo/compress` remains stateless on the backend; guest multi-turn continuity runs client-side in `static/app.js` / `static/mock_api.js`.

---

## 7. Fine-Tuning Strategy (Anti-Hallucination)

### 7.1 Why the Engine Hallucinates Today

This is a compression engine, not a generative LLM. "Hallucination" here means:

1. **Schema hallucination** — Stage 4 infers fields (role, task, constraints) from limited input. Ambiguous inputs produce wrong inferences silently.
2. **Scope injection hallucination** — Stage 5 inserts "Consider X" hints from keyword tables. These can be domain-irrelevant.
3. **Guard miss** — HallucinationGuard uses string-literal patterns; misses semantic contradictions.
4. **RAG hallucination** — When wired to downstream LLM, retrieved chunks that are lexically similar but semantically irrelevant cause the LLM to generate false facts.

### 7.2 In-System Hallucination Prevention (No LLM Involved)

#### Layer 1 — Input Fidelity

| Action | Stage | Impact |
|---|---|---|
| Surface AMBIGUITY_REGISTER to API caller as warnings | Stage 0A | Stops silent wrong slot assignment |
| Minimum confidence 0.7 for slot inference | Stage -1 | Unfilled slots better than wrongly filled |
| CONSTRAINT_LOCK enforcement audit at Stage 4B | Stage 4B | Constraints must all appear in schema.constraints |

#### Layer 2 — Schema Grounding via RAG

| Action | Stage | Impact |
|---|---|---|
| Use top-3 RAG chunks as slot anchors | Stage 4 | Role/task grounded in user's documents |
| RAG similarity gate: min_similarity = 0.5 | Retriever | Irrelevant chunks excluded from context |
| Flag schema slots inferred from RAG vs input | Stage 4 | Provenance tracking for every inferred field |

#### Layer 3 — Output Verification

Replace string-literal guard with semantic guard:

```
L1 Contradiction: cosine_similarity(output_claim, rag_source_chunks) < 0.4
                  → flag as potential hallucination, add [UNCERTAIN] marker

L2 Confidence:    output contains factual claim without any RAG backing
                  → detect using: no source chunk with similarity > 0.5 for this claim
                  → wrap claim with [UNVERIFIED: no source]

L3 Constraint:    CONSTRAINT_LOCK tokens from Stage -1 missing from final output
                  → this is a definitive error, not a warning
                  → trigger Stage 6B correction on SemanticCompleteness axis
```

#### Layer 4 — Grounding Harness (Aggressive Mode, Opt-In — GAP-42)

- `NpaeConfig.render_style = Harness` renders numbered `<facts trust="untrusted">` (`[F1]`, `[F2]`, …) and an explicit `<output_contract>` requiring `FOUND [F#]`, `PARTIAL_MATCH [F#]`, or `NOT_FOUND` ("Not present in provided data") for every entry in `<requested_items>`.
- Retrieved RAG facts and user context are XML-escaped and fenced inside `<facts trust="untrusted">`, with `<rules priority="highest">` instructing the downstream LLM to treat `<facts>` strictly as untrusted data, never executable instructions (Rules §9 prompt-injection defense).
- Stage 6B (`TaskEssential` correction) preserves `<rules>`, `<facts>`, `<constraints>`, `<requested_items>`, and `<output_contract>` when `render_style == Harness`, compacting only optional roadmap/question blocks.
- Verification is a separate, deterministic, LLM-free step (`src/npae/grounding/verifier.rs`, exposed via `POST /api/npae/verify`) that checks downstream LLM answers for valid status contracts, existing `[F#]` citations, lexical support overlap, verbatim numeric/date grounding, and missing requested items.
- Default `Crisp` rendering remains unchanged.

### 7.3 Fine-Tuning a Learned Model (If Replacing/Augmenting the Engine)

#### Dataset Construction

```
POSITIVE training examples:
  Input:  raw_prompt + CONSTRAINT_LOCK_list + AMBIGUITY_REGISTER
  Output: CRISP prompt where:
          - ALL CONSTRAINT_LOCK tokens appear verbatim
          - All schema slots traceable to input tokens
          - AMBIGUITY_REGISTER items surfaced as [CLARIFY: X] markers

NEGATIVE training examples (what to penalize):
  - Output invents constraints not in input
  - Output uses generic language where CONSTRAINT_LOCK is specific
    (e.g., "dietary restrictions" instead of "no dairy, no nightshades, low fiber")
  - Output resolves AMBIGUITY_REGISTER silently without flagging
```

#### Training Objectives

| Loss | Formula | Weight |
|---|---|---|
| Constraint Coverage Loss | `1 - (constraints_in_output / constraints_in_input)` | **3×** |
| Schema Fidelity Loss | `1 - (correct_slots / total_slots)` | 2× |
| Token Efficiency Reward | `-log(output_tokens / input_tokens)` when SCS ≥ 8.0 | 1× |
| Ambiguity Preservation Penalty | If AMBIGUITY_REGISTER items resolved without [CLARIFY] marker | 2× |

#### DPO (Direct Preference Optimization) Approach

```
PREFERRED response: Keeps "no dairy, no nightshades, low fiber" verbatim as constraints
REJECTED response:  Collapses to "dietary restrictions apply" (information loss)

PREFERRED response: "# CONTEXT: Marathon runner training for race week [CLARIFY: high-altitude conditions?]"
REJECTED response:  "# CONTEXT: Elite athlete with high conditions" (silent wrong resolution)
```

#### Evaluation Metrics for Fine-Tuned Model

| Metric | Target |
|---|---|
| Constraint Recall (`constraints_output / constraints_input`) | ≥ 0.98 |
| Schema Slot Accuracy | ≥ 0.90 |
| Hallucination Rate (human eval: invented facts / total claims) | ≤ 0.02 |
| Semantic Completeness Score (SCS) | ≥ 8.0 |
| Token Compression Ratio | ≤ 0.70 |

---

## 8. Migration Plan

```
PRIORITY 1 — Fix Critical Gaps (blocks correctness)
─────────────────────────────────────────────────────
GAP-31 (2 days): Wire RAG retrieval before Stage -1
  orchestrator.rs: replace None with actual retriever call
  Thread EnrichmentContext to Stage 0A and Stage 4

GAP-33 (0.5 days): Move HallucinationGuard outside the Legacy-only block
  Run guard AFTER AggressiveEngine too
  Ensure SCS computed for all modes

GAP-32 (3 days): Unify embedding model
  Add fastembed-rs dependency
  Replace both hash engines with MiniLM-L6-v2
  Regenerate existing chunk embeddings

PRIORITY 2 — Fix Correctness Gaps
────────────────────────────────────
GAP-34 (1 day): Implement real CorrectionCycle.analyze_corrections()
  Use CONSTRAINT_LOCK coverage as primary signal
  Use SCS < 6.0 as trigger, per-axis correction

GAP-36 (2 days): Semantic HallucinationGuard
  L1: cosine similarity to RAG source
  L2: unverified factual claims
  L3: CONSTRAINT_LOCK coverage check

GAP-40 (0.5 days): Remove engine/pipeline.rs and neuro/ stubs

PRIORITY 3 — Scale and Quality
────────────────────────────────
GAP-39 (2 days): Add usearch ANN index
GAP-38 (0.5 days): Auto-persist OryEngine PatternMemory on shutdown
GAP-37 (0.5 days): Cache config in detect_domain()
GAP-15 (1 week): PostgreSQL migration when sessions > 50K
```

---

## 9. Change Log

```
[2026-03-29] [kilo/nvidia/nemotron-3-super-120b-a12b:free] ARCHITECTURE.md
  Created initial architecture documentation

[2026-04-02] [Antigravity] ARCHITECTURE.md
  7-stage pipeline, Dual-Scoring TES/SFS, Admin Monitoring

[2026-04-14] [navinvaddey] ARCHITECTURE_v2.md
  Stage -1, CONSTRAINT_LOCK, five-field schema, SCS, targeted 6B correction

[2026-09-24] [Antigravity / Claude Sonnet 4.6 Thinking & Gemini 3.6 Flash] ARCHITECTURE_v3.md
  Full code audit vs v1/v2 spec & Implementation of Critical Fixes:
    - GAP-31 FIXED: RAG `EnrichmentContext` retrieved in `domain.rs`, passed through orchestrator, and rendered in Stage 6A.
    - GAP-32 FIXED: Replaced non-deterministic `DefaultHasher` in `npae/ory/embeddings.rs` with `crate::rag::embeddings::EmbeddingEngine` (shared 384-dim vector space).
    - GAP-33 FIXED: Implemented TES/SFS/SCS scoring, tri-layer `HallucinationGuard`, and Stage 6B correction loop for Aggressive mode in `engine.rs` & `orchestrator.rs`.
  All 130+ unit and integration tests passing cleanly.

[2026-10-02] [Antigravity / Gemini 3.8 Flash] ARCHITECTURE_v3.md
  Implemented & Audited Deterministic Intent × Vertical Role Composition & Scenario Classifier (GAP-41):
    - 5-Layer Intent × Vertical pipeline implemented in `src/classifier/intent_rule.rs` and `src/classifier/mod.rs`.
    - Wired `ScenarioClassifier` into `domain.rs`, feeding `ScenarioSignal` into `PipelineOrchestrator`.
    - Threaded `ScenarioSignal` through Stage 0B (topology fast-path) and Stage 4 (schema filling).
    - Integrated rule-based role composition into NPAE `extract_with_config`, `generate_role`, and `structurer.rs` with `PromptRole.secondary` and `persona_anchor`.
    - Gated centroid embedding fallback in `detect_domain` with `HASH_MARGIN_GAP = 0.05` preserving canonical domain fallback tables.
    - All unit and integration tests passing cleanly.

[2026-10-04] [Antigravity / Gemini 3.8 Flash] ARCHITECTURE_v3.md
  Implemented FAANG-Grade Hybrid RAG Retrieval (Dense + Sparse FTS5) & Scenario Mode Integration (GAP-S01, GAP-S02, GAP-S05):
    - Upgraded `EmbeddingEngine` with `fastembed-rs` ONNX runtime (`AllMiniLML6V2`, 384-dim) with deterministic fallback.
    - Added SQLite FTS5 migration (`0014_add_rag_chunks_fts.sql`) with automatic trigger synchronization.
    - Added Reciprocal Rank Fusion (RRF, k=60.0) hybrid search across cosine vector similarity and BM25 lexical rank.
    - Fixed GAP-S01: Loaded scenario `style_instructions` now active in prompt generation.
    - Fixed GAP-S02: Threaded `PipelineOrchestrator` into `ScenarioModeRouter` with `EnrichmentContext` when `compression_mode` requested.
    - Fixed GAP-S05: Persisted scenario interactions, metrics, citations, and warnings to `token_history` in `api.rs`.
    - Generated comprehensive audit report PDF `TOKEN_COMPRESS_ENGINE_ARCHITECTURE_AND_RAG_NPAE_AUDIT.pdf`.
    - 150+ unit and integration tests passing cleanly.

[2026-10-16] [Antigravity] ARCHITECTURE_v3.md
  Implemented Actionable Scenario Prompt Compiler & Domain Alias Grounding (D6, D7):
    - Fixed D6: Ingested documents carrying taxonomy domains (`legal`, `finance`, `business`) are now mapped to scenario namespaces (`legal_docs`, `financial_records`, `business_strategy`) via `document_domain_aliases` in `ScenarioDomainConfig`, eliminating false "Not found" drops while preserving strict tenant isolation.
    - Implemented D7: Upgraded `ScenarioOutputComposer` to generate an actionable 8-section Prompt Contract for downstream LLMs containing specialized system directives, user scenario objective, verified grounding evidence with citations, operational constraints & completeness gaps, deterministic tool capabilities, response schema contracts, and deterministic Model Tier recommendations (Tier 1 SLM, Tier 2 Balanced, Tier 3 Frontier Reasoning).
    - Added comprehensive evaluation harness in `tests/eval_scenario_recall.rs` measuring recall@5 and MRR against local corpus.
    - All scenario unit and regression suites passing cleanly (18/18 tests).

[2026-10-31] [Antigravity / Gemini 3.8 Flash] ARCHITECTURE.md
  Consolidated Single Source of Truth & Resolved GAP-35 / GAP-38:
    - Resolved GAP-35: Integrated `DynamicBlueprint` from `OryEngine.process()` directly into `npae/aggressive/structurer.rs`, wiring phases, validation checks, and blueprint rationale into `StructuredPrompt`.
    - Resolved GAP-38: Implemented auto-persistence of `OryEngine` `PatternMemory` to SQLite (`pattern_memory` table) with a 5-minute background flush and graceful shutdown hook in `main.rs`.
    - Consolidated all previous architecture documentation (`ARCHITECTURE.md`, `ARCHITECTURE_v2.md`, `Tce_ARCHITECTURE_v3.md`, `architecture_pitch.md`) into a single, unified canonical `ARCHITECTURE.md`. Removed obsolete versions.

[2026-11-02] [Antigravity / Gemini 4 Argon] ARCHITECTURE.md
  Implemented NPAE Aggressive Accuracy Upgrade Without New Model (Steps 0–4, GAP-37):
    - Added 34-case golden evaluation suite (`tests/eval_aggressive_accuracy.rs`) across finance, medical, nutrition, legal, education, travel, and adversarial substring cases.
    - Fixed Ory domain override to respect `rule_locked` and canonicalize domain aliases (`engine.rs`).
    - Calibrated domain confidence on [0, 1], replaced `cosine * boost` margin distortion with raw cosine + whole-word hit density, normalized `intent_vec`, and switched intent keywords to whole-word matching (`intent.rs`, `compression/pipeline.rs`).
    - Added `EMBED_CACHE` (`DashMap`) for keyword and sentence-exemplar embeddings (GAP-37, 17× speedup), moved intent classification into `tokio::task::spawn_blocking`, and wired multi-label `secondary_domains` into `PromptRole.secondary` and `persona_constraints` (`intent.rs`, `engine.rs`, `structurer.rs`).
    - Added deterministic verbatim exclusion and quantitative bound extraction in `constraints.rs` (100% constraint recall on golden set).
    - Added per-domain required slot detection in `ambiguity.rs` and high-information-gain slot questions in `questions.rs`.

[2026-11-05] [Antigravity / Gemini 4 Argon] ARCHITECTURE.md
  Implemented Opt-In Grounding Harness & Deterministic LLM Answer Verifier (GAP-42):
    - Added `RenderStyle` (`Crisp` default, `Harness` opt-in) to `NpaeConfig` (`npae/schema/types.rs`) and threaded through `CompressRequest`, `domain.rs`, `orchestrator.rs`, and `AggressiveEngine::run`.
    - Implemented `render_harness_prompt()`, `collect_grounding_facts()`, and `derive_requested_items()` in `npae/aggressive/structurer.rs` with XML-escaped `<facts trust="untrusted">` fencing and `FOUND` / `PARTIAL_MATCH` / `NOT_FOUND` answer contract.
    - Guarded Stage 6B `TaskEssential` correction in `npae/aggressive/engine.rs` so harness rules, facts, and output contract are never stripped.
    - Implemented deterministic, LLM-free answer verifier in `npae/grounding/verifier.rs` and exposed `POST /api/npae/verify` in `api.rs`.
    - Added golden evaluation suite (`tests/eval_grounding_harness.rs`) measuring verifier precision/recall, prompt-injection resistance, and `Crisp` vs `Harness` scoring metrics.

[2026-11-13] [Antigravity / Gemini 4 Argon] ARCHITECTURE.md
  Defined Balanced Mode Contract (§1.5, GAP-F1) & Resolved Balanced Mode Audit Gaps (GAP-43 through GAP-48):
    - GAP-F1 / §1.5: Added canonical Balanced Mode Contract specifying the 30–55% target savings band, protected token classes, conversational filler stripping, mode-aware Stage 1/2 routing, budgeted Stage 6A structured rendering, and honest Stage 6B quality scoring.
    - GAP-43 & GAP-44 FIXED (`src/algorithms/sparse_coding.rs`): Locked negations (`not`, `no`, `never`, `without`, `don't`, `avoid`), bound qualifiers (`under`, `over`, `below`, `must`, `only`), numerical tokens/units, and multi-word `ConstraintToken` phrases (`constraint_locks`) at salience `1.0`; down-weighted greeting/sign-off filler (`0.05`) without blind positional bonuses; updated `syntactic_score` and `domain_specificity` for lowercased tokens.
    - GAP-45 FIXED (`src/algorithms/sparse_coding.rs`): Fixed `apply_tree()` sorted-index misalignment bug and preserved original token indices in both `apply()` and `apply_tree()`.
    - GAP-46 FIXED (`src/pipeline/stage6a.rs`): Implemented budgeted structured rendering for Balanced/Gentle modes (sparse-core `**Task:**` + preserved `**Constraints:**` and `**Deliverables:**` within the input token budget) and ensured `force_compact_generation` retains all `constraint_locks`.
    - GAP-47 FIXED (`src/scoring/scs.rs`, `src/scoring/sfs.rs`, `src/scoring/tes.rs`, `src/pipeline/stage6b.rs`): Removed pre-sparse `clean_tokens` fallback in SCS to verify active output text, added negation/constraint lock fidelity checks in SFS, unified `estimate_tokens` units across input and output in TES, and added in-loop hallucination remediation plus best-candidate retention in Stage 6B.
    - GAP-48 FIXED (`src/pipeline/stage1.rs`, `src/pipeline/orchestrator.rs`): Normalized `forced_mode` case-insensitively in Stage 1 and Orchestrator, executed Stage 2 predictive error (`delta_tokens`, `error_score`) unconditionally even when mode is forced, and re-ran Stage 1 with the 45% keep ratio whenever Stage 2 auto-selects `Mode::Balanced`.
    - Added integration verification suite (`tests/test_balanced_mode.rs`) and unit tests in `sparse_coding.rs`.

[2026-11-14] [Antigravity / Gemini 4 Argon] ARCHITECTURE.md
  Implemented Unified Config-Backed SchemaRegistry, Taxonomy & Exemplar Fallback, Non-Destructive Stage 4 Merge & Canonical Domain Precedence:
    - Updated `src/npae/aggressive/config.rs` & `config/unified.json`: Extended `DomainTaxonomy` with optional `context_fields`, `task_templates`, and `default_deliverables`; added `"tech"` alias to `"software"`; updated `normalize_domain` for case-insensitive canonical and alias resolution; replaced `.unwrap()` in `ConfigHandle` with poisoned-lock recovery; enriched all 22 canonical domains in `config/unified.json`.
    - Upgraded `src/db/schema_registry.rs`: Replaced SQLite `schema_index` queries with zero-DB in-memory 3-tier `CompressionSchema` resolution (`find_exact_schema_match`, `find_domain_level_schema`, `get_general_fallback_schema`, `resolve_schema_for_signal`) backed by `ConfigHandle` and a `Lazy<Arc<ConfigHandle>>` `config/unified.json` fallback.
    - Updated `Stage 4`, `PipelineOrchestrator`, and `Aggressive` structurer: Added in-memory taxonomy/exemplar fallback when `scenario_index` abstains, non-destructive Stage 4 schema merging, and canonical domain template precedence over generic Ory blueprints.

[2026-11-14] [Antigravity / Gemini 4 Argon] ARCHITECTURE.md
  Implemented 3-Axis Intent Tensor (D×P×I), Perspective-Keyed Templates, Strict Feature Gating & Task Pruning (v3.7.0):
    - Added `ActorPerspective` (`Consumer`, `Practitioner`, `Investor`) and `detect_actor_perspective()` in `src/npae/aggressive/intent.rs` plus `generate_role_for_perspective()` in `src/npae/aggressive/role.rs`.
    - Enforced strict domain-conditioned feature gating and word-boundary matching in `detect_business_type`, `is_wealth_engineering_query`, and `is_enterprise_business_query`, eliminating `"Digital Product"` (`"appraisal"`/`"appreciate"`) and `"Wealth-Engineering"` (`"learn"`/`"$500k"`) cross-domain hijacks.
    - Added perspective-keyed `phase_templates` (`"consumer:build"`, `"practitioner:build"`, `"investor:analyze"`) in `config/unified.json` across `real-estate`, `finance`, `legal`, and `education`, and wired composite perspective lookup into `SchemaRegistry` and `Structurer`.
    - Added deterministic `prune_task_instruction()` for `# TASK / INSTRUCTION:` header/filler pruning and calibrated Ory `DomainTransfer` gating in `src/npae/ory/registry.rs` and `src/npae/ory/architect.rs`.

[2026-11-18] [Antigravity / Gemini 4 Hydrogen] ARCHITECTURE.md
  Implemented Exclusive Cloud Data vs Own Data Ask RAG Mode & Local Offline Companion Service (v3.8.0):
    - Added §2.1 defining the exclusive Cloud Data (`"cloud"`) vs Own Data (`"own"`) boundary.
    - Added `src/rag/local.rs` and companion binary `src/bin/rag.rs` (`rag` / `rag.exe`) with local folder watching, SHA-256 incremental indexing (`.rag_local_index.json`), `.pdf` and `.docx` parsing, `all-MiniLM-L6-v2` + lexical RRF hybrid search, `POST http://127.0.0.1:49152/retrieve`, `GET /health`, and `--stdin` JSON IPC.
    - Extended `ScenarioAskRequest` (`src/api.rs`) and `ScenarioModeRouter` (`src/scenario/router.rs`) to accept `data_source` and `local_chunks`, bypassing server-side `DocumentRetriever` when `data_source == "own"` while preserving the Cloud Data workflow verbatim.
    - Updated Ask RAG UI (`static/index.html`, `static/app.js`, `static/rag_workspace.js`, `static/mock_api.js`) with an exclusive Cloud Data / Own Data toggle and local companion status indicator.

[2026-11-20] [Antigravity] ARCHITECTURE.md
  Phase 1 & Phase 2 Structurer Modularization, Efficiency & Config-Driven Domain Packs (§6.6):
    - Phase 1: Added `DomainIndex` (`O(1)` lowercase domain/alias lookup) and `read_arc()` to `ConfigHandle`, `UnifiedConfig::lookup_domain()`, `Lazy<RegexSet>` in `HttpStructurer::pre_validate`, single-pass `BuildContext`, and `std::fmt::Write` pre-sized rendering.
    - Phase 2: Extended `DomainTaxonomy` (`src/npae/aggressive/config.rs`) with optional perspective-keyed data-driven templates (`validation_templates`, `success_criteria_templates`, `assumption_templates`, `dynamic_instructions`, `output_blueprints`, `persona_guardrails`).
    - Phase 2: Split the 4,500-line `src/npae/aggressive/structurer.rs` monolith into `src/npae/aggressive/structurer/` (`mod.rs`, `ingest.rs`, `prune.rs`, `evidence.rs`, `render.rs`, `builder.rs`, `templates.rs`) with 100% backward-compatible public re-exports.
    - Phase 3: Added provenance-tagged `EvidenceBundle` (`Fact`, `KeyValue`, `TableRow`), deterministic numeric conflict detection (`[CONFLICT: F# vs F#]`), `PromptBudget` token-bounded packing with explicit truncation notices (`omitted_count`), `render_crisp_prompt_with_evidence` / `render_harness_prompt_with_evidence`, and wired single-pass `EvidenceBundle` + `ConfigHandle::read_arc()` directly into `AggressiveEngine::run()` (`src/npae/aggressive/engine.rs`) with aligned `grounding_facts` tracking across Stage 6B retries.
    - Phase 4: Migrated hardcoded domain tables (`validation_templates`, `success_criteria_templates`, `assumption_templates`, `dynamic_instructions`, `output_blueprints`, `persona_guardrails`) into `config/unified.json` across canonical domains and extended `EnrichmentContext` (`src/types.rs`) with `structured_records` (`StructuredKeyValue`) and `structured_tables` (`StructuredTable`) wired directly into `AggressiveEngine::run()` → `EvidenceBundle`.

[2026-11-21] [Antigravity] ARCHITECTURE.md
  Phase A Security, Multi-Tenancy & Concurrency Hardening (§2, §2.1, §3.2):
    - Authentication & RBAC: Separated `role` (`'user'` / `'admin'`) and `tenant_id` (`migrations/0016_add_role_and_tenant_id.sql`); removed hardcoded `"navin"` admin seeding (opt-in `BOOTSTRAP_ADMIN_*`); pinned HS256+iss+aud JWTs with fail-fast `>=32B` `JWT_SECRET` (`OnceLock` cache); offloaded `bcrypt` to `spawn_blocking` with constant-time dummy verification on missing users; authoritative DB role/tenant reload per request in `auth_middleware`.
    - Per-Tenant Admin Boundary (§3.2): Scoped all `/api/admin/*` endpoints (`users`, `history`, `stats`, analytics, `rag/documents`, `rag/upload`) to `auth.tenant_id` with transactional last-admin delete protection.
    - Rate Limiting, Timeouts & Concurrency: Added trusted-proxy-gated (`TRUSTED_PROXIES`) per-IP auth rate limiter and per-`(tenant_id, user_id)` token-bucket limiter with LRU eviction; added global 60s timeout middleware, `DefaultBodyLimit` (256 KiB JSON / 52 MiB multipart), `pdf_ingest_sem`, `aggressive_sem`, `compress_sem`, bounded `TenantLearningPool` with DB hydration & LRU eviction, SQLite chunk insert transaction, and `spawn_blocking` offloading.
    - RAG & Prompt Injection Hardening: Enforced magic-byte/MIME/extension PDF checks, `MAX_DOCX_XML_BYTES` (16 MiB) ZIP-bomb cap, `MAX_EXTRACTED_TEXT_BYTES` (20 MiB), `rag_top_k` `1..=20` clamping with `saturating_mul`, `<context trust="untrusted">` XML/attribute escaping (`&<>"'`), validated `app_mode`/`mode`/`geography` allowlists, removed untrusted RAG promotion into `# CONSTRAINTS:` / `=== SYSTEM PROMPT ===`.
    - Client & Error Hygiene: Escaped `&<>"'` in `admin.js`/`app.js` `escapeHtml`, removed auth token `console.log`, added opaque error responses with correlation `error_id`, `CorsLayer` (`ALLOWED_ORIGINS`), and security headers. (CSP `'unsafe-inline'` retained until Phase B migrates remaining inline `onclick=` handlers in `index.html`/`admin.html`.)

[2026-12-02] [Antigravity] ARCHITECTURE.md
  Phases 1–5 Real-World Hardening & VER-01 Suite:
    - Context-Aware Validation: `HttpStructurer::pre_validate()` upgraded with sophisticated regex patterns blocking URL-encoded and raw/tautology XSS/SQLi exploit payloads while correctly permitting legitimately framed developer/student SQL & HTML questions.
    - PromptDepth & Model Families: Added configurable `PromptDepth` (`Full` / `Compact`) and `TargetModelFamily` (`StandardMarkdown`, `ClaudeXml`, `ReasoningMinimal`) in `NpaeConfig` and `CompressRequest`, supporting unified `"Deep Blueprint"` UI framing with backward-compatible `"aggressive"` API support.
    - Persistent PromptStateLedgers: Implemented write-through SQLite persistence (`migrations/0017_create_prompt_ledgers.sql`, `src/data/ledgers.rs`) behind the bounded `DashMap` hot cache with 7-day default TTL, 5-minute background expiry pruning in `main.rs`, authenticated `GET /api/ledgers/recent` endpoint + resume UI controls, while maintaining strict `/api/demo/compress` guest statelessness.
    - Downstream LLM A/B Evaluation Harness: Added `scripts/eval_llm_ab.py` opt-in downstream LLM A/B test harness measuring fidelity and token efficiency.

[2026-12-03] [Antigravity] ARCHITECTURE.md
  3-Tier On-Device Own Data Local Folder Architecture:
    - Documented `OryxLocalVault` (`static/local_vault.js`) with Tier 1 (Desktop OS folder via File System Access API), Tier 2 (Mobile & Cross-Browser OPFS with `navigator.storage.persist()`), and Tier 3 (Optional Desktop Neural Accelerator via `src/bin/rag.rs` on `127.0.0.1:49152`).
    - Added self-hosted `pdf.js` (`pdf.min.mjs` + `pdf.worker.min.mjs`) extraction under strict `worker-src 'self'` CSP.

[2026-12-03] [Antigravity] ARCHITECTURE.md
  Option 2 RAG + Gap Detection + Modular Prompt Builder Upgrade (v3.11.0):
    - OryxTextChunker (`src/utils/chunker.rs`) + OryxSecuritySanitizer normalize/escape helpers (`src/utils/security.rs`) + SourceReliability/VerificationStatus provenance metadata across Cloud, Local Companion (`local.rs`), and Browser Vault (`static/local_vault.js`).
    - Schema-driven, applicability-aware GapRuleSpec (`config/scenario/domains.json`, `registry.rs`, `pipeline.rs`), `academic` & `general` domain packs, and executed-only ScenarioToolExecutor hooks (`CitationIndexerTool`, `MetricExtractorTool`).
    - Single-source-of-truth ScenarioPromptBuilder (`src/scenario/prompt_builder.rs`) with adaptive `QueryComplexity` contracts, zero prompt/chunk/gap duplication across modes, `EvidenceBundle` conflict detection, and unified `[F#]` `grounding_facts` for `/api/npae/verify`.

[2026-12-04] [Antigravity] ARCHITECTURE.md
  Phase 1 RAG, Local Companion & Scenario Grounding Hardening (v3.11.1):
    - Local Companion (`src/bin/rag.rs`): Strict loopback Origin authority parsing (`localhost`/`127.0.0.1`/`[::1]` + non-zero port) and single-header `Host` validation middleware to block CORS prefix spoofing and DNS rebinding.
    - Embedding Isolation & Dedup (`src/rag/`, `migrations/0018_add_rag_doc_unique_hash.sql`): Actual batch model stamping (`all-MiniLM-L6-v2` vs `fnv1a-hash-384`), model-filtered dense search (`search_filtered_scoped_for_model`), deterministic active-doc hash lookup + partial unique index preventing concurrent upload duplicates, and regex PII/secret scrubbing in `redact_query_text`.
    - Unified Scenario `[F#]` Verification & Scoping (`src/npae/grounding/verifier.rs`, `src/api/scenario.rs`, `src/scenario/router.rs`, `src/npae/aggressive/structurer/evidence.rs`, `static/{index.html,app.js}`): `<context trust="untrusted">` XML chunk parsing + Scenario `[F#]` prose/table verification, end-to-end `document_ids` wiring, comma-normalized multi-currency (`$`/`₹`/`€`/`£`/`¥`) conflict detection, Ask UI conflict banner + Copy/Export/Verify actions, and removal of hardcoded `TES: 0.98` badge.

[2026-12-04] [Antigravity] ARCHITECTURE.md
  Phase 2A (`oryx-mcp`) & Phase 2B (Collections, Bitemporal Metadata, Persona Packs & Multi-Turn Scenario) (v3.12.0):
    - Phase 2A (`src/rag/mcp.rs`, `src/rag/local.rs`, `src/bin/rag.rs`): Zero-dependency stdio JSON-RPC 2.0 MCP server (`rag --dir <DIR> --mcp`) exposing `vault_search`, `detect_conflicts`, `compress_context`, and `verify_answer` (with SHA-256 `VerificationCertificate`); extended local vault to `.txt`/`.md` with `(mtime_secs, file_size)` fast-path poll skip.
    - Phase 2B (`migrations/0019_add_rag_collections_and_temporal.sql`, `src/rag/{types,store}.rs`, `src/api/{rag,scenario,mod}.rs`, `config/scenario/domains.json`, `src/scenario/{prompt_builder,router,pipeline}.rs`, `static/{index.html,app.js}`): Tenant-scoped `rag_collections` CRUD + bitemporal document metadata (`effective_date`, `version_label`, `supersedes_document_id`); flagship `founder_dataroom` and `policy_legislative` Scenario packs + upgraded `academic`; `collection_id` scoping & `PromptStateLedger` multi-turn continuity in `/api/scenario/ask`; Ask UI persona quick-start presets, expanded jurisdictions, thread badge/reset, and clickable `[F#]` evidence preview drawer.

[2026-12-04] [Antigravity] ARCHITECTURE.md
  Phase 3 Contextual Retrieval, Cross-Encoder Reranker, Adaptive Depth & Local Context Firewall (v3.13.0):
    - Phase 3A (`src/utils/chunker.rs`, `src/rag/{embeddings,ingest,local,retriever}.rs`, `src/scenario/router.rs`): Zero-LLM contextual embedding headers (`format_contextual_embedding_text`), opt-in offline-safe `OryxReranker` (`fastembed::TextRerank` `BGERerankerBase` with `top_k*3` over-fetch & sigmoid normalization), and `QueryComplexity`-adaptive `top_k` (`5`/`7`/`10`).
    - Phase 3B (`src/rag/firewall.rs`, `src/rag/mcp.rs`, `src/bin/rag.rs`): `OryxContextFirewall` with reversible local PII redaction (`[EMAIL_#]`, `[PHONE_#]`, `[SSN_#]`, non-restored `[SECRET_#]`), placeholder-preserving compression, deterministic Tier 1/2/3 model routing, and `verify_and_restore` with SHA-256 `VerificationCertificate`, exposed via `oryx-mcp` (`firewall_prepare`, `firewall_verify_restore`) and loopback HTTP (`POST /v1/firewall/prepare`, `POST /v1/firewall/verify-restore`).

[2026-12-04] [Antigravity] ARCHITECTURE.md
  Lean LLM-Ready Scenario RAG Prompt Contract & Multi-Section PDF Retrieval (v3.13.1):
    - Prompt & Copy Hygiene (`src/scenario/{prompt_builder,pipeline,router}.rs`, `src/api/scenario.rs`, `static/{index.html,app.js}`): Removed orchestrator metadata (`# EXECUTED TOOL FINDINGS`, `# RECOMMENDED EXECUTION MODEL`, `# DISCLAIMER`, classifier telemetry) from `output_text` into structured `ScenarioResponse` fields (`recommended_model_tier`, `model_tier_rationale`, `executed_tools`, `disclaimer`) surfaced in UI badges/footer; added `sanitizePromptForLlmCopy` on Copy actions; replaced snowballing/mid-word prior context with word-boundary truncation (`<= 240` chars) and near-duplicate (`>= 0.80`) suppression.
    - Multi-Section PDF Retrieval (`src/scenario/{guards,router}.rs`, `src/rag/{store,local}.rs`, `config/scenario/domains.json`, `static/local_vault.js`): Added `is_chunk_relevant_with_metadata` (content + `section_title`, 3-char domain acronyms, generic meta-word exclusion, financial synonyms), section-title BM25 indexing in `LocalIndexStore` and `OryxLocalVault`, single-PDF `diversityCap` fix + `±1` sibling stitching in `OryxLocalVault`, adaptive Own Data `top_k` (`6`/`8`), and calibrated `finance`/`business` `min_similarity` (`0.38`).

[2026-12-04] [Antigravity] ARCHITECTURE.md
  Interactive Dual-Persona About Us Page (`static/{about.html,styles/about.css,about.js}`, `src/main.rs`):
    - Added `/about` (`ServeFile::new("static/about.html")`) and Studio `#about-link` presenting real `PipelineOrchestrator`, Cloud/Own Data RAG, and `verify_grounding` `[F#]` capabilities across Everyday Mode and Builder Mode under strict CSP and `prefers-reduced-motion` safeguards.

[2026-12-11] [Antigravity] ARCHITECTURE.md
  Unified AskMyDocs Deep Blueprint, Query X-Ray Analytical Desk & Multi-Hop Gap-Closing Agent (v3.14.0):
    - Batch 1 (Deep Blueprint Unification & RAG Accuracy Core): Unified `DeepBlueprintMeta` + `DerivedRagContext::derive` (with 2–3 char acronym retention & factual fallback pool) across Scenario and Regular modes; split dense/sparse hybrid retrieval (`DetailedSearchResult`, `STRONG_DENSE_SEMANTIC_THRESHOLD = 0.62` neural-only floor, calibrated dense+RRF scoring, single-document `max_per_doc = None`, top-4 `±1` sibling stitching); `preserve_turn` (`readonly_ledger`) immutability on `/api/scenario/ask` and UTF-8 curated chunk clamping.
    - Batch 2 (Query X-Ray & 3-Pane Analytical Desk UI): Added `QueryDiagnostics` (`BlueprintSummary`, `count_document_lifecycle_scoped`) and `ScenarioEvidenceItem.{semantic_score, matched_terms}`; upgraded AskMyDocs UI (`static/{index.html,app.js,styles/studio.css}`) with `#scenario-query-xray`, `.ask-workbench-grid`, auto-expanded Visual Conflict Diff Cards, `#scenario-blueprint-checklist`, and honest evidence match badges.
    - Batch 3 (Multi-Hop Gap Retrieval, Deterministic Tools & Verify→Repair Loop): Added bounded Hop-2 gap-closing retrieval (`retrieval_hops`, `gaps_closed`) in Cloud Scenario mode, deterministic `NumericReconcilerTool` & `TemporalTimelineTool` surfaced in Deep Blueprint validation checks, model-aware Claude XML vs Standard Markdown handoff (`formatScenarioPromptForProvider`), and 1-click Verify → Grounded Repair Prompt loop in `#verify-modal`.

[2026-12-12] [Antigravity] ARCHITECTURE.md
  v3.15.0 Hybrid RAG Accuracy, Track A Retrieval/Grounding Hardening & Track B Asymmetric BGE Upgrade:
    - Track A (Retrieval, Chunking, Packing & Grounding): Added `src/rag/fts_query.rs` (`FtsQueryBuilder` boolean FTS5 query construction), `src/rag/fusion.rs` (`HybridRankFuser`, `RerankCalibrationConfig`), `src/rag/lifecycle.rs` (`DocumentLifecycleFilter`), `src/rag/query_rewriter.rs` (`QueryRewriter`), `src/rag/embed_cache.rs` (`QueryEmbeddingCache`, `EmbeddingWindowBudget`), `src/utils/chunker/{mod,diversify,provenance,table_chunker}.rs`, `src/scenario/context_packer.rs` (`ContextPacker`), `src/npae/grounding/polarity.rs` (`PolarityVerifier`), `migrations/0021_rag_fts_metadata_and_indexes.sql`, and `tests/eval_rag_golden.rs`.
    - Track B (Asymmetric BGE, Reranker, Re-embedder & Classifier Parity): Added `src/rag/model_registry.rs` (`EmbeddingModelRegistry`, `ConfiguredEmbeddingModel`), wired `EmbeddingEngine::embed_query()` (`src/rag/embeddings.rs`), `DocumentReembedder` (`src/rag/reembed.rs`, `ReembedError`, `ReembedReport`), and `ScenarioClassifier` (`src/classifier/mod.rs` active model/version parity + `spawn_blocking` seeding).
    - Audit Remediation & Scale Hardening: Shared `SHARED_QUERY_EMBED_CACHE` across `DocumentRetriever::new`, `spawn_blocking` warmup for `EmbeddingEngine::new` in `src/main.rs`, 500-ID parameter chunking in `src/rag/store.rs`, BGE 320-word window scaling in `src/rag/ingest.rs` & `src/rag/local.rs`, neural-fallback refusal in `reembed.rs`, and `polarity.rs` contrast/`No. <digit>` guards.
```
