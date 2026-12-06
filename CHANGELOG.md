# Changelog

## 0.3.0 — 2026-12-06

Codebase-wide architectural slimming (`-51.56%` tracked code: `47,806 → 23,159` lines across backend, frontend, scripts, MCP servers, and tests) with zero feature loss, zero performance regression, DeepSeek Render deployment default, and end-to-end live browser verification.

### Zero-regression codebase halving (`-51.56%`)

- Streamlined backend (`app/**/*.py`: `16,867 → 9,910` lines, `-41.2%`) and MCP servers (`176 → 112` lines) while keeping 100% parity on all 17 ORM tables, 95 `Settings` fields, 45 OpenAPI paths, 38 `WorkflowState` keys, all 3 calibration fingerprints (`evidence-calibration.json`, `evidence-calibration.api.json`, `jev-evidence-calibration.json`), and single-thread Milvus executor affinity: added declarative `error_route_class`, unified `_plan_gemini_retry`, inherited `TurnUnderstanding(ResolvedQuestion, IntentDecision)` + `_run_reviewed_structured`, unified `_resume_pending`, shared `run_background_structured` for summaries/titles, unified single-flight `_TimedLruCache.get_or_load`, and data-driven Milvus schema/collection registration.
- Consolidated frontend (`app/static/`: `11,183 → 4,203` lines, `-62.4%`, reducing `/` first-load payload by `22.4%` from `111.8 KB` to `86.7 KB` and 7-page total payload by `20.7%`): merged shared console styles into `console.css` (`-79.9%` CSS), deduplicated HTML templates (`-45.2%` with 100% DOM parity), expanded `window.PawHelpOperations` in `operations-base.js`, and unified `runStreamTurn` + `createModalForm` in `chat-app.js` under strict CSP (`0` violations).
- Streamlined CLI/automation scripts (`scripts/`: `3,787 → 1,836` lines, `-51.5%`, shared `scripts/_common.py`) and consolidated overlapping test files into cohesive high-seam parameterized suites (`tests/`: `13,937 → 5,233` lines, `67 → 34` files, `-62.5%`), speeding CI quality gates by `1.8x–2.4x` and full `pytest` wall time by `22.4%` (`189.2s → 146.8s`) while preserving controlled A/B E2E SSE latency parity (`1%–16%` lower overhead).

### Deployment & UI fixes

- Switched `render.yaml` default chat provider to DeepSeek (`https://api.deepseek.com/v1`, `deepseek-v4-flash`) for stable hosted demo inference without Google AI Studio prepayment credit depletion.
- Fixed a `.message-feedback` DOM regression in `app/static/chat-app.js` where passing `null` to `replaceChildren()` rendered literal `"null"` before voting, added browser regression assertion #15 in `tests/browser/markdown_assertions.js` (`18` total CSP browser assertions), and verified all 6 buyer and operator workflows live on Render.

## 0.2.2 — 2026-12-06

Revision-scoped multi-tier caching (103x faster hot knowledge TTFT), zero-LLM deterministic fast paths, fail-closed speculative evidence-generation overlap, and fused multi-turn understanding.

### Multi-tier caching & deterministic fast paths

- Added `app/knowledge/fast_cache.py` outside `SCORING_SOURCES` (keeping both local and API `scoring_fingerprint` calibration contracts byte-identical): `CachedEmbedder` (per-string partial-batch embedding reuse), `CachedQueryPlanner` (zero-LLM short-circuit for canonical policy subqueries plus single-flight coalescing), `CachedKnowledgeSearch`, and L1 `KnowledgeAnswerCache` for verified stateless knowledge replies.
- Wired `KnowledgeRevisionTracker` invalidation callbacks into every `KnowledgeAdminService` write path (`ingest_markdown`, `create_manual`, `update_chunk`, `delete_chunk`, `sync_materials`, `vectorize_pending`, and flywheel publish) so any knowledge mutation instantly clears stale L1/L2 cache entries. Live benchmark on repeated knowledge questions dropped median TTFT from `6.534s` to `0.063s` (`103.5x` faster, min `53.7ms` / `121.7x`) while preserving `[n]` citations and full MySQL persistence.
- Added `app/workflow/fast_path.py` with a zero-LLM deterministic fast path for unambiguous greetings (`~59–89ms` median TTFT), skipped 4 empty Turn-1 history/checkpoint DB lookups on brand-new conversations (`PreparedTurn.is_new_conversation`), memoized `ConversationMemory.for_tools()` tool-schema token budgets, switched LangGraph streaming to `durability="async"`, and parallelized hosted API embedder/reranker warm-up.

### Cold-path concurrency & speculative overlap

- Overlapped Turn-1 clear knowledge retrieval and tool-resource prefetch concurrently with `classify_intent` (`~3ms` retrieval wait after classification on live out-of-scope and knowledge turns) and converted general-policy `expand_queries` into adaptive fallback (zero LLM expansion when direct retrieval already passes Stage-1 `EvidenceGate`, automatically expanding only on Stage-1 misses).
- Added fail-closed `SpeculativeGeneration` (configurable via `SPECULATIVE_GENERATION_ENABLED`) to overlap Stage-2 `EvidenceSufficiencyChecker` with buffered answer generation: approved turns flush pre-generated tokens immediately to SSE, while refused turns cancel and discard buffered tokens with zero leakage (`100%` clean refusal verified in unit and live runs). Live order-bound policy resume (`#1001`) median TTFT improved `2.13x` over `v0.2.1` (`3.914s → 1.838s`, `9.32x` cumulative speedup from `17.134s`).
- Added fused multi-turn `TurnUnderstanding` / `understand_turn` (configurable via `FUSED_TURN_UNDERSTANDING_ENABLED`, verified against Gemini's strict 8-key `FunctionDeclaration` schema) to combine reference resolution and intent classification into a single structured LLM call on follow-up turns, plus deterministic subqueries for delivered-order return follow-ups.

## 0.2.1 — 2026-12-02

Live SSE token streaming, 4.38x order-policy TTFT speedup, order-grounded policy evaluation, full-stack Docker Compose profile, and animated showcase documentation.

### Streaming performance & workflow grounding

- Streamed knowledge and order-policy replies token-by-token over SSE (`astream` with buffered `[ACTION:...]` control-tag stripping), added a live client-side elapsed/TTFT/total telemetry badge (`⚡ 首字 / 总耗时`), disabled default hidden reasoning overhead (`MODEL_THINKING_ENABLED=false`), and bypassed single-clause LLM question splitting on order-bound policy turns via `ContextAwareQuestionSplitter` and batched `supports_batch_search` retrieval (order-selection resume median TTFT `17.13s → 3.91s`, `4.38x` faster).
- Grounded order-bound return, exchange, and after-sales policy turns with prefetched `query_order` fulfillment facts so eligibility answers reflect the buyer's actual order status (delivered, in-transit, or unshipped) rather than generic policy text alone.

### Deployment, consoles & documentation

- Added an opt-in `app` service under `profiles: ["full"]` in `compose.yaml` (`docker compose --profile full up -d --build --wait`) for single-command 5-container full-stack startup (`mysql`, `etcd`, `minio`, `milvus`, `app`) with hosted BGE retrieval defaults (`CONTAINER_RETRIEVAL_BACKEND=api`), internal proxy bypass, and `/health` readiness gating.
- Hardened public demo privacy and operator console UX: redacted visitor raw prompts on `/review` until admin unlock, wired configurable Langfuse console links and Gemini Flash/Flash-Lite token pricing on `/observability`, committed `RoBERTa-wwm-ext` topic-classifier evaluation artifacts so `/topics` renders out of the box on cloud deploys, and added an end-to-end live verification harness (`.agents/skills/verify-pawhelp`) plus AST/lexer zero-comment enforcement in `scripts/check_sources.py`.
- Redesigned `README.md` with a custom animated SVG emblem (`docs/images/logo.svg`) and multi-act animated WebP product showcases (`docs/images/hero-showcase.webp`, `docs/images/flywheel-showcase.webp`).

## 0.2.0 — 2026-12-01

Public cloud deployment, hosted BGE retrieval backend, Gemini 3 compatibility, and console UX polish.

### Cloud deployment, retrieval & model compatibility

- Added hosted `BAAI/bge-m3` embedding and `BAAI/bge-reranker-v2-m3` reranking backend (`RETRIEVAL_BACKEND=api`) with an isolated SHA-256 `scoring_fingerprint` and independently calibrated `EvidenceGate` artifact (`config/evidence-calibration.api.json`, threshold `0.221`, `0/24` hold-out unsafe accepts, `0.95` recall), preserving byte-identical local inference (`0.174`).
- Added Google AI Studio OpenAI-compatible adapter (`_CompatibleChatOpenAI` for `gemini-3.8-flash` / `gemini-2.5-flash`) with strict 8-key `FunctionDeclaration` schema sanitization, Gemini 3 `thought_signature` multi-turn tool-call support, retired-model auto-upgrade, and concurrency-safe `503` high-demand failover to Flash-Lite models.
- Added public deployment guards and cloud connectors: rightmost-IP proxy-safe `ChatRateLimiter` (`per-minute`, `per-day`, and global daily caps), `PUBLIC_DEMO_READONLY` (`403` on unauthenticated mutations while keeping evaluation/knowledge dashboards readable), managed Milvus `MILVUS_TOKEN`, automatic TiDB Cloud `certifi` TLS setup, slimmed `Dockerfile` and Render Free Python Blueprint (`render.yaml` + `requirements-deploy.txt`, ~371 MiB full-stack RSS), and demand-driven `context-status` polling so idle instances spin down cleanly.

### Storefront, consoles & documentation

- Redesigned all 6 web consoles (buyer chat, `/rag-eval`, `/observability`, `/kb`, `/review`, `/topics`) with unified Soft Neo-Brutalist styling, a buyer/operator portfolio switcher bar, per-visitor seeded order cards (`/v1/orders`), and refreshed `2x` Retina screenshots.
- Rewrote `README.md` in plain developer Chinese with explicit scope boundaries around synthetic demo data and dataset-bound thresholds.

## 0.1.0 — 2026-11-17

Initial open-source preview release of **PawHelp**.

### Conversation & workflow

- LangGraph customer-support state machine combining deterministic pre-routing
  (`resolve_reference → classify_intent → plan_route`) with full-corpus knowledge
  retrieval or a controlled tool agent over incremental SSE delta streaming.
- Two-stage resumable graph interrupts (`select_order` for ambiguous order selection
  and `confirm_ticket` bound to `proposal_id` for ticket confirmation) persisted via
  the SQLite checkpointer across restarts; prefetched orders are injected directly as
  the opening `query_order` call/result pair (saving one model round and one duplicate
  lookup).
- Immutable three-layer session memory (`MODEL_CONTEXT_WINDOW=65536`,
  `MODEL_MAX_OUTPUT_TOKENS=1024`) with protocol-safe tool-pair trimming, intermediate
  tool-result compaction, asynchronous segmented summaries with Chinese-numeral
  equivalence guards and failure backoff, anti-fabrication guards on order-number
  rewrites, and one-shot background sidebar titles.
- Split lightweight structured nodes onto `create_fast_chat_model` (15 s timeout,
  `max_retries=1`) for reference resolution, intent classification, query
  understanding, question splitting, knowledge consistency, mining, titles, and
  summaries, paired with single-attempt transport fallback on `classify_intent` and a
  90 s whole-turn wall-clock timeout (`workflow_turn_timeout_seconds`).
- Multi-angle `_policy_queries` expansion on return and after-sales intents without
  category hard-filtering so product manuals (`manuals/after-sales.md`) and
  operator-approved flywheel FAQ entries are retrieved alongside store policies;
  refined intent rules separate account-security incidents (`人工`) from self-service
  account/login questions (`商品咨询`).

### Knowledge, flywheel & evaluation

- Structured Markdown ingestion (16 documents, 97 chunks with series-scoped manual
  titles and same-`section_path` `prev_chunk_id` / `next_chunk_id` adjacency links)
  indexed into `BAAI/bge-m3` dense + Milvus BM25 hybrid recall with RRF fusion and
  `bge-reranker-v2-m3` cross-encoder reranking.
- 500-question retrieval benchmark (410 answerable, 90 out-of-scope; 30-day invoice
  window aligned across corpus and benchmark) comparing four retrieval strategies by
  query type (`hybrid + rerank` Recall@5 `0.997`, colloquial MRR `0.956`), alongside a
  22-case structured routing benchmark and a 20-case consistency benchmark.
- Calibrated two-tier evidence gate with citations and `转人工` / `建工单` fallback
  actions on refusal:
  - First-tier relevance prefilter (`0.174`) calibrated on the served path (72
    training / 24 independent hold-out cases, `0/24` unsafe accepts, `0.950` recall)
    and guarded by a SHA-256 `scoring_fingerprint` covering corpus files, retrieval
    code, rewrite prompt, embedding/reranking models, and retrieval settings.
  - Second-tier sufficiency verification supporting optional TypeSafe Jev
    (`jev-1.14.0`, `EVIDENCE_JUDGE=shadow|jev`, default `llm`): calibrated thresholds
    (`P ≤ 0.05` refuse, `P ≥ 0.60` accept) decide `92.3%` of sufficiency checks
    (`93.5%` with `0` false accepts / `0` false refusals on the 77-case served
    hold-out split, `AUC 0.999`) while preserving `90/90` out-of-scope refusals;
    shadow mode cleanly awaits cancelled background tasks. Also evaluated and rejected
    Jev for single-turn intent review after a 199-question benchmark tied
    `confidence < 0.55`.
- Closed-loop knowledge flywheel and fail-closed `KnowledgeConsistencyChecker`:
  low-confidence and downvoted questions are normalized, pre-ranked by lexical overlap
  when exceeding `flywheel_candidate_limit` (100), deduplicated, reviewed on `/review`
  (rendering gate scores as readable sentences), checked against existing chunks
  (`409` on manual conflicts, `discarded` staging on mined QA with migration `0012`,
  non-destructive conflict warnings on `/kb` after Markdown rebuilds), and written
  back safely.
- Four-state MySQL-to-Milvus dual-write lifecycle (`pending / done / failed / deleting`):
  deletes and Markdown syncs mark transient `deleting` tombstones before Milvus vector
  removal (excluded from hydration and chunk totals), batch vectorization isolates
  poison-pill chunks as `failed` without blocking healthy peers, Milvus UTF-8
  `VARCHAR` byte limits are widened and validated, and orphan vectors are reconciled
  bidirectionally.

### Tools, security & web

- Controlled tool registry with JSON-schema validation, timeouts, read-only retries,
  confirmation-gated writes, cached MCP tool discovery, and an audit log; logistics
  and after-sales demo services run over Streamable HTTP MCP with an allow-list and
  HMAC-signed demo scenario headers.
- Unified admin route authentication under `app.api.auth.authorize` (loopback
  same-origin console header or constant-time `X-Admin-Token`, including
  `/v1/topics/*`), sanitized public citation views, and bounded `ChatRequest` /
  `ExtractionRequest` payload lengths.
- Modularized static assets across all 6 HTML consoles (zero inline scripts or styles)
  paired with DOMPurify allow-list sanitization, strict CSP3
  (`default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'`),
  `X-Content-Type-Options`, `X-Frame-Options`, and `Referrer-Policy` headers.
- Side-effect-free `LazyASGIApp` import wrapper, non-blocking async route handlers,
  explicit SQLAlchemy connection pool sizing (`db_pool_size`, `db_max_overflow`,
  `db_pool_recycle_seconds`), background retrieval model warm-up (first chat
  `37.5s → 13.2s`, text-splitter import `27s → 7s`, shared warmed models in
  `EvaluationPipeline`), and serving-only `log/app.log` / SQLite checkpointer
  isolation so test runs remain in memory.

### Operations, observability & packaging

- One-command `pawhelp-start` (`python -m scripts.start`, with `--bootstrap` first-run
  ingestion/vectorization and custom MCP port forwarding), keyless offline/online
  Alembic migrations (`0001`–`0013`, including `0013_hardening_schema_cleanup`),
  self-hosted Langfuse export with async shielded cost persistence, and an offline
  17-label `RoBERTa-wwm-ext` topic classifier for the question pool.
- Tracked synthetic calibration snapshots
  (`relevance-train-served-20261020.json`,
  `relevance-validation-served-20261020.json`) and a compact read-only evaluation
  baseline (`reports/retrieval-evaluation.baseline.json`) with automatic fallback in
  `GET /v1/rag-eval/report` so `/observability` and `/rag-eval` render out of the box
  on fresh clones.
- Cross-platform `pyproject.toml` and `uv.lock` (CUDA 13.0 PyTorch wheels on
  Windows/Linux with automatic PyPI wheel fallback on macOS), `SECURITY.md`,
  `THIRD_PARTY_NOTICES.md`, GitHub issue/PR templates, Architecture Decision Records
  (`docs/adr/0001..0004`), and GitHub Actions CI (`source-checks.yml`) running
  `uv run --locked ruff check`, headless browser Markdown/XSS/CSP assertions, keyless
  `alembic upgrade head` against `mysql:8.4` (`+00:00`), and the full `pytest` suite.
