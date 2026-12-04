# Smart Work-Life AI — Enterprise MVP

An ethical, production-shaped workload and lifestyle optimisation agent. The system ingests
schedule and behavioural streams, scrubs PII **before** any LLM/vector boundary, computes
auditable cognitive-load features, validates them with declarative data-quality contracts,
re-plans the day under hard guardrails, and returns an explanation with per-factor scoring
contributions and a measured/estimated carbon cost for every optimisation loop.

Competition focus: every component is real, typed and testable — no stubbed business logic.
External services are swappable via configuration; deterministic local implementations are
provided so the entire pipeline runs in CI or air-gapped environments.

------

## 1. Architecture

```
                ┌──────────────────────┐
 calendar /     │  Airflow ETL DAG     │  ingest → PII mask → quality gate
 wearable  ───▶ │  (dbt + GE suites)   │  → dbt transform → features → drift
                └──────────┬───────────┘
                           │ scrubbed events (XCom carries no raw PII)
                           ▼
   ┌────────────────────────────────────────────────────────────────────┐
   │  FastAPI (typed contracts, CORS, token-bucket limits, JSON logs)    │
   │  ┌──────────────────────────────────────────────────────────────┐  │
   │  │ LangGraph state machine (same nodes power offline executor)  │  │
   │  │ ingest → quality → PII → features → hybrid RAG → plan →      │  │
   │  │ guardrail repair ↔ explain → finalise                        │  │
   │  └──────────────────────────────────────────────────────────────┘  │
   │    │            │              │              │                    │
   │    ▼            ▼              ▼              ▼                    │
   │ PII scrubber  feature store  Qdrant/local    CodeCarbon           │
   │ (HMAC tokens) (SQLite PIT)   (dense+lex RRF)  (kWh & gCO2eq)       │
   │    │            │              │              │                    │
   │    └──── OpenLineage events ──┴──── MLflow ───┴──── Evidently ─────┘
   └────────────────────────────────────────────────────────────────────┘
```

Opt-in, consent-gated Google tools sit beside the core stack: Calendar read / move /
protected windows and Sheets workload / wellbeing append, each with an HMAC challenge for
high-risk edits and an append-only audit chain.

### Directory map

| Path | Responsibility |
| --- | --- |
| `api/main.py` | FastAPI app factory, middleware, error translation, endpoints |
| `api/schemas.py` | Strict Pydantic request/response contracts (`extra="forbid"`) |
| `src/config.py` | Validated environment configuration, Google OAuth paths, consent flags |
| `src/domain.py` | Shared typed domain models (events, constraints, scores, actions) |
| `src/governance/pii_scrubber.py` | Regex + NER detection, HMAC one-way pseudonyms, fail-closed gate |
| `src/governance/audit_logger.py` | Append-only, fsync'd, SHA-256 chained PII-safe audit trail |
| `src/governance/data_lineage.py` | OpenLineage v2 events, JSONL/HTTP sinks, quality + carbon facets |
| `src/governance/quality.py` | GE-style declarative expectations with a native execution engine |
| `src/ml/feature_store.py` | Cognitive feature engineering, additive scorer, SQLite point-in-time store |
| `src/ml/drift_monitor.py` | PSI / KS / Jensen-Shannon / z-shift, optional Evidently HTML artifact |
| `src/ml/xai_explainer.py` | Human-readable, exact additive explanations (EN/FR) |
| `src/agent/graph.py` | Legacy LangGraph graph plus re-exports of the governed workflow |
| `src/agent/google_workflow.py` | Governed nodes: PII → load → LLM → human validation → tools → telemetry |
| `src/agent/state.py` | Strict persistable workflow state, JSONL checkpointer, hash-only records |
| `src/agent/llm_wrapper.py` | Native Ollama/vLLM tool calling, strict JSON, retries, rules fallback |
| `src/agent/tools.py` | Capability allow-list, constraint-aware calendar optimiser, break scheduler |
| `src/agent/llm.py` | Ollama/vLLM strict-JSON client with schema retry |
| `src/tools/calendar_tools.py` | Official Calendar API: read, consented reschedule, protected windows |
| `src/tools/sheets_tools.py` | Official Sheets API: workload/action/carbon and wellbeing append |
| `src/tools/google_common.py` | Lazy OAuth2 loading, retries/backoff, `@tool` compatibility shim |
| `src/assistant/` | Strict assistant contracts, LLM/rules planner, atomic sheet/agenda/alarm store |
| `api/assistant_service.py` | Turns a validated plan into persisted tasks, agenda slots and reminders |
| `src/vector/` | Recursive chunker, hash/Ollama/ST embeddings, Qdrant + numpy hybrid RRF stores |
| `src/telemetry/carbon_tracker.py` | CodeCarbon wrapper with documented CPU×TDP fallback |
| `airflow/dags/worklife_etl_dag.py` | Batch ingestion, masking, quality, dbt, feature registration, drift |
| `dbt_project/` | Staging → intermediate → mart SQL models and schema tests |
| `great_expectations/` | Data Context config and checkpoint definitions |
| `tests/` | Pipeline, guardrail and API regression tests |

---

## 2. Quick start

### 2.1 Local Python (no external services)

Python 3.10+ is required.

```bash
python -m venv .venv
.\.venv\Scripts\activate          # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install -r requirements-dev.txt
cp .env.example .env              # set a real SWL_PII_SECRET
set SWL_PII_SECRET=local-dev-secret-please-change
set SWL_VECTOR_BACKEND=local
set SWL_CARBON_PROVIDER=cpu_model
python -m pytest -q              # 53 tests, fully offline; Google/LLM boundaries mocked
uvicorn api.main:app --reload --port 8000
```

Open <http://localhost:8000/ui> for the minimal assistant UI, or
<http://localhost:8000/docs> for the raw API. Defaults deliberately use the numpy vector
store and the CPU-time energy model so the stack is runnable without Docker.

The UI has one input: the user writes one sentence, and the LLM (or the offline rule
planner) produces a strict `AssistantPlan`. That plan is applied to a local sheet
(`data/assistant.json`), an agenda and browser alarms. The same plan can also contain
`tables`: the LLM infers the name, columns and rows of one or several structured tables
from the request, and Google write-through creates them as separate tabs in the *same*
spreadsheet. No form, no tool selection, no raw text persisted.

```bash
curl -X POST http://localhost:8000/v1/assistant/organize \
  -H 'Content-Type: application/json' \
  -d '{"message":"Je dois finir le rapport à 14h et me rappeler 15 min avant","language":"fr"}'
```

`SWL_LLM_MODE=auto` tries Ollama and falls back to deterministic rules; `rules` forces the
offline planner; `ollama` requires the model (HTTP 503 if unreachable). Every message is
scrubbed before the prompt, every model field is scrubbed again before persistence, and the
response reports `mode`, `pii_masked`, warnings, carbon and the OpenLineage run.

The auditable multi-tool agent remains available as an API (`POST /v1/agent/invoke`) but is
no longer exposed in the UI. It routes one message to up to four auditable tools:
`system.health`, `system.capabilities`, `schedule.optimize`, `knowledge.ingest`,
`retrieval.search`, `privacy.scrub`, `quality.validate`, `governance.lineage` and
`greenops.carbon`. Every tool goes through the PII/quality gates and emits lineage plus
carbon records.

A second, governed agent is available at `POST /v1/agent/google`. It binds only typed
Google Calendar/Sheets tools, requires consent and (for reschedules) an HMAC challenge, and
persists a scrubbed state snapshot at `/v1/agent/google/state/{run_id}`. See §3.3.

### 2.2 Full Docker Compose stack

```bash
cp .env.example .env
# Edit .env: choose a strong SWL_PII_SECRET and Postgres password
docker compose up -d --build
docker compose logs -f api
curl http://localhost:8000/health
```

Services:

| Service | URL | Purpose |
| --- | --- | --- |
| API | `http://localhost:8000` | Minimal assistant UI at `/ui`, `/v1/assistant/organize`, advanced `/v1/agent/invoke`, Swagger at `/docs` |
| Qdrant | `http://localhost:6333` | Hybrid dense+sparse vector storage |
| PostgreSQL | `localhost:5432` | MLflow backend store / relational workloads |
| MLflow | `http://localhost:5000` | Experiment and metric tracking |
| Ollama (optional) | `http://localhost:11434` | `docker compose --profile llm up -d ollama` then `docker compose exec ollama ollama pull llama3.1:8b-instruct-q4_K_M` |

The Compose file switches the API to Qdrant by default (`SWL_VECTOR_BACKEND=qdrant`).
Set `SWL_EMBEDDING_BACKEND=ollama` and pull a model (e.g. `nomic-embed-text`) for semantic
retrieval; the deterministic hashing embedder is the reproducible zero-dependency baseline.

### 2.3 dbt + Airflow

```bash
export DBT_SQLITE_PATH=$PWD/data/worklife.db
make dbt
```

The Airflow DAG (`airflow/dags/worklife_etl_dag.py`) requires
`SWL_SOURCE_URL` **or** `SWL_SOURCE_EVENTS_PATH`; it fails loudly when neither is set
instead of inventing sample data. Install it into an Airflow 2.x environment with the
project root on `PYTHONPATH` and the same `SWL_*` variables as the API.

---

## 3. API usage

### 3.1 Optimise a day

```bash
curl -X POST http://localhost:8000/v1/optimize \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: demo-key' \
  -d '{
    "entity_id": "employee-42",
    "reference_time": "2026-11-27T08:00:00",
    "language": "en",
    "events": [
      {"id":"m1","title":"Sprint review with Jean Dupont","start":"2026-11-27T09:00:00","end":"2026-11-27T11:00:00","priority":3},
      {"id":"m2","title":"Client call","start":"2026-11-27T11:05:00","end":"2026-11-27T12:05:00"},
      {"id":"f1","title":"Deep work","start":"2026-11-27T14:00:00","end":"2026-11-27T16:00:00","category":"focus"}
    ],
    "behaviors": [
      {"ts":"2026-11-27T08:00:00","kind":"sleep_hours","value":6.2},
      {"ts":"2026-11-27T08:00:00","kind":"mood","value":2.8}
    ]
  }'
```

The response contains:

* `recommendation.actions` — concrete reschedule / break actions with before/after windows;
* `recommendation.before` and `.after` — load scores and **all** contributing factors;
* `recommendation.explanation`, `.counterfactual` — human-readable XAI;
* `quality` — every expectation result from the incoming stream;
* `carbon` — energy (kWh) and emissions (gCO2eq) for the full loop;
* `lineage_event_id` — OpenLineage run ID retrievable via `GET /v1/lineage/{run_id}`.

`GET /v1/metrics/carbon` exposes cumulative GreenOps telemetry.

### 3.2 Ingest policy/calendar text for RAG

```bash
curl -X POST http://localhost:8000/v1/ingest -H 'Content-Type: application/json' \
  -d '{"entity_id":"handbook","source":"policy","events":[{"id":"p1","title":"Every 90 minutes of meetings requires a 15 minute break","start":"2026-11-27T09:00:00","end":"2026-11-27T09:30:00"}],"behaviors":[]}'
```

Text is scrubbed → verified → recursively chunked with overlap → embedded → upserted with
`pii_scrubbed=true` metadata. Retrieval refuses any chunk without that flag.

### 3.3 Google Calendar & Sheets (official APIs)

Google support is **opt-in and lazy**: the app, UI and all tests work with no Google libraries
and no credentials. Writing requires both a deployment flag and a per-request `consent=true`.
The one-input UI has an additional deployment gate (`SWL_UI_GOOGLE_SYNC`): when enabled, an
explicit click on **Organiser** is recorded as the per-request consent for a scrubbed Sheet
append and Calendar insertion. Keep it `false` to stay local-only.

**One-time Google Cloud setup**

1. Create/select a Google Cloud project; enable **Google Calendar API** and **Google Sheets API**.
2. Configure the OAuth consent screen (Internal for Workspace, External otherwise) and add
   scopes `https://www.googleapis.com/auth/calendar.events` and
   `https://www.googleapis.com/auth/spreadsheets`.
3. Create an OAuth client ID of type **Desktop app**. Download the JSON and save it as
   `credentials/client_secret.json` (git-ignored — see `credentials/README.md`).
4. Share the target spreadsheet with the OAuth user and copy its ID from the sheet URL.
5. Install the extra dependencies: `pip install -r requirements.txt` (adds
   `google-api-python-client`, `google-auth`, `google-auth-oauthlib`, `google-auth-httplib2`).
6. Verify every gate before restarting:
   `python scripts/check_google_setup.py`. It prints `Ready for real writes: yes` only when
   the libraries, client secret, sheet ID, UI gate and both write consents are present.

**.env configuration**

```dotenv
SWL_UI_GOOGLE_SYNC=true
SWL_GOOGLE_CLIENT_SECRET_PATH=credentials/client_secret.json
SWL_GOOGLE_TOKEN_PATH=credentials/token.json
SWL_GOOGLE_CALENDAR_ID=primary
SWL_GOOGLE_SHEET_ID=1AbCdEf...your-sheet-id
SWL_GOOGLE_SHEET_ASSISTANT_TASKS_RANGE=AssistantTasks!A1:H1
SWL_GOOGLE_CALENDAR_WRITE_CONSENT=true
SWL_GOOGLE_SHEETS_WRITE_CONSENT=true
SWL_GOOGLE_DEEP_WORK_CONSENT=true
SWL_GOOGLE_REST_WINDOW_CONSENT=true
SWL_GOOGLE_REQUIRE_EXPLICIT_CONFIRMATION=true
SWL_GOOGLE_MAX_RETRIES=4
SWL_GOOGLE_RETRY_BASE_DELAY_S=0.5
SWL_GOOGLE_RETRY_MAX_DELAY_S=8
SWL_AUDIT_PATH=data/audit.jsonl
SWL_WORKFLOW_STATE_PATH=data/workflow_state.jsonl
```

On the first Google call, `google_auth_oauthlib` opens a local browser consent flow and stores
an offline token in `credentials/token.json` (mode `0600` on POSIX). The token is refreshed in
place. Never commit either JSON file. Keep the flags `false` in shared/CI environments.

**Configuration depuis l’interface (aucune ligne de commande)**

Le panneau repliable **Configuration Google — Sheets & Agenda** de `/ui` fait toute la mise en
place à la place de l’opérateur :

1. Colle le contenu de `client_secret.json` (ou son URL/ID de tableur) dans les champs prévus.
2. Coche les autorisations d’écriture et **Enregistrer** : les clés `SWL_GOOGLE_*` sont mises à
   jour dans `.env`, le fichier OAuth est écrit avec les droits `0600`, et les services Google
   en cache sont invalidés immédiatement — aucun redémarrage n’est nécessaire.
3. Clique sur **Connecter mon Google** : le consentement OAuth s’ouvre dans le navigateur, le
   token est enregistré, puis le badge passe à `Google prêt · synchro active`.

Les endpoints correspondants sont `GET/POST /v1/google/config` et `POST /v1/google/connect`.
Aucun secret n’est jamais renvoyé au navigateur. Le fichier OAuth doit toujours provenir d’un
projet Google Cloud que tu contrôles : l’application ne peut pas créer de compte ni de client
OAuth à ta place.

**One-input UI → Google write-through**

With `SWL_UI_GOOGLE_SYNC=true`, the existing **Organiser** button also writes the scrubbed plan
to Google:

* Tasks are appended to `AssistantTasks!A1:H1` with timestamp, pseudonymous entity, task text,
  due date, duration, status, `gCO2eq` and `run_id`; the header row is created automatically.
* When the LLM designs tables (for example « crée un tableau des projets et un tableau des
  risques »), each one becomes a tab prefixed `Assistant_` in the configured spreadsheet.
  Google-safe names are enforced, unrelated tabs (including `CognitiveLoad` and `Wellbeing`)
  are never overwritten, and every header/cell is PII-scrubbed before the write. Existing
  `Assistant_` tabs are replaced; their data rows are cleared on a delete/clear request while
  headers survive. The response exposes `google.tables_written` and safe table names/row counts.
* Agenda slots become private Calendar events with `assistant-local-id`, `run_id` and popup
  reminders derived from the assistant alarms. A delete/clear request (for example
  « supprime toutes les lignes ») is handled by a deterministic guard before the LLM: it
  resets local state, clears the `AssistantTasks` data rows while keeping the header, and
  deletes only Calendar events tagged `smart-worklife-managed=true` and
  `source=assistant-ui`. Unrelated events are never touched.
* The click is the per-request consent; `SWL_GOOGLE_CALENDAR_WRITE_CONSENT` and
  `SWL_GOOGLE_SHEETS_WRITE_CONSENT` must also be `true`. Missing credentials, consent or sheet
  ID degrade to a warning badge next to the answer; local organisation always succeeds.
* `POST /v1/assistant/organize` returns a `google` object with row/event counts and any warnings.
  The UI reflects it without changing the single-input composer: a Google readiness pill in the
  header, a result badge after **Organiser**, and `✓ Sheet` / `✓ Agenda` markers on the columns
  that were actually written. The header and the Tasks column also show a **Google Sheets ↗**
  link built from `SWL_GOOGLE_SHEET_ID`; when the ID is missing they show
  `Google Sheets : non configuré` instead of a dead link. The only additional controls live in
  the collapsed **Configuration Google** panel described above.

**Governed agent workflow**

```bash
curl -X POST http://localhost:8000/v1/agent/google -H 'Content-Type: application/json' -d '{
  "run_id":"run-2026-11-27-1",
  "message":"Déplacer la réunion vers 14h et protéger 90 min de concentration",
  "reference_time":"2026-11-27T08:00:00",
  "entity_id":"employee-pseudonym-42",
  "language":"fr",
  "consent":{"calendar_read":true,"calendar_write":true,"deep_work":true},
  "tool_hints":["calendar.reschedule_event","calendar.create_focus_block"]
}'
```

If a reschedule is proposed, the first response has status `awaiting_confirmation` and returns
a `confirmation_challenges.calendar.reschedule_event` token. Echo that exact token in
`confirmation_tokens` on a second call with the same `run_id` and the same tool arguments to
apply the move. No event can be deleted or cancelled: no such tool exists.

```bash
curl http://localhost:8000/v1/agent/google/state/run-2026-11-27-1
curl http://localhost:8000/v1/audit/run-2026-11-27-1
```

**Direct tool endpoints** (for integrations; the simple UI never calls them):

| Endpoint | Tool | Effect |
| --- | --- | --- |
| `POST /v1/google/calendar/events` | `calendar.get_events` | PII-scrubbed events for a bounded window; degrades to `[]` on 429/timeout |
| `POST /v1/google/calendar/reschedule` | `calendar.reschedule_event` | Moves an event only with consent + matching HMAC token |
| `POST /v1/google/calendar/focus-block` | `calendar.create_focus_block` | Inserts a private, protected Deep Work/Rest window, refusing overlaps |
| `POST /v1/google/sheets/cognitive-load` | `sheets.log_cognitive_load` | Appends timestamp, pseudonym, workload score, action and `gCO2eq` |
| `POST /v1/google/sheets/wellbeing` | `sheets.append_wellbeing_metrics` | Appends sleep/focus/interruptions/mood/HRV and `gCO2eq` |
| Assistant UI | `sheets.write_assistant_tables` | Creates/replaces model-designed `Assistant_*` tabs in the same spreadsheet |

Every tool writes a scrubbed, hash-chained audit record; `GET /v1/audit/{run_id}` returns it and
`AuditLogger.verify_chain()` detects edits, truncation or reordering. Sheets headers are
created automatically in ranges `CognitiveLoad!A1:F1`, `Wellbeing!A1:H1` and
`AssistantTasks!A1:H1` (override via `SWL_GOOGLE_SHEET_LOG_RANGE`,
`SWL_GOOGLE_SHEET_WELLBEING_RANGE` / `SWL_GOOGLE_SHEET_ASSISTANT_TASKS_RANGE`). LLM-designed
tables use the reserved `Assistant_*` tab namespace; no other tab is ever written. See
`model_card.md` for the consent model, evaluation scope and known limitations.

---

## 4. Engineering design decisions

### Privacy by design (GDPR / Law 09-08)

* Detection combines structured regex validators (Luhn for cards, ISO 7064 mod-97 for IBAN,
  French national ID, emails, phones, IPs, URLs, API keys, organisations) with NER. spaCy is
  used when a model is available; a deterministic proper-noun heuristic is the fallback.
* Values are replaced by `[PII_<KIND>_<HMAC-SHA256-10hex>]` tokens keyed by a deployment
  secret. There is no reverse map: pseudonymisation is one-way.
* `ScrubbedEvent` / `ScrubbedDocument` are *types* that prove a payload passed the scrubber.
  The PII gate, tool registry, chunker, retrieval node and guardrail node all check them.
* Residual PII detection runs after tokenisation; any detection sets `safe=False` and the
  gate raises `PIILeakError` (HTTP 422, code `PII_BLOCKED`).

### Deterministic agent orchestration

The LangGraph state machine has explicit nodes and conditional edges. The tool registry
allows only `calendar.optimize` with typed, scrubbed inputs; `system.exec`, `pii.reveal`,
`db.raw_query` and `network.fetch` are hard-denied. Guardrail violations trigger a bounded
repair loop (`SWL_MAX_DAILY_WORK_HOURS`, `SWL_MIN_BREAK_MINUTES`,
`SWL_MAX_CONSECUTIVE_MEETING_MINUTES`, protected windows). The LLM, when configured, may
only emit a Pydantic-validated `PlanDraft` at temperature 0; it cannot alter constraints.

### Explainability

The cognitive-load model is additive by construction:

```
score = clamp(20 + Σ weightᵢ × clip(observedᵢ − healthy_baselineᵢ), 0, 100)
```

Every factor reports observed value, baseline, weight, signed point contribution and plain
language evidence. Explanations are exact attributions (not sampled SHAP approximations),
available in English and French, and include a counterfactual statement. The README of
`src/ml/xai_explainer.py` documents the caveat: attributions are associational, not causal.

### Data quality and lineage

* GE-style suites live in `dbt_project/expectations/*.json`; `QualityValidator` executes
  them natively and `to_ge_suite()` exports the GE-compatible form.
* Every transformation records an OpenLineage event with transformer version, source,
  timestamps, policy fingerprint, quality status and carbon facet. Failures emit
  `eventType=FAIL`; JSONL sinks are fsync'd and replayable.

### GreenOps

`CarbonTracker.track()` wraps each HTTP request and each graph node. With CodeCarbon
installed, emissions come from real power telemetry; otherwise the record is explicitly
labelled `cpu_model` and computed as `CPU seconds × configured TDP / 3.6M` (kWh) multiplied
by a configurable grid intensity (gCO2eq/kWh). No estimate is silently presented as a
measurement.

### MLOps

Evidently-compatible drift statistics (PSI, KS, Jensen-Shannon, z-shift) are computed for
feature distributions; when Evidently is installed, an HTML report can be exported.
MLflow receives parameters, metrics and artifacts from the Airflow feature-registration
task. The feature store is versioned and point-in-time correct (as-of joins), preventing
future data leakage during evaluation.

---

## 5. Testing and quality gates

```bash
make test        # 68 tests: pipeline math, PII, guardrails, API, UI, assistant, UI→Google sync, Google tools, agent flow, retrieval, lineage, carbon
make coverage    # HTML + terminal coverage report
make lint        # ruff (install via requirements-dev.txt)
make typecheck   # strict mypy with the Pydantic plugin
```

Key regression scenarios:

* overlapping and back-to-back meetings are repaired without violating hard constraints;
* raw PII and unscrubbed types are rejected at every trust boundary;
* LLM responses with unknown fields or invalid action types are rejected;
* point-in-time joins never expose future features;
* drifted feature distributions are flagged;
* rate-limited requests receive 429 with `Retry-After`;
* every successful optimisation has lineage, XAI factors and carbon records;
* a reschedule is never applied without consent and a matching HMAC challenge;
* agent state, audit logs and Sheets rows contain no raw names, emails or project codes;
* native tool calls with unknown tools are self-corrected or fail closed.

---

## 6. Production hardening checklist

1. Set a strong `SWL_PII_SECRET` from a secret manager; production refuses the dev default.
2. Enable `SWL_NER_BACKEND=spacy` with a French NER model and keep regex validators active.
3. Use Qdrant with a semantic embedding provider; keep hybrid RRF fusion enabled.
4. Replace in-process token buckets with a Redis/API-gateway rate limiter for multi-replica deployments.
5. Point MLflow at PostgreSQL with S3 artifact storage (Compose already uses Postgres).
6. Ship OpenLineage events to Marquez/DataHub via `SWL_LINEAGE_SINK=http`.
7. Load-test the optimiser grid search; for very large calendars, pre-compute free/busy intervals.
8. Keep `SWL_GOOGLE_REQUIRE_EXPLICIT_CONFIRMATION=true` and review every HMAC challenge before
   applying a reschedule; rotate `SWL_PII_SECRET` and the OAuth client secret through a secret manager.
9. Ship `data/audit.jsonl` and `data/workflow_state.jsonl` to an access-controlled encrypted
   store, and keep `credentials/` mounted read-only except for the OAuth token refresh path.

### Honest limitations of the MVP

* The default hashing embedder is lexical/deterministic, not semantic — swap it for Ollama or
  sentence-transformers for production RAG quality.
* The CPU×TDP energy model is an upper-bound estimate; CodeCarbon provides real telemetry.
* The scorer's baselines are population defaults; personalise them with sufficient opt-in history.
* The in-process vector store and rate limiter are single-process by design; use Qdrant and a
  shared limiter horizontally.
