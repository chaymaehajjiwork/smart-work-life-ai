# Model Card — Smart Work-Life AI governed agent

**Version:** 0.1.0 · **Last updated:** 2026-11-28 · **Status:** MVP / evaluation only

## 1. Model purpose

Smart Work-Life AI is a **decision-support agent** for personal workload Management. It
reads a scrubbed calendar/behaviour snapshot, computes a cognitive-load score, and proposes
a bounded set of Google Calendar / Google Sheets actions. It is **not** an autonomous
calendar administrator: every write requires deployment consent and per-request consent, and
rescheduling additionally requires a bound HMAC confirmation token.

The simple `/ui` assistant uses a separate, narrow planner that produces a strict
`AssistantPlan` (tasks, agenda slots, reminders). That plan is persisted locally first; when
`SWL_UI_GOOGLE_SYNC=true`, the same scrubbed plan is appended to Google Sheets and inserted
into Google Calendar on an explicit **Organiser** click. The advanced agent is API-only.

## 2. Model architecture

| Component | Implementation | Role |
| --- | --- | --- |
| Cognitive-load scorer | Additive linear model in `src/ml/feature_store.py` | 0–100 score from sleep, focus, interruptions, mood, HRV, screen time and meeting density |
| Planner (offline) | Deterministic keyword rules in `src/agent/llm_wrapper.py` | Fallback tool selection when no local LLM is reachable |
| Planner (local LLM) | Ollama `/api/chat` or OpenAI-compatible vLLM tool calls, temperature 0, seed 42 | Native tool binding against an explicit allow-list |
| Strict JSON client | `ResilientLLM.complete_json` with Pydantic schema + one self-correction retry | Any structured generation output |
| Governance | LangGraph state machine with PII gate, human validation, audit chain, state checkpointer | Constrains what the model may see and do |

The additive scorer is not trained: weights and healthy baselines are population defaults in
configuration, documented in `src/ml/xai_explainer.py`. No gradient descent, no learned
parameters and no personal profiles are shipped.

## 3. Training / input data

* **Training data:** none. The LLM is an off-the-shelf local instruct model supplied by the
  operator (default `llama3.1:8b-instruct-q4_K_M`); no fine-tuning is performed.
* **Runtime inputs:** user sentence, calendar events, behavioural signals. Raw text and event
  fields are irreversibly tokenised by `PIIScrubber` **before** the prompt, vector store,
  state checkpointer or audit trail. Only scrubbed strings reach the model.
* **Data boundaries:** `ScrubbedInput`, `ScrubbedEvent` and `ScrubbedDocument` are typed
  proofs; the PII gate fails closed on residual detections (HTTP 422 `PII_BLOCKED`).

## 4. Intended use

* Personal workload insight and scheduling assistance for an opt-in user.
* Auditable experimentation with privacy-preserving agent orchestration.
* Demonstration of GDPR / Law 09-08-aligned patterns: pseudonymisation before processing,
  purpose limitation, human validation of high-risk actions, append-only auditability.

**Out of scope:** medical/psychological diagnosis, employment-performance evaluation,
surveillance of third parties, autonomous deletion/cancellation of calendar events, and any
use where a false scheduling suggestion could cause safety-critical harm.

## 5. Safety and governance controls

1. **Tool allow-list:** five typed Google tools. There is deliberately no delete/cancel tool.
2. **Consent gates:** deployment flags (`SWL_GOOGLE_*_CONSENT`) *and* per-request consent.
   For the UI write-through, `SWL_UI_GOOGLE_SYNC` is an extra deployment gate and the button
   click is the recorded per-request consent.
3. **High-risk confirmation:** `calendar.reschedule_event` requires an HMAC token bound to
   `(run_id, event_id, new_start, new_end)`; replay is blocked in-process.
4. **Protected windows:** Deep Work (≤180 min) and Rest (≤120 min) are private, opaque events
   with `smart-worklife-managed` metadata; overlap checks refuse to overwrite existing events.
5. **Hash-only telemetry:** tool records store SHA-256 digests, not raw inputs/outputs.
6. **Tamper-evident audit:** SHA-256 chained JSONL, fsync'd, with `verify_chain()`.
7. **Graceful degradation:** HTTP 429/5xx/timeouts use bounded exponential backoff; reads
   degrade to an empty list with a warning, writes never happen without consent.
8. **Carbon accounting:** CodeCarbon when installed, otherwise a labelled CPU×TDP upper-bound
   estimate (`cpu_model`); every tool and node emits `gCO2eq`.
9. **UI insert-only writes:** task rows and Calendar events are appended/inserted with
   provenance metadata; no UI path can delete, cancel or overwrite an existing event.

## 6. Evaluation

* 53 offline pytest tests cover pipeline math, PII regression, guardrails, API/UI contracts,
  assistant planning, UI→Google write-through, mocked Google tools, native tool-call parsing,
  self-correction retries, validation gates, state persistence and tamper-evident audit.
* All Google calls are injected as fakes in tests; no live credentials or network are used.
* Tests run with `SWL_LLM_MODE=rules`, so results are deterministic.

**Not yet evaluated:** clinical validity of the load score, long-term user outcomes,
multilingual prompt robustness beyond French/English, adversarial prompt-injection resistance
against a hostile calendar invite title, and fairness across demographic groups.

## 7. Limitations and risks

* The scorer uses population baselines; individual calibration requires opt-in history.
* The heuristic NER can miss unusual name formats; enable spaCy French NER for production.
* Tool arguments are model-generated; strict Pydantic validation and confirmation checks
  constrain them, but a local model may still choose a suboptimal (not destructive) window.
* `auto` mode silently falls back to rules when the LLM is unavailable; callers should inspect
  the reported `mode` / `provider` and `warnings` fields.
* Energy figures from the CPU model are upper bounds, not measurements.
* Agent state and audit files are local JSONL by design; production should ship them to an
  access-controlled, encrypted store with a shared rate limiter.

## 8. Maintenance

Owner: Smart Work-Life AI maintainers. Review this card whenever the scorer weights, tool
allow-list, consent model, PII detectors or LLM provider integration changes. Report
privacy or safety regressions through the repository issue tracker with a reproducible test.
