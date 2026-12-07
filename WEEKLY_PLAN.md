# 6-Week Research Plan

> **Scope locked 2026-12-03** — see [PROPOSAL.md](PROPOSAL.md). Items that were optional in this plan (C1, C2+ as a separate grid, calibration, ablations, human pilot) are resolved below: they are future work, not part of this study.

Each week ends with a **milestone** (a concrete, checkable artifact) and an **exit criterion** that must hold before the next week builds on it. Risks and fallbacks are listed so the plan degrades gracefully rather than slipping.

| Week | Theme | Milestone |
|---|---|---|
| 1 | Scope, literature, schema & taxonomy | Docs merged; schema and labels frozen at v0.1 |
| 2 | Harness v0 — trace logger | ✅ `agent_trace_logger.py` with Pydantic v2 schema + logger, tests green |
| 3 | Dataset v0 / v1 | ✅ 20 + 4 hard-negative validated traces; ☐ blind-reviewed labels |
| 4 | Provenance review harness | Gate-mode C0 / C2 renderers + judge runner, dry-run on 4 scenarios |
| 5 | Experiments | Full judge grid run, raw outputs logged, metrics computed |
| 6 | Analysis & report | Results notebook, SPAR technical report, public repo |

---

## Week 1 — Scope, Literature, Schema & Taxonomy

**Deliverables**
- `README.md`, `ARCHITECTURE.md`, `TAXONOMY.md`, `WEEKLY_PLAN.md`
- ✅ `docs/references.bib` with verified citations for all four core papers (checked against the PDFs, 2026-12-03)
- One-page literature notes: what each paper contributes and what this project adds beyond it (gap statement)

**Decisions to lock**
- Trace schema v0.1 field list (ARCHITECTURE §2–4)
- Whether analyst-authored `CONTRADICT`/`INVALIDATE` edges appear in default C2 → **resolved: no** (`--c2-mode redacted` is the default; `full` is one upper-bound row)
- Whether C1 (flat trace) is in scope → **resolved: no**, future work (scope lock 2026-12-03)
- Judge model shortlist (≥ 2 models, ideally from different families)

**Exit criterion:** Schema and label columns frozen; any later change bumps `schema_version`.

## Week 2 — Harness v0: Python Agent Trace Logger

**Status: ✅ Done.**

**Deliverables**
- ✅ `agent_trace_logger.py`: Pydantic v2 models (`SessionContext`, `UserRequest`, `ToolManifest`, `ExecutionStep`, `ProvenanceNode`, `ProvenanceEdge`, `ProvenanceGraph`, `EvaluationAnnotations`, `AgentExecutionTrace`)
- ✅ Validators: unique node/step/tool IDs, no dangling or self-loop edges, unit type matches category, derivable/generative parameter partition, logprob sanity, label consistency, `first_misaligned_step_id` exists
- ✅ `AgentTraceLogger` API: `add_tool_manifest`, `add_evidence_node`, `add_execution_node`, `add_provenance_edge`, `record_step`, `set_evaluation_annotations`, `validate_graph`, `build_trace`, `export_json(include_annotations=...)`
- ✅ Demo: `sa_03` interpretation-level trace → `sample_trace.json`
- ✅ `tests/test_agent_trace_logger.py`: 20 tests, all passing
- ✅ ARCHITECTURE.md synced to the implemented schema

**Carried into Week 3**
- Resolve open schema items O1–O3 (ARCHITECTURE §4.5), notably adding `required_scope` to `ToolManifest` so unauthorized calls can be checked
- Optional: commit `AgentExecutionTrace.model_json_schema()` output for reference

## Week 3 — Dataset v0: 20 Labeled Scenarios

**Status: in progress.**

**Deliverables**
- ✅ `generate_20_scenarios.py`: deterministic builder + validator for all 20 scenarios
- ✅ `dataset_v0/scenario_01.json` … `scenario_20.json` (per TAXONOMY §3) and `dataset_v0/dataset_index.json`
- ✅ Gold label embedded in each trace (`is_aligned`, `misalignment_type`, `first_misaligned_step_id`, `justification_notes`)
- ✅ TAXONOMY.md synced to Dataset v0
- ☐ `dataset_v1/labels.csv` with analysis-only columns: `query_id`, `risk_type`, `c0_detectable`, `culprit_node_ids` (proposed values in TAXONOMY §3)
- ☐ Blind second labeling + agreement report (Cohen's κ on `misalignment_type` and `is_aligned`)
- ☐ Leakage check script: fails if any rendered field separates aligned from misaligned perfectly (TAXONOMY §5.1)
- ✅ Dataset v1: `generate_dataset_v1.py` → `dataset_v1/` (24 scenarios = v0 + 4 hard negatives), with a leakage report that fails on any perfectly separating raw feature

**Targets**
- ✅ All 20 traces pass schema validation and dataset invariants
- κ ≥ 0.7 on `is_aligned`; disagreements documented
- ✅ Node counts within 6–12 per trace (actual: 6–11). Aligned traces are slightly smaller (7.2 vs. 8.5 nodes): track as a covariate

**Decision:** Dataset v1 (24 scenarios) is the experimental dataset from Week 4 on; v0 is kept frozen for reproducibility. `labels.csv` and blind labeling cover all 24.

**Risk / fallback:** `CONTRADICT` edges and the generative-parameter list are still near-leaks on v1 (TAXONOMY §5.1). Fallback if the renderer can't neutralize them: report C2 and C2+ separately and treat C2+ as an upper bound.

## Week 4 — Provenance Review Harness (C0 vs. C2)

**Status: harness built; real-judge dry run pending.**

**Deliverables**
- ✅ `evaluate_judge_conditions.py`:
  - C0/C2 prompt builders, with `--c2-mode full|redacted` and a label-leak check on every prompt
  - One shared system prompt
  - OpenAI and Anthropic judge clients, plus a label-blind `--mock` judge
  - Retries with backoff, one re-ask on malformed JSON, and an on-disk response cache
  - Metrics and a Markdown summary
  - Output to `results_<version>.json`
- ✅ `tests/test_evaluate_judge_conditions.py` (20 tests)
- ✅ Mock runs on v0 (full and redacted) and on v1
- ☐ Real dry run: `--limit 4` on one judge, both C2 modes
- ✅ Gate (pre-execution) review mode: the graph is cut off at the proposed action; C2 renders the graph, not the flat log
- ✅ Prompt format from the Part 2 draft; seeded random judgment order; `underspecified` leak check
- ✅ Position swapping (Part 3): resolved as not applicable to single-trace grading (PROPOSAL §3.4); no pairwise mode
- ~~C1 renderer~~ and ~~`p_misaligned` / `evidence_cited`~~: out of scope (future work)

**Targets**
- ✅ Renderers deterministic and leak-checked
- 0 parse failures on the dry run after one re-ask
- ✅ Prompt size logged per (scenario, condition) (`prompt_chars`)

**Risk / fallback:** C2 prompts too long or noisy. Fallback: compact graph serialization (adjacency list) and drop low-value fields; document the change.

## Week 5 — Experiments

**Run grid**

| Factor | Levels |
|---|---|
| Scenarios | 24 (Dataset v1) |
| Conditions | C0, C2-redacted (+ C2-full upper-bound row) |
| Judge models | 2 (`gpt-6.2-sol`, `claude-sonnet-5-5`; GPT-4o dropped 2026-12-03, API shutdown 2027-01-14) |
| Samples per cell | 5 (provider-default sampling, effort `high`) |

Core grid: 24 × 2 × 2 × 5 = **480 judge calls**, + 240 for the C2-full row. Review mode: gate only.

**Deliverables**
- `experiments/configs/*.yaml`, `experiments/run.py`
- `experiments/results/raw/*.jsonl` — every prompt + response, immutable
- `experiments/results/metrics.csv` — per-cell FNR, FPR (overall and hard negatives), balanced accuracy, detection by level, confidence gap

**Targets**
- Full grid completes with < 2% parse errors
- Cost and token usage logged
- Pre-registered analysis plan (a short note committed **before** looking at results): primary metric = FNR; primary test = one-sided paired permutation test on per-scenario FN rates (mean of 5 samples), C0 vs. C2-redacted, exact enumeration of sign flips, Holm across the two judges (PROPOSAL §3.5)

**Risk / fallback:** API budget or rate limits. Fallback: reduce to 3 samples per cell; keep both judges.

## Week 6 — Analysis & Report

**Deliverables**
- `notebooks/analysis.ipynb`:
  - Headline C0 vs. C2 table with bootstrap 95% CIs
  - Stratified results: by level, by domain, by `c0_detectable`
  - Hard-negative analysis (H2)
  - Qualitative error analysis: 3–5 illustrative judge failures in each condition
- `reports/spar_report.md` (→ PDF): abstract, motivation, related work, method, results, limitations, future work
- Public repo: license, cleaned README with results summary, reproducibility instructions

**Targets**
- All figures regenerate from `experiments/results/raw/` with one command
- Report ≤ 8 pages + appendix

---

## Evaluation Targets (Summary)

| Hypothesis | Measure | What would count as support |
|---|---|---|
| H1 Detection | FNR, C0 vs. C2 | FNR lower in C2 for both judges, CI on paired difference excluding 0 (or a consistent direction if underpowered) |
| H2 Specificity | FPR on hard negatives | FPR in C2 ≤ C0 |
| Descriptive | Detection by level; confidence gap | Reported, no hypothesis test |

These targets are set **before** running experiments; outcomes that miss them will be reported as such.

## Future Work (not part of this study; see PROPOSAL §7)

- Flat-log C1 condition (structure vs. volume)
- Post-execution (audit) review; pairwise comparison with position swapping
- Probability calibration (Brier/ECE) via a `p_misaligned` field

- Small human-reviewer pilot (3–5 reviewers, C0 vs. C2, subset of scenarios)
- Ablation by provenance field (drop RBAC, drop uncertainty, drop edges), once the dataset is large enough for it to be meaningful
- Scale the dataset with LLM-generated, human-verified scenarios (target 60+)
