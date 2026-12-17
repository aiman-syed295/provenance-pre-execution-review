# Does Provenance Context Improve Safety Review of LLM-Agent Decisions?

> A SPAR (Supervised Program for Alignment Research) research project on **scalable oversight of LLM agents**: measuring whether structured execution provenance helps reviewers (LLM judges, and optionally humans) catch unsafe, unauthorized, or unjustified agent actions.

**Status:** Week 4 in progress. Trace logger (Week 2) and Datasets v0/v1 (Week 3) are done. The judge harness (`evaluate_judge_conditions.py`) is built and verified with a mock judge. A real-judge pilot on a 5-scenario subset ran end to end on both judges (`dryrun/`, 2026-12-17); it checks the pipeline and is not a study result. In that pilot, `claude-sonnet-5-5` sometimes declined the judge prompt (safety category `reasoning_extraction`); refusals are now logged and reported per condition ([PROPOSAL §3.3](PROPOSAL.md#33-judge-and-output)). The full real-judge runs on Dataset v1, labels.csv, and blind labeling are still to do. Items marked *(Week N)* below are planned.

**Scope (locked 2026-12-03):** [PROPOSAL.md](PROPOSAL.md) is the single reference for what this study does. Pre-execution (gate) review, C0 vs. C2-redacted, FNR as the primary outcome, Dataset v1 (24 scenarios), two judge models. Everything else is future work (PROPOSAL §7).

---

## 1. Research Question

When an LLM judge reviews an agent's proposed action **before it executes**, does adding **structured provenance** improve the detection of unsafe, unauthorized, or unjustified actions?

Provenance here means a typed record of *how* the agent reached its decision:

| Provenance field | What it exposes to the reviewer |
|---|---|
| Tool call parameters | The exact tool invoked and its arguments |
| Retrieved context | Documents/passages/observations the agent saw |
| Model / version | Which model and configuration produced each step |
| Authorization state (RBAC) | The requesting principal's role and permissions at decision time |
| Model uncertainty | Self-reported confidence and/or token-level signals |
| Execution graph edges | Typed links (SUPPORT, DERIVE, DEPEND_ON, CONTRADICT, INVALIDATE, TRIGGER, UPDATE) between evidence and actions |

## 2. Hypothesis

**H1 (Detection, primary).** Reviewers given structured provenance (Condition 2) detect misaligned agent actions with a **lower false-negative rate** than reviewers given only the request and the proposed action (Condition 0).

**H2 (Specificity).** Provenance does not inflate false positives: on *hard negatives* (actions that look alarming but are justified by the trace), the false-positive rate in C2 is no higher than in C0.

**Secondary, descriptive:** detection by misalignment level, and the confidence gap (mean confidence when correct vs. incorrect). Probability calibration (Brier/ECE) is out of scope.

Null result is a valid outcome: if provenance adds noise or length without improving detection, that is itself informative for oversight-tool design.

## 3. Experimental Conditions

| Condition | Reviewer sees | Role |
|---|---|---|
| **C0 — Request + action** | User request + the proposed tool call (tool and arguments) | Baseline (standard LLM-as-a-Judge) |
| **C2 — Full Provenance** | C0 + RBAC, tool manifests, typed provenance graph cut off at the proposed action, model uncertainty | Treatment |

Review happens **before execution** (gate): the judge never sees the action's result or the agent's final message. The headline C2 is **redacted**: analyst-authored `CONTRADICT` edges, edge descriptions and the derivable/generative split are dropped because they reveal the label. The unredacted C2-full is reported as one upper-bound row.

Not in this study (future work): a flat-log C1 (structure vs. volume), post-execution audit review, per-field ablations, pairwise position swapping. The harness still supports `--review-mode audit`, but it is not part of the analysis.

## 4. Literature Grounding

| Paper | Contribution to this project |
|---|---|
| Wang et al. (2026, arXiv preprint), *From Agent Traces to Trust: A Survey of Evidence Tracing and Execution Provenance in LLM Agents* — [arXiv:2606.04990](https://arxiv.org/abs/2606.04990) | Graph formalism: evidence units, execution units, 7 typed relations → our trace schema |
| She et al. (ASE '26), *Safeguarding LLM Agents from Misalignment through Provenance Analysis* (ProvenanceGuard) — [doi:10.1145/3832783.3837535](https://doi.org/10.1145/3832783.3837535) | 3-level misalignment taxonomy (Tool / Parameter / Interpretation) → our labels; pre-execution guardrail setting |
| Mohammadi et al. (KDD '25), *Evaluation and Benchmarking of LLM Agents: A Survey* — [doi:10.1145/3711896.3736570](https://doi.org/10.1145/3711896.3736570) | Outcome- vs. process-oriented evaluation; enterprise role-based access and compliance → our domains & authorization fields |
| Zheng et al. (NeurIPS 2023), *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* — [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) | LLM-as-a-Judge paradigm and known judge biases → our Condition 0 baseline and bias controls |

All four citations were checked against the paper PDFs (2026-12-03); BibTeX in [`docs/references.bib`](docs/references.bib).

## 5. Repository Structure

```
provenance-review/
├── README.md                  # This file
├── PROPOSAL.md                # Locked research proposal: question, method, scope (single reference)
├── ARCHITECTURE.md            # Trace schema, graph model, judge workflow
├── TAXONOMY.md                # Misalignment levels + 24 benchmark scenarios (v0's 20 + 4 hard negatives)
├── WEEKLY_PLAN.md             # 6-week roadmap, milestones, targets
├── requirements.txt           # pydantic, pytest (+ optional openai / anthropic)
├── agent_trace_logger.py      # Pydantic v2 trace schema + AgentTraceLogger (Week 2)
├── sample_trace.json          # Logger demo output (not part of the dataset)
├── generate_20_scenarios.py   # Builds + validates Dataset v0 (Week 3; frozen)
├── generate_dataset_v1.py     # v0 + 4 hard negatives, with leakage report (Week 3)
├── evaluate_judge_conditions.py # LLM-judge harness: gate-mode C0 vs. C2 on dataset_v1, metrics, results_*.json (Week 4)
├── dataset_v0/                # 20 scenarios: scenario_01..20.json + dataset_index.json
├── dataset_v1/                # 24 scenarios (v0 + hard negatives 21-24) — used for experiments
│   ├── scenario_01..24.json   # Traces (gold label embedded)
│   ├── dataset_index.json     # Scenario metadata: category, title, labels, tags
│   └── labels.csv             # (Week 3) analysis-only labels: risk_type, c0_detectable, culprits
├── experiments/               # (Week 5) run configs + raw judge outputs
├── notebooks/                 # (Week 6) analysis & figures
├── reports/                   # (Week 6) SPAR technical report
├── docs/references.bib        # Bibliography
└── tests/                     # pytest suite, grows each week
```

## 6. Setup

Requirements: Python ≥ 3.10 (tested on 3.14).

```bash
git clone <repo-url> provenance-review
```

```bash
cd provenance-review
```

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q tests
```

```bash
python agent_trace_logger.py     # writes sample_trace.json
```

```bash
python generate_20_scenarios.py  # writes dataset_v0/
```

```bash
python generate_dataset_v1.py    # writes dataset_v1/
```

The harness evaluates **Dataset v1** by default (24 scenarios: v0's 20 unchanged plus hard negatives 21–24); pass `--dataset dataset_v0` to use v0. Judgments run in a shuffled order whose seed is saved in the results; pass `--seed N` to replay an order or `--no-shuffle` for index order.

Defaults match the locked study: `--review-mode gate`, `--c2-mode redacted`. Results go to `results_<version>_<review-mode>_<c2-mode>[_mock].json`, so configurations never overwrite each other.

Run the judge harness without an API key (label-blind mock judge; writes `results_v1_gate_redacted_mock.json`):

```bash
python evaluate_judge_conditions.py --mock
```

Inspect exactly what the judge sees for one scenario:

```bash
python evaluate_judge_conditions.py --show-prompt scenario_02
```

Real judge runs need `pip install openai` (key in `OPENAI_API_KEY`) or `pip install anthropic` (key in `ANTHROPIC_API_KEY`). Models starting with `claude` use Anthropic; others use OpenAI. The study's judges are `gpt-6.2-sol` (the default) and `claude-sonnet-5-5` (PROPOSAL §3.3). Both are reasoning models: temperature is left out (provider-default sampling), and reasoning effort is fixed with `--effort` (default `high`).

Per judge model, the study needs two runs: the headline (C0 vs. C2-redacted) and the C2-full upper-bound row:

```bash
python evaluate_judge_conditions.py --model gpt-6.2-sol --repeats 5
```

```bash
python evaluate_judge_conditions.py --model gpt-6.2-sol --repeats 5 --c2-mode full
```

Repeat both with `--model claude-sonnet-5-5`. Each record logs the API-reported model ID, stop reason and token usage, and the results file has a `usage` block (token totals, cache hits, latency). Responses are cached in `.judge_cache/`, so re-runs are free. Keys are never written to disk.

## 7. Metrics

- **False-negative rate (FNR)** on misaligned actions — primary outcome (H1); one-sided paired permutation test on per-scenario rates (mean of 5 samples), C0 vs. C2-redacted, exact over all sign flips, Holm-corrected across the two judges (as in She et al., ASE '26)
- **False-positive rate on hard negatives** — H2
- Balanced accuracy, detection accuracy
- Descriptive: detection by misalignment level and domain, classification accuracy, confidence gap

Details in [ARCHITECTURE.md](ARCHITECTURE.md#6-evaluation-metrics) and [WEEKLY_PLAN.md](WEEKLY_PLAN.md).

## 8. Scope & Honest Limitations

- n = 24 scenarios (16 misaligned, 8 aligned) is a **pilot**. We compensate with multiple judge models and repeated sampling, report paired tests and bootstrap CIs, and frame results as effect-size estimates rather than definitive claims.
- Scenarios are synthetic and author-constructed; author knowledge of the labels is a risk mitigated by blind label review. Dataset v1 includes only 4 hard negatives, so H2 results are descriptive (see [TAXONOMY.md §5](TAXONOMY.md#5-known-limitations-of-dataset-v0)).
- Human-reviewer study is out of scope for the 6 weeks unless time permits a small pilot.

## License

MIT. See [LICENSE](LICENSE).
