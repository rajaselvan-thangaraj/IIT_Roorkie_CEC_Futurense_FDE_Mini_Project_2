# Halden Credit — Complaint Desk Triage

Forward Deployed Engineering certification mini-project (deadline: 13 Dec 2026).

Halden Credit's complaint team routes free-text complaints to one of eight desks.
This repo builds two routers — a classical TF-IDF + logistic-regression model and
an LLM prompted per complaint — compares them on identical data, and (Tier A)
tests both against prompt-injection attacks and guardrails.

Desks: Bank and transfers · Cards · Credit reporting · Debt collection ·
Mortgage · Other lending · Student loan · Vehicle loan.

## Status

- [x] **C1** — data audit + fixed-seed stratified 80/20 split (`src/c1_audit.py`)
- [x] **C2** — TF-IDF + logistic-regression router, held-out metrics + confusion
      matrix logged to MLflow (`src/c2_train.py`)
- [x] **C3** — LLM router (Google `gemini-3.5-flash-lite`, `prompts/router_v1.txt`)
      on personal eval-40: accuracy 0.825, 0 unparseable, MLflow run
      `c3-llm-router-v1`. OpenRouter fallback (`meta/muse-ember-1.1:free`) also
      smoke-verified. Classical router scored on the same eval-40: 0.675
      (`src/c4_classical_eval40.py`).
- [x] **C4** — same-eval-40 comparison: classical 0.675/0.618/325 vs LLM
      0.825/0.801/175 (acc/macro-F1/misroutes-per-1000) + business observation
      (`src/c4_compare.py`, `results/comparison_table.csv`)
- [x] **C5** — gate evidence (`gate_evidence.md`): complaint 7879445, v1 said
      Credit reporting, corrected prompt v2 → Other lending ✓
- [ ] B1–B4, A1–A3, bonus — see `memo.md` (in progress)

## Data

Source files come from the project pack (`halden_data_pack.zip`), which is not
committed to git (23 MB). To reproduce:

```bash
mkdir -p data
unzip -o <path-to>/halden_data_pack.zip halden_sample.csv -d data/
# eval_pool.csv / drift_window.csv are added the same way when needed.
# NOTE: eval_pool.csv is never read directly -- eval-40 is drawn from it
# with make_eval40.py, seeded by learner ID (task C3).
```

## Setup & run (C1 + C2)

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/c1_audit.py   # audit tables + split_ids.csv  (~5 s)
python src/c2_train.py   # train, score held-out, log to MLflow (~45 s)
```

Outputs land in `results/` (`audit.json`, `desk_mix.csv`, `split_ids.csv`,
`c2_metrics.json`, `confusion_matrix_c2.csv/.png`,
`classification_report_c2.txt`) and in MLflow (`mlflow.db` + `mlruns/`,
experiment `halden-credit-complaint-desk-triage`, run `c2-tfidf-logreg-baseline`).

Browse experiments:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000
```

Notes:
- Split: 80/20, stratified by desk, seed 42 (`src/config.py`) — every later
  task reuses `results/split_ids.csv` so comparisons stay identical.
- The fitted pipeline is **not** committed as an MLflow model artifact:
  at full TF-IDF vocabulary it serialises to ~246 MB (over GitHub's 100 MB
  file limit). Params + seed are logged; rerunning `src/c2_train.py`
  reproduces it exactly.
- Only files from the project pack are ever sent to LLM providers (from C3 on).

## Headline C1/C2 numbers

| Measure | Value |
|---|---|
| Complaints | 20,000 |
| Largest desk (Credit reporting) | 60.43% → majority-baseline accuracy 0.6043 |
| Smallest desk (Other lending) | 1.48% |
| Narrative length | median 790 chars, 99th pct 4,826 chars |
| Contain mask token `XXXX` | 84.95% |
| Share first-60-chars opening with another | 5,174 (25.9%; 5,319 case-insensitive) |
| Classical router, held-out accuracy | 0.8535 |
| Classical router, held-out macro-F1 | 0.6724 |
| Misroutes per 1,000 complaints | 146.5 |

Per-desk detail (incl. the weak small-desk recall behind the accuracy /
macro-F1 gap) is in `results/classification_report_c2.txt`.
