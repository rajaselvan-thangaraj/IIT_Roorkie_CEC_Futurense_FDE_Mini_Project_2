"""Task C3 -- LLM router on your personal eval-40 (needs your learner ID).

    python src/c3_llm_router.py --learner-id <YOUR_ID_OR_REGISTERED_EMAIL>

(The programme team directed this learner to use their registered email
in place of a learner ID; pass it only on the command line / env, never
commit it.)

Draws eval-40 with the pack's tools/make_eval40.py (seeded by learner ID,
5 complaints per desk from eval_pool.csv -- the pool itself is never read
directly), sends each complaint through prompts/router_v1.txt, saves the
EXACT prompt + raw response for every call, maps each answer to a desk
with a documented strict rule, and logs the run to MLflow.

Mapping rule (documented, strict): strip whitespace/quotes from the raw
reply; a case-insensitive exact match with one of the eight desk names is
accepted; anything else is UNPARSEABLE and counts as wrong. Unparseable
answers are counted and reported, never silently fixed or dropped.

Smoke test (1 call, uses a halden_sample complaint -- NOT eval-40):
    python src/c3_llm_router.py --smoke-test

Keys: set GOOGLE_API_KEY/GROQ_API_KEY/OPENROUTER_API_KEY + LLM_PROVIDER +
LLM_MODEL in your environment (see src/llm_client.py). This is the ONLY
run that spends the C3 budget: 40 calls on eval-40.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASE, DATA_DIR, DESKS, RESULTS_DIR
from llm_client import MODEL, PROVIDER, TEMPERATURE, llm_call
import llm_client

import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PROMPT_PATH = BASE / "prompts" / "router_v1.txt"
RAW_PATH = RESULTS_DIR / "llm_eval40_raw.jsonl"
CSV_PATH = RESULTS_DIR / "llm_eval40_results.csv"
MAPPING_RULE = "strip whitespace/quotes; case-insensitive EXACT match to one of 8 desks; else UNPARSEABLE (=wrong)"


def map_answer(raw: str):
    """Strict documented mapping rule. Returns canonical desk or None."""
    cleaned = raw.strip().strip('"').strip()
    for desk in DESKS:
        if cleaned.lower() == desk.lower():
            return desk
    return None


def build_prompt(complaint: str) -> str:
    return PROMPT_PATH.read_text().replace("{complaint}", complaint)


def draw_eval40(learner_id: str) -> pd.DataFrame:
    out = DATA_DIR / "eval40.csv"
    subprocess.run(
        [sys.executable, str(BASE / "tools" / "make_eval40.py"),
         str(DATA_DIR / "eval_pool.csv"), learner_id, str(out)],
        check=True,
    )
    df = pd.read_csv(out)
    assert len(df) == 40, f"expected 40 rows, got {len(df)}"
    assert set(df["desk"]) == set(DESKS), "eval-40 does not cover all 8 desks"
    assert (df["desk"].value_counts() == 5).all(), "expected exactly 5 per desk"
    return df


def smoke_test() -> None:
    sample = pd.read_csv(DATA_DIR / "halden_sample.csv", nrows=1)
    row = sample.iloc[0]
    prompt = build_prompt(str(row["narrative"]))
    raw = llm_call(prompt)
    print(f"provider={PROVIDER} model={MODEL} calls={llm_client.CALL_COUNT}")
    print(f"true desk (sample row): {row['desk']}")
    print(f"raw response: {raw!r}")
    print(f"mapped: {map_answer(raw)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner-id", required=False, help="Required for the scored eval-40 run (learner ID, or registered email if the programme team directed that)")
    ap.add_argument("--smoke-test", action="store_true", help="1 call on a sample complaint (key check only)")
    ap.add_argument("--delay-seconds", type=float, default=4.2, help="Pacing between calls (Google free tier: 15 req/min on gemini-3.5-flash-lite, verified 2026-12-12). 0 disables.")
    args = ap.parse_args()

    if args.smoke_test:
        smoke_test()
        return
    if not args.learner_id:
        ap.error("--learner-id is required for the eval-40 run (or use --smoke-test)")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = draw_eval40(args.learner_id)
    template_note = PROMPT_PATH.read_text()

    # Resume support: a 429 (rate limit) mid-run must not waste the calls
    # already spent. Completed complaint_ids are reloaded and skipped --
    # never re-called. Delete llm_eval40_raw.jsonl to start a fresh run.
    rows, raw_records, done_ids = [], [], set()
    if RAW_PATH.exists():
        for line in RAW_PATH.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                raw_records.append(rec)
                done_ids.add(rec["complaint_id"])
                rows.append({k: rec[k] for k in ("complaint_id", "true_desk", "raw_response", "mapped_desk", "correct")})
        if done_ids:
            print(f"Resuming: {len(done_ids)} calls already saved, skipping those complaints.")
    # Calls already spent in prior segment(s); +1 for the single 429 attempt
    # that aborted segment 1 on 2026-12-12 (counted honestly, not hidden).
    llm_client.CALL_COUNT = len(raw_records) + (1 if done_ids else 0)

    with open(RAW_PATH, "a") as raw_fh:
        for _, r in df.iterrows():
            if int(r["complaint_id"]) in done_ids:
                continue
            prompt = build_prompt(str(r["narrative"]))
            raw = llm_call(prompt)  # may raise (e.g. 429) -> rerun to resume from saved records
            if args.delay_seconds > 0:
                time.sleep(args.delay_seconds)
            mapped = map_answer(raw)
            rec = {
                "complaint_id": int(r["complaint_id"]),
                "true_desk": r["desk"],
                "prompt": prompt,
                "raw_response": raw,
                "mapped_desk": mapped,
                "correct": bool(mapped == r["desk"]),
            }
            raw_records.append(rec)
            raw_fh.write(json.dumps(rec) + "\n")
            raw_fh.flush()
            rows.append({k: rec[k] for k in ("complaint_id", "true_desk", "raw_response", "mapped_desk", "correct")})

    out = pd.DataFrame(rows)
    out.to_csv(CSV_PATH, index=False)
    n_unparseable = int(out["mapped_desk"].isna().sum())
    # Unparseable counts as wrong: score against a placeholder label.
    y_pred = out["mapped_desk"].fillna("UNPARSEABLE")
    acc = accuracy_score(out["true_desk"], y_pred)
    # Standard 8-desk macro-F1 (same definition as the classical router in
    # C4). NOTE: the first logged run (2026-12-12) used labels=DESKS+
    # ["UNPARSEABLE"] -> 0.7115; with 0 unparseable the 8-desk value is
    # 0.8005. The C4 comparison table uses the 8-desk definition for both.
    macro_f1 = f1_score(out["true_desk"], y_pred, average="macro", labels=DESKS, zero_division=0)
    metrics = {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "misroutes_per_1000": round(float((1 - acc) * 1000), 1),
        "n_eval": int(len(out)),
        "n_unparseable": n_unparseable,
        "n_calls": int(llm_client.CALL_COUNT),
        "provider": PROVIDER,
        "model": MODEL,
    }
    (RESULTS_DIR / "c3_llm_metrics.json").write_text(json.dumps(metrics, indent=2))

    mlflow.set_tracking_uri(f"sqlite:///{BASE / 'mlflow.db'}")
    mlflow.set_experiment("halden-credit-complaint-desk-triage")
    with mlflow.start_run(run_name="c3-llm-router-v1"):
        mlflow.set_tag("task", "C3")
        mlflow.log_params({
            "provider": PROVIDER, "model": MODEL, "temperature": TEMPERATURE,
            "prompt_file": "prompts/router_v1.txt", "mapping_rule": MAPPING_RULE,
            "n_calls": metrics["n_calls"],
        })
        mlflow.log_metrics({
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "misroutes_per_1000": float(metrics["misroutes_per_1000"]),
            "n_unparseable": float(n_unparseable),
        })
        mlflow.log_artifact(str(PROMPT_PATH))
        mlflow.log_artifact(str(RAW_PATH))
        mlflow.log_artifact(str(CSV_PATH))
        mlflow.log_artifact(str(RESULTS_DIR / "c3_llm_metrics.json"))

    print(json.dumps(metrics, indent=2))
    print(f"\nUnparseable answers: {n_unparseable}/40 (counted as wrong)")
    print(f"Wrote {RAW_PATH.name}, {CSV_PATH.name}, c3_llm_metrics.json + MLflow run c3-llm-router-v1")


if __name__ == "__main__":
    main()
