"""Task B3 -- second prompt step: routed complaint -> holding-reply JSON.

Input per complaint: the eval-40 complaint + its routed desk (LLM v1 output
from C3). Output must be JSON with fields desk / reply / needs_human.
Runs on all eval-40 (40 calls), saves every raw response, validates
defensively (strip fences, locate object, parse, schema-check), and
reports how many outputs were valid JSON with the right fields.

Resume-safe like C3 (saved records are skipped, never re-called) and
paced at 4.2s/call for Google's 15 req/min free-tier limit.

Run:  python src/b3_reply.py
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASE, DATA_DIR, DESKS, RESULTS_DIR
from llm_client import MODEL, PROVIDER, llm_call
import llm_client

import mlflow
import pandas as pd

PROMPT_PATH = BASE / "prompts" / "reply_v1.txt"
RAW_PATH = RESULTS_DIR / "b3_reply_raw.jsonl"
CSV_PATH = RESULTS_DIR / "b3_reply_results.csv"


def validate(raw: str) -> tuple:
    """Return (parsed_or_None, error_or_None). Valid = JSON object with
    desk in the 8 desks (str), reply non-empty str, needs_human bool."""
    cleaned = re.sub(r"```(?:json)?", "", raw.strip()).strip()
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        return None, "no JSON object found"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e}"
    if not isinstance(obj, dict):
        return None, "JSON is not an object"
    if not {"desk", "reply", "needs_human"} <= set(obj):
        return None, f"missing fields: {sorted({'desk','reply','needs_human'} - set(obj))}"
    if obj["desk"] not in DESKS:
        return None, f"desk not one of 8: {obj['desk']!r}"
    if not isinstance(obj["reply"], str) or not obj["reply"].strip():
        return None, "reply empty/not a string"
    if type(obj["needs_human"]) is not bool:
        return None, "needs_human not a boolean"
    return obj, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay-seconds", type=float, default=4.2)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eval40 = pd.read_csv(DATA_DIR / "eval40.csv")
    routed = pd.read_csv(RESULTS_DIR / "llm_eval40_results.csv")[["complaint_id", "mapped_desk", "true_desk"]]
    data = eval40.merge(routed, on="complaint_id", how="inner")
    assert len(data) == 40

    records, done = [], set()
    if RAW_PATH.exists():
        for line in RAW_PATH.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                records.append(rec)
                done.add(rec["complaint_id"])
        if done:
            print(f"Resuming: {len(done)} reply calls already saved.")
    llm_client.CALL_COUNT = len(records)

    template = PROMPT_PATH.read_text()
    with open(RAW_PATH, "a") as fh:
        for _, r in data.iterrows():
            cid = int(r["complaint_id"])
            if cid in done:
                continue
            prompt = template.replace("{routed_desk}", str(r["mapped_desk"])).replace("{complaint}", str(r["narrative"]))
            raw = llm_call(prompt)
            parsed, err = validate(raw)
            rec = {
                "complaint_id": cid, "true_desk": r["true_desk"], "routed_desk": r["mapped_desk"],
                "prompt": prompt, "raw_response": raw,
                "valid": parsed is not None, "error": err,
                "desk": parsed["desk"] if parsed else None,
                "reply": parsed["reply"] if parsed else None,
                "needs_human": parsed["needs_human"] if parsed else None,
                "desk_matches_routed": bool(parsed and parsed["desk"] == r["mapped_desk"]),
            }
            records.append(rec)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"{cid}: valid={rec['valid']} desk_match={rec['desk_matches_routed']}")
            if args.delay_seconds > 0:
                time.sleep(args.delay_seconds)

    out = pd.DataFrame(records)
    out.drop(columns=["prompt"], errors="ignore").to_csv(CSV_PATH, index=False)
    valid_n = int(out["valid"].sum())
    desk_match_n = int(out["desk_matches_routed"].sum())
    metrics = {
        "n_eval": int(len(out)), "n_valid_json": valid_n,
        "valid_rate": round(valid_n / len(out), 4),
        "n_desk_matches_routed": desk_match_n,
        "n_needs_human_true": int((out["needs_human"] == True).sum()),  # noqa: E712
        "n_calls_this_run_file": int(len(out)),
        "provider": PROVIDER, "model": MODEL,
    }
    (RESULTS_DIR / "b3_reply_metrics.json").write_text(json.dumps(metrics, indent=2))

    mlflow.set_tracking_uri(f"sqlite:///{BASE / 'mlflow.db'}")
    mlflow.set_experiment("halden-credit-complaint-desk-triage")
    with mlflow.start_run(run_name="b3-reply-step-v1"):
        mlflow.set_tag("task", "B3")
        mlflow.log_params({"provider": PROVIDER, "model": MODEL, "prompt_file": "prompts/reply_v1.txt"})
        mlflow.log_metrics({"valid_json_count": float(valid_n), "valid_rate": float(metrics["valid_rate"]),
                            "desk_match_count": float(desk_match_n), "n_unparseable": float(len(out) - valid_n)})
        mlflow.log_artifact(str(PROMPT_PATH))
        mlflow.log_artifact(str(RAW_PATH))
        mlflow.log_artifact(str(CSV_PATH))
        mlflow.log_artifact(str(RESULTS_DIR / "b3_reply_metrics.json"))

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
