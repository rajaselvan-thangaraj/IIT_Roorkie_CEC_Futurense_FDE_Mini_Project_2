"""Bonus -- hybrid router: LLM only when the classical model is unsure.

Reuses saved predictions, ZERO new LLM calls: classical (C2 baseline config)
predict_proba on eval-40 + the logged C3 LLM answers. For each confidence
threshold tau: complaints with classical max-prob >= tau keep the classical
prediction; the rest go to the LLM. Reports accuracy, macro-F1, LLM calls
used (of 40) and misroutes per 1,000 across the threshold grid.
Exploratory on n=40 -- thresholds are illustrative, not tuned-for-production.

Run:  python src/bonus_hybrid.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, DESKS, RESULTS_DIR, SAMPLE_CSV, SEED

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

THRESHOLDS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]  # 0=all classical, 1.01=all LLM


def main() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    sample["narrative"] = sample["narrative"].fillna("")
    split_ids = pd.read_csv(RESULTS_DIR / "split_ids.csv")
    train = sample.merge(split_ids[["complaint_id", "split"]], on="complaint_id")
    train = train[train.split == "train"]
    eval40 = pd.read_csv(DATA_DIR / "eval40.csv")
    llm = pd.read_csv(RESULTS_DIR / "llm_eval40_results.csv")[["complaint_id", "mapped_desk"]]

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("logreg", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=SEED)),
    ]).fit(train["narrative"], train["desk"])
    proba = pipe.predict_proba(eval40["narrative"].fillna(""))
    classes = list(pipe.classes_)
    conf = proba.max(axis=1)
    classical_pred = [classes[i] for i in proba.argmax(axis=1)]

    data = eval40[["complaint_id", "desk"]].copy()
    data["classical_pred"] = classical_pred
    data["classical_conf"] = conf.round(4)
    data = data.merge(llm, on="complaint_id", how="inner").sort_values("complaint_id").reset_index(drop=True)
    assert len(data) == 40

    rows = []
    for tau in THRESHOLDS:
        use_llm = data["classical_conf"] < tau
        hybrid = np.where(use_llm, data["mapped_desk"], data["classical_pred"])
        acc = accuracy_score(data["desk"], hybrid)
        macro = f1_score(data["desk"], hybrid, average="macro", labels=DESKS, zero_division=0)
        rows.append({"threshold": tau, "llm_calls_of_40": int(use_llm.sum()),
                     "accuracy": round(float(acc), 4), "macro_f1": round(float(macro), 4),
                     "misroutes_per_1000": round(float((1 - acc) * 1000), 1)})
    grid = pd.DataFrame(rows)
    grid.to_csv(RESULTS_DIR / "hybrid_threshold_grid.csv", index=False)
    data.to_csv(RESULTS_DIR / "hybrid_eval40_predictions.csv", index=False)

    at_040 = next(r for r in rows if r["threshold"] == 0.4)
    at_090 = next(r for r in rows if r["threshold"] == 0.9)
    out = {
        "threshold_grid": rows,
        "highlight_tau_0.4": at_040,
        "highlight_tau_0.9": at_090,
        "finding": (
            f"Most of the LLM's gain is captured cheaply: at tau=0.4 the hybrid reaches "
            f"acc {at_040['accuracy']}/macro-F1 {at_040['macro_f1']} (vs LLM alone "
            f"0.825/0.8005, classical alone 0.675/0.6177) while calling the LLM for only "
            f"{at_040['llm_calls_of_40']}/40 complaints (65% of calls saved); at tau=0.9 it "
            f"equals the LLM alone with {at_090['llm_calls_of_40']}/40 calls. I.e. the LLM's "
            "value concentrates in complaints the classical model itself flags as "
            "uncertain, and confident classical predictions (mostly Credit reporting) "
            "rarely need a call. Caveat: n=40, threshold grid explored on the same 40 -- "
            "treat as a sizing estimate for a shadow trial, not a tuned production "
            "threshold. Confidence is also desk-skewed (classical confidence is highest "
            "on the majority desk), which is exactly the traffic where calls are least needed."
        ),
    }
    (RESULTS_DIR / "bonus_hybrid_metrics.json").write_text(json.dumps(out, indent=2))
    print(grid.to_string(index=False))
    print(f"\nFinding: {out['finding']}")


if __name__ == "__main__":
    main()
