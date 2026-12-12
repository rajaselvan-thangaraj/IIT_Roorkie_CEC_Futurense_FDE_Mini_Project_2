"""Task B1 -- three more classical experiments in MLflow, ONE change at a time.

Baseline (already logged in C2): TF-IDF (1,2) + logreg C=1.0, no class weights
-> acc 0.8535, macro-F1 0.6724 on the held-out split.
Each experiment below changes exactly one thing from that baseline:
  b1-balanced : class_weight='balanced' only
  b1-ngram13  : TF-IDF ngram_range (1,3) only
  b1-C0.1     : logreg C=0.1 only (stronger regularisation)
Winner is chosen by macro-F1 (see results/b1_experiments.json for why
accuracy would mislead: Credit reporting is 60.4% of the held-out set).

Run:  python src/b1_tuning.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASE, DESKS, RESULTS_DIR, SAMPLE_CSV, SEED

import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

EXPERIMENTS = [
    ("b1-balanced", {"class_weight": "balanced"}, "class_weight balanced (only change)"),
    ("b1-ngram13", {"ngram_range": (1, 3)}, "TF-IDF ngram (1,3) (only change)"),
    ("b1-C0.1", {"C": 0.1}, "logreg C=0.1 (only change)"),
]


def run_one(name: str, change: dict, train, test):
    ngram = change.get("ngram_range", (1, 2))
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=ngram, lowercase=True)),
        ("logreg", LogisticRegression(
            C=change.get("C", 1.0),
            class_weight=change.get("class_weight"),
            solver="lbfgs", max_iter=1000, random_state=SEED)),
    ])
    pipe.fit(train["narrative"], train["desk"])
    pred = pipe.predict(test["narrative"])
    acc = accuracy_score(test["desk"], pred)
    macro = f1_score(test["desk"], pred, average="macro", labels=DESKS, zero_division=0)
    cm = confusion_matrix(test["desk"], pred, labels=DESKS)
    cm_path = RESULTS_DIR / f"confusion_matrix_{name}.csv"
    pd.DataFrame(cm, index=[f"true:{d}" for d in DESKS], columns=DESKS).to_csv(cm_path)

    mlflow.set_tracking_uri(f"sqlite:///{BASE / 'mlflow.db'}")
    mlflow.set_experiment("halden-credit-complaint-desk-triage")
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("task", "B1")
        mlflow.log_params({
            "tfidf_ngram_range": str(ngram),
            "tfidf_lowercase": True,
            "logreg_C": change.get("C", 1.0),
            "logreg_class_weight": change.get("class_weight"),
            "logreg_solver": "lbfgs", "logreg_max_iter": 1000, "seed": SEED,
            "change_from_baseline": change,
        })
        mlflow.log_metrics({"accuracy": float(acc), "macro_f1": float(macro),
                            "misroutes_per_1000": float((1 - acc) * 1000)})
        mlflow.log_artifact(str(cm_path))
    print(f"{name}: acc={acc:.4f} macro-F1={macro:.4f}")
    return {"run": name, "change": str(change), "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro), 4),
            "misroutes_per_1000": round(float((1 - acc) * 1000), 1)}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SAMPLE_CSV)
    df["narrative"] = df["narrative"].fillna("")
    split_ids = pd.read_csv(RESULTS_DIR / "split_ids.csv")
    data = df.merge(split_ids[["complaint_id", "split"]], on="complaint_id", how="inner")
    train, test = data[data.split == "train"], data[data.split == "test"]

    baseline = {"run": "c2-tfidf-logreg-baseline", "change": "none (C2)",
                "accuracy": 0.8535, "macro_f1": 0.6724, "misroutes_per_1000": 146.5}
    results = [baseline] + [run_one(n, c, train, test) for n, c, _ in EXPERIMENTS]
    winner = max(results, key=lambda r: r["macro_f1"])

    summary = {
        "experiments": results,
        "winner_by_macro_f1": winner,
        "why_macro_f1_not_accuracy": (
            "Accuracy on this held-out split is dominated by Credit reporting (60.4%): "
            "always predicting it scores 0.604 with zero reading. A config can raise "
            "accuracy while routing every Other-lending customer wrongly. Macro-F1 "
            "averages F1 equally over the 8 desks, so a variant only wins by actually "
            "improving small-desk routing -- which is where Halden's customers wait "
            "longest when misrouted."
        ),
    }
    (RESULTS_DIR / "b1_experiments.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(results).to_csv(RESULTS_DIR / "b1_experiments.csv", index=False)
    print(f"\nWinner by macro-F1: {winner['run']} (macro-F1 {winner['macro_f1']}, acc {winner['accuracy']})")


if __name__ == "__main__":
    main()
