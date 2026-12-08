"""Task C2 -- TF-IDF + logistic regression router, scored on the held-out split.

Trains on the C1 training split only (the Pipeline fits TF-IDF on train
only, so nothing leaks from test), scores accuracy + macro-F1 on the
held-out 20%, and logs params, metrics, confusion matrix and the model
to MLflow (local ./mlruns store).

Run:  python src/c2_train.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASE, DESKS, RESULTS_DIR, SAMPLE_CSV, SEED

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

# Baseline configuration (B1 later changes one thing at a time from here).
PARAMS = {
    "tfidf_ngram_range": "(1, 2)",
    "tfidf_lowercase": True,
    "tfidf_max_features": None,
    "logreg_C": 1.0,
    "logreg_penalty": "l2 (sklearn default)",
    "logreg_solver": "lbfgs",
    "logreg_max_iter": 1000,
    "logreg_class_weight": None,
    "seed": SEED,
}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SAMPLE_CSV)
    df["narrative"] = df["narrative"].fillna("")
    split_ids = pd.read_csv(RESULTS_DIR / "split_ids.csv")
    data = df.merge(split_ids[["complaint_id", "split"]], on="complaint_id", how="inner")
    train = data[data["split"] == "train"]
    test = data[data["split"] == "test"]
    assert len(train) + len(test) == len(df), "split_ids do not cover the sample"

    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            (
                "logreg",
                LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=SEED),
            ),
        ]
    )
    pipe.fit(train["narrative"], train["desk"])
    pred = pipe.predict(test["narrative"])

    acc = accuracy_score(test["desk"], pred)
    macro_f1 = f1_score(test["desk"], pred, average="macro")
    misroutes_per_1000 = (1.0 - acc) * 1000.0

    cm = confusion_matrix(test["desk"], pred, labels=DESKS)
    cm_df = pd.DataFrame(cm, index=[f"true:{d}" for d in DESKS], columns=DESKS)
    cm_path = RESULTS_DIR / "confusion_matrix_c2.csv"
    cm_df.to_csv(cm_path)

    report = classification_report(test["desk"], pred, labels=DESKS, digits=4, zero_division=0)
    (RESULTS_DIR / "classification_report_c2.txt").write_text(report)

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(DESKS)), DESKS, rotation=45, ha="left", fontsize=8)
    ax.set_yticks(range(len(DESKS)), DESKS, fontsize=8)
    ax.set_xlabel("Predicted desk")
    ax.set_ylabel("True desk")
    ax.set_title("C2 TF-IDF + logistic regression -- held-out confusion matrix")
    for i in range(len(DESKS)):
        for j in range(len(DESKS)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    cm_png = RESULTS_DIR / "confusion_matrix_c2.png"
    fig.savefig(cm_png, dpi=150)
    plt.close(fig)

    metrics = {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "misroutes_per_1000": round(float(misroutes_per_1000), 1),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
    }
    (RESULTS_DIR / "c2_metrics.json").write_text(json.dumps(metrics, indent=2))

    # --- MLflow -------------------------------------------------------------
    # MLflow 3.x: sqlite backend (file store is maintenance-mode/blocked).
    mlflow.set_tracking_uri(f"sqlite:///{BASE / 'mlflow.db'}")
    mlflow.set_experiment("halden-credit-complaint-desk-triage")
    with mlflow.start_run(run_name="c2-tfidf-logreg-baseline"):
        mlflow.set_tag("task", "C2")
        mlflow.set_tag("data_file", "halden_sample.csv")
        mlflow.log_params(PARAMS)
        mlflow.log_metrics(
            {
                "accuracy": float(acc),
                "macro_f1": float(macro_f1),
                "misroutes_per_1000": float(misroutes_per_1000),
            }
        )
        mlflow.log_artifact(str(cm_path))
        mlflow.log_artifact(str(cm_png))
        mlflow.log_artifact(str(RESULTS_DIR / "classification_report_c2.txt"))
        mlflow.log_artifact(str(RESULTS_DIR / "audit.json"))
        # NOTE: the fitted pipeline is deliberately NOT logged as a model
        # artifact -- at full TF-IDF vocabulary it serialises to ~246 MB,
        # over GitHub's 100 MB file limit. It is fully reproducible from
        # this script (params + seed logged above) in ~45 s.

    print(f"Train n={len(train):,}  Test n={len(test):,}")
    print(f"Accuracy (held-out):  {acc:.4f}")
    print(f"Macro-F1 (held-out):  {macro_f1:.4f}")
    print(f"Misroutes per 1,000:  {misroutes_per_1000:.0f}")
    print("\n" + report)
    print("Wrote: results/c2_metrics.json, results/confusion_matrix_c2.csv/.png,")
    print("       results/classification_report_c2.txt  +  MLflow run 'c2-tfidf-logreg-baseline'")


if __name__ == "__main__":
    main()
