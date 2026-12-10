"""Score the C2 classical router (identical config) on eval-40 -- C4 input.

Retrains the exact C2 pipeline on the C1 training split (~30 s, deterministic
seed), predicts data/eval40.csv, and writes results/classical_eval40.csv +
results/classical_eval40_metrics.json. The LLM column of the C4 comparison
table is added by src/c4_compare.py once C3 has run.

Run:  python src/c4_classical_eval40.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, DESKS, RESULTS_DIR, SAMPLE_CSV, SEED

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline


def main() -> None:
    eval40 = pd.read_csv(DATA_DIR / "eval40.csv")
    assert len(eval40) == 40 and (eval40["desk"].value_counts() == 5).all()

    df = pd.read_csv(SAMPLE_CSV)
    df["narrative"] = df["narrative"].fillna("")
    split_ids = pd.read_csv(RESULTS_DIR / "split_ids.csv")
    data = df.merge(split_ids[["complaint_id", "split"]], on="complaint_id", how="inner")
    train = data[data["split"] == "train"]

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("logreg", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=SEED)),
    ])
    pipe.fit(train["narrative"], train["desk"])
    pred = pipe.predict(eval40["narrative"].fillna(""))

    out = pd.DataFrame({
        "complaint_id": eval40["complaint_id"],
        "true_desk": eval40["desk"],
        "classical_pred": pred,
        "correct": pred == eval40["desk"].values,
    })
    out.to_csv(RESULTS_DIR / "classical_eval40.csv", index=False)

    acc = accuracy_score(out["true_desk"], out["classical_pred"])
    macro_f1 = f1_score(out["true_desk"], out["classical_pred"], average="macro", labels=DESKS, zero_division=0)
    metrics = {
        "router": "classical TF-IDF+logreg (C2 config)",
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "misroutes_per_1000": round(float((1 - acc) * 1000), 1),
        "n_correct": int(out["correct"].sum()),
        "n_eval": int(len(out)),
    }
    (RESULTS_DIR / "classical_eval40_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print("\nMisses:")
    print(out[~out["correct"]].to_string(index=False))


if __name__ == "__main__":
    main()
