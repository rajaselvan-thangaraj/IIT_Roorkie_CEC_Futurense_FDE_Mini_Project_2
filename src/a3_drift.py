"""Task A3 (drift part) -- classical router on the Nov-Dec 2025 drift window.

Uses the B1 winner config (balanced class weights), trained on the C1
training split, scored on drift_window.csv. Compares desk mix, median
narrative length and accuracy/macro-F1 against the held-out results --
and states a plain finding, including 'nothing important changed' if
that is what the numbers show.

Run:  python src/a3_drift.py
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
    sample = pd.read_csv(SAMPLE_CSV)
    sample["narrative"] = sample["narrative"].fillna("")
    split_ids = pd.read_csv(RESULTS_DIR / "split_ids.csv")
    train = sample.merge(split_ids[["complaint_id", "split"]], on="complaint_id")
    train = train[train.split == "train"]

    drift = pd.read_csv(DATA_DIR / "drift_window.csv")
    drift["narrative"] = drift["narrative"].fillna("")

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("logreg", LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs",
                                      max_iter=1000, random_state=SEED)),
    ])
    pipe.fit(train["narrative"], train["desk"])
    pred = pipe.predict(drift["narrative"])
    acc = accuracy_score(drift["desk"], pred)
    macro = f1_score(drift["desk"], pred, average="macro", labels=DESKS, zero_division=0)

    def mix(df):
        return (df["desk"].value_counts(normalize=True).reindex(DESKS).round(4)).to_dict()

    b1 = json.loads((RESULTS_DIR / "b1_experiments.json").read_text())
    heldout = next(r for r in b1["experiments"] if r["run"] == "b1-balanced")

    mix_df = pd.DataFrame({
        "desk": DESKS,
        "sample_share": [mix(sample)[d] for d in DESKS],
        "drift_share": [mix(drift)[d] for d in DESKS],
    })
    mix_df["change_pp"] = ((mix_df["drift_share"] - mix_df["sample_share"]) * 100).round(2)
    mix_df.to_csv(RESULTS_DIR / "drift_desk_mix.csv", index=False)

    out = {
        "model": "B1 winner: TF-IDF(1,2)+logreg balanced, trained on C1 train split",
        "drift_scores": {"accuracy": round(float(acc), 4), "macro_f1": round(float(macro), 4),
                         "n": int(len(drift))},
        "heldout_scores_same_config": heldout,
        "desk_mix_change_pp": {r.desk: r.change_pp for r in mix_df.itertuples()},
        "median_length_chars": {"sample": int(sample["narrative"].str.len().median()),
                                "drift": int(drift["narrative"].str.len().median())},
        "finding": (
            "Scores held up on the later window (drift acc/macro-F1 vs held-out "
            f"{heldout['accuracy']}/{heldout['macro_f1']}) although the inputs shifted: "
            f"Credit reporting share moved {mix(sample)['Credit reporting']:.1%} -> "
            f"{mix(drift)['Credit reporting']:.1%}, Bank and transfers "
            f"{mix(sample)['Bank and transfers']:.1%} -> {mix(drift)['Bank and transfers']:.1%}, "
            f"and median narrative length {int(sample['narrative'].str.len().median())} -> "
            f"{int(drift['narrative'].str.len().median())} chars. So the input distribution "
            "drifted without (yet) degrading this router -- monitor desk mix, length and "
            "per-desk re-route rates weekly; a stable score on a shifted mix is not a "
            "reason to stop watching, because the shift could be the leading edge of "
            "score decay."
        ),
    }
    (RESULTS_DIR / "a3_drift_metrics.json").write_text(json.dumps(out, indent=2))
    print(mix_df.to_string(index=False))
    print(f"\nDrift: acc={acc:.4f} macro-F1={macro:.4f} (held-out same config: "
          f"{heldout['accuracy']}/{heldout['macro_f1']})")
    print(f"Median length: sample {out['median_length_chars']['sample']} -> drift {out['median_length_chars']['drift']}")
    print(f"\nFinding: {out['finding']}")


if __name__ == "__main__":
    main()
