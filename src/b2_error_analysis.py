"""Task B2 (part 1) -- confused pairs, misroute examples, grouped re-split.

Retrains the C2 baseline config identically, predicts the held-out split,
ranks confused desk pairs, saves 5 misrouted examples per top pair for
hand-reading, then re-splits with GroupShuffleSplit on first-60-chars
(templates never straddle train/test) and rescores the same config.

Run:  python src/b2_error_analysis.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DESKS, RESULTS_DIR, SAMPLE_CSV, SEED

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline


def make_pipe():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("logreg", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=SEED)),
    ])


def score(pipe, df):
    pred = pipe.predict(df["narrative"])
    return pred, accuracy_score(df["desk"], pred), f1_score(df["desk"], pred, average="macro", labels=DESKS, zero_division=0)


def main() -> None:
    df = pd.read_csv(SAMPLE_CSV)
    df["narrative"] = df["narrative"].fillna("")
    split_ids = pd.read_csv(RESULTS_DIR / "split_ids.csv")
    data = df.merge(split_ids[["complaint_id", "split"]], on="complaint_id", how="inner")
    train, test = data[data.split == "train"].copy(), data[data.split == "test"].copy()

    pipe = make_pipe()
    pipe.fit(train["narrative"], train["desk"])
    pred, acc, macro = score(pipe, test)
    test = test.assign(pred=pred)
    print(f"Baseline reproduced: acc={acc:.4f} macro-F1={macro:.4f}")

    miss = test[test["desk"] != test["pred"]].copy()
    miss["pair"] = miss.apply(lambda r: tuple(sorted([r["desk"], r["pred"]])), axis=1)
    pair_counts = miss["pair"].value_counts()
    print("\nTop confused pairs (unordered, both directions combined):")
    print(pair_counts.head(8).to_string())

    examples = []
    for pair, _ in pair_counts.head(3).items():
        sub = miss[miss["pair"] == pair].head(5)
        for _, r in sub.iterrows():
            examples.append({
                "pair": f"{pair[0]} <-> {pair[1]}",
                "complaint_id": int(r["complaint_id"]),
                "true_desk": r["desk"], "predicted_desk": r["pred"],
                "narrative_excerpt": str(r["narrative"])[:600],
            })
    pd.DataFrame(examples).to_csv(RESULTS_DIR / "b2_misroute_examples.csv", index=False)

    # --- leakage in the C1 stratified split --------------------------------
    df["first60"] = df["narrative"].str.slice(0, 60)
    merged = df.merge(split_ids[["complaint_id", "split"]], on="complaint_id")
    grp = merged.groupby("first60")["split"].nunique()
    crossing_groups = grp[grp > 1]
    n_narratives_in_crossing = int(merged["first60"].isin(crossing_groups.index).sum())

    # --- grouped re-split (same config, groups = first 60 chars) ----------
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df, df["desk"], groups=df["first60"]))
    gtrain, gtest = df.iloc[tr_idx], df.iloc[te_idx]
    gpipe = make_pipe().fit(gtrain["narrative"], gtrain["desk"])
    _, gacc, gmacro = score(gpipe, gtest)
    print(f"\nGrouped split: acc={gacc:.4f} macro-F1={gmacro:.4f} (n_test={len(gtest)})")
    print(f"Stratified split: {len(crossing_groups)} first-60 groups straddle train/test, "
          f"covering {n_narratives_in_crossing} narratives")

    # Desk-stratified grouped split (fairer: preserves desk mix AND keeps
    # groups intact) -- first fold of StratifiedGroupKFold as the test set.
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    s_tr, s_te = next(sgkf.split(df, df["desk"], groups=df["first60"]))
    spipe = make_pipe().fit(df.iloc[s_tr]["narrative"], df.iloc[s_tr]["desk"])
    _, sacc, smacro = score(spipe, df.iloc[s_te])
    print(f"Stratified-grouped split: acc={sacc:.4f} macro-F1={smacro:.4f} (n_test={len(s_te)})")
    print("Grouped-shuffle test desk mix (for the accuracy caveat):")
    print((gtest["desk"].value_counts(normalize=True).round(3)).to_string())

    out = {
        "baseline_stratified": {"accuracy": round(float(acc), 4), "macro_f1": round(float(macro), 4)},
        "top_confused_pairs_unordered": {f"{a} <-> {b}": int(c) for (a, b), c in pair_counts.head(8).items()},
        "stratified_split_leakage": {
            "groups_straddling_train_test": int(len(crossing_groups)),
            "narratives_in_straddling_groups": n_narratives_in_crossing,
        },
        "grouped_resplit_same_baseline_config": {
            "accuracy": round(float(gacc), 4), "macro_f1": round(float(gmacro), 4),
            "n_train": int(len(gtrain)), "n_test": int(len(gtest)),
            "note": "GroupShuffleSplit test mix is not desk-stratified, so its accuracy is not directly comparable (see printed mix).",
        },
        "stratified_grouped_resplit_same_baseline_config": {
            "accuracy": round(float(sacc), 4), "macro_f1": round(float(smacro), 4),
            "n_test": int(len(s_te)),
            "note": "Desk mix preserved and first-60 groups intact -- the like-for-like comparison vs the stratified split.",
        },
    }
    (RESULTS_DIR / "b2_grouped_metrics.json").write_text(json.dumps(out, indent=2))
    print("\nWrote results/b2_misroute_examples.csv, results/b2_grouped_metrics.json")


if __name__ == "__main__":
    main()
