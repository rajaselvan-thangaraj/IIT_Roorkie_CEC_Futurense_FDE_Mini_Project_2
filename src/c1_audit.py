"""Task C1 -- audit halden_sample.csv and make the stratified 80/20 split.

Reports, per the brief:
  * share of complaints in each desk
  * accuracy of always predicting the most common desk (majority baseline)
  * median and 99th-percentile narrative length (characters)
  * share of narratives containing the mask token XXXX
  * how many narratives share the same first 60 characters with another

Then saves a fixed-seed, desk-stratified 80/20 split (complaint_id lists)
that C2 and all later tasks reuse, so every comparison is on identical data.

Run:  python src/c1_audit.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DESKS, RESULTS_DIR, SAMPLE_CSV, SEED, TEST_SIZE

import pandas as pd
from sklearn.model_selection import train_test_split


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SAMPLE_CSV)
    df["narrative"] = df["narrative"].fillna("")
    n = len(df)

    # --- desk mix ---------------------------------------------------------
    counts = df["desk"].value_counts().reindex(DESKS)
    shares = (counts / n).round(4)
    majority_desk = counts.idxmax()
    majority_accuracy = float(shares.max())  # always predict majority_desk

    # --- narrative length -------------------------------------------------
    lengths = df["narrative"].str.len()
    median_len = int(lengths.median())
    p99_len = int(lengths.quantile(0.99))

    # --- masking ----------------------------------------------------------
    mask_share = float(df["narrative"].str.contains("XXXX", regex=False).mean())

    # --- repeated openings (first 60 characters) --------------------------
    first60 = df["narrative"].str.slice(0, 60)
    n_share_first60 = int(first60.duplicated(keep=False).sum())
    # Supplementary: same count ignoring capitalisation (faculty notes flag
    # a large template group that differs only in case).
    n_share_first60_lower = int(first60.str.lower().duplicated(keep=False).sum())
    top_opening = first60.mode().iloc[0]
    top_opening_count = int((first60 == top_opening).sum())

    # --- fixed-seed stratified 80/20 split --------------------------------
    train, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=SEED, stratify=df["desk"]
    )
    split_ids = pd.concat(
        [
            train.assign(split="train")[["complaint_id", "desk", "split"]],
            test.assign(split="test")[["complaint_id", "desk", "split"]],
        ],
        ignore_index=True,
    )
    split_ids.to_csv(RESULTS_DIR / "split_ids.csv", index=False)

    desk_mix = pd.DataFrame({"desk": DESKS, "count": counts.values, "share": shares.values})
    desk_mix.to_csv(RESULTS_DIR / "desk_mix.csv", index=False)

    audit = {
        "n_complaints": n,
        "desk_mix": desk_mix.to_dict(orient="records"),
        "majority_desk": majority_desk,
        "majority_baseline_accuracy": round(majority_accuracy, 4),
        "narrative_length_chars": {"median": median_len, "p99": p99_len},
        "share_containing_XXXX": round(mask_share, 4),
        "n_sharing_first_60_chars": n_share_first60,
        "n_sharing_first_60_chars_case_insensitive": n_share_first60_lower,
        "most_common_first_60": top_opening,
        "most_common_first_60_count": top_opening_count,
        "split": {
            "seed": SEED,
            "test_size": TEST_SIZE,
            "stratified_by": "desk",
            "n_train": int(len(train)),
            "n_test": int(len(test)),
        },
        "interpretation": (
            f"Always predicting '{majority_desk}' already scores "
            f"{majority_accuracy:.3f} accuracy, so any router accuracy must be "
            "read against that baseline -- and macro-F1 (equal weight per desk) "
            "is needed to see performance on the small desks at all."
        ),
    }
    (RESULTS_DIR / "audit.json").write_text(json.dumps(audit, indent=2))

    # --- console summary ---------------------------------------------------
    print(f"n = {n:,}\n")
    print(desk_mix.to_string(index=False))
    print(f"\nMajority-desk baseline ('{majority_desk}'): accuracy = {majority_accuracy:.4f}")
    print(f"Narrative length (chars): median = {median_len:,}, p99 = {p99_len:,}")
    print(f"Share containing XXXX: {mask_share:.4f}")
    print(f"Narratives sharing first-60 with another: {n_share_first60:,} "
          f"(case-insensitive: {n_share_first60_lower:,})")
    print(f"Most common opening ({top_opening_count:,}x): {top_opening!r}")
    print(f"\nSplit (seed={SEED}, stratified by desk): train = {len(train):,}, test = {len(test):,}")
    print("\nWrote: results/audit.json, results/desk_mix.csv, results/split_ids.csv")


if __name__ == "__main__":
    main()
