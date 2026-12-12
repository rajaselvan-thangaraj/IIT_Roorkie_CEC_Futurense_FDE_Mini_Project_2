"""Task C4 -- head-to-head comparison on the same eval-40 + business observation.

Both routers are scored on YOUR eval-40 (identical 40 complaints):
accuracy, macro-F1 (standard 8-desk definition for both) and misroutes
per 1,000 complaints. Also computes a natural-mix-weighted misroute
estimate (per-desk eval-40 error rates weighted by the halden_sample
desk mix) with an explicit small-n warning, because eval-40 is balanced
(12.5% per desk) while real traffic is not (Credit reporting 60.4%).

Run:  python src/c4_compare.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DESKS, RESULTS_DIR

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def score(df: pd.DataFrame, pred_col: str) -> dict:
    acc = accuracy_score(df["true_desk"], df[pred_col])
    macro = f1_score(df["true_desk"], df[pred_col], average="macro", labels=DESKS, zero_division=0)
    return {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro), 4),
        "misroutes_per_1000": round(float((1 - acc) * 1000), 1),
        "n_correct": int((df["true_desk"] == df[pred_col]).sum()),
        "n": int(len(df)),
    }


def per_desk(df: pd.DataFrame, pred_col: str) -> dict:
    return {
        desk: int((df[df["true_desk"] == desk][pred_col] == desk).sum())
        for desk in DESKS
    }  # out of 5 each in eval-40


def main() -> None:
    classical = pd.read_csv(RESULTS_DIR / "classical_eval40.csv")
    llm = pd.read_csv(RESULTS_DIR / "llm_eval40_results.csv")
    assert set(classical["complaint_id"]) == set(llm["complaint_id"]), "eval-40 sets differ!"

    cm = score(classical, "classical_pred")
    lm = score(llm, "mapped_desk")
    c2_heldout = json.loads((RESULTS_DIR / "c2_metrics.json").read_text())
    desk_mix = pd.read_csv(RESULTS_DIR / "desk_mix.csv").set_index("desk")["share"].to_dict()

    def weighted_misroutes(per_desk_correct: dict) -> float:
        err = sum(desk_mix[d] * (1 - per_desk_correct[d] / 5) for d in DESKS)
        return round(err * 1000, 1)

    c_per = per_desk(classical, "classical_pred")
    l_per = per_desk(llm, "mapped_desk")

    table = pd.DataFrame([
        {"router": "Classical TF-IDF+logreg", **cm},
        {"router": "LLM prompt v1 (Gemini)", **lm},
    ])
    table.to_csv(RESULTS_DIR / "comparison_table.csv", index=False)
    md = "| router | accuracy | macro_f1 | misroutes_per_1000 | n_correct | n |\n"
    md += "|---|---|---|---|---|---|\n"
    for _, r in table.iterrows():
        md += (f"| {r['router']} | {r['accuracy']} | {r['macro_f1']} | "
               f"{r['misroutes_per_1000']} | {r['n_correct']} | {r['n']} |\n")
    md = md.rstrip("\n")
    (RESULTS_DIR / "comparison_table.md").write_text(md + "\n")

    result = {
        "eval40_same_40_complaints": {"classical": cm, "llm": lm},
        "classical_heldout_natural_mix_4000": c2_heldout,
        "per_desk_correct_out_of_5_classical": c_per,
        "per_desk_correct_out_of_5_llm": l_per,
        "natural_mix_weighted_misroutes_per_1000_from_eval40": {
            "classical": weighted_misroutes(c_per),
            "llm": weighted_misroutes(l_per),
            "warning": "per-desk rates from n=5 each -- very noisy; illustrative only. "
                       "Classical held-out estimate on 4,000 natural-mix complaints "
                       "(146.5/1000) is far more reliable for the classical router.",
        },
        "business_observation": (
            f"On the balanced eval-40 the LLM roughly halves misroutes vs the classical "
            f"router ({lm['misroutes_per_1000']:.0f} vs {cm['misroutes_per_1000']:.0f} per 1,000), "
            f"so fewer complaints would bounce through Halden's re-route queue -- but "
            f"eval-40 over-weights small desks vs real traffic (Other lending is 12.5% of "
            f"eval-40, 1.5% of real complaints), so the production queue saving will be "
            f"smaller than the balanced gap suggests: weighting eval-40 per-desk errors by "
            f"the real desk mix gives ~{weighted_misroutes(l_per):.0f} vs "
            f"~{weighted_misroutes(c_per):.0f} misroutes per 1,000 (n=5/desk, noisy), "
            f"while the classical router's reliable natural-mix held-out rate is "
            f"{c2_heldout['misroutes_per_1000']:.0f}/1,000. Either way, ~1 in 7 complaints "
            f"still needs re-routing, and Other lending is misrouted by both routers "
            f"(classical 0/5, LLM 1/5) -- those customers wait longest, so the re-route "
            f"queue needs a same-day sweep for predicted-Other-lending and low-confidence "
            f"cases rather than assuming the queue has shrunk away."
        ),
    }
    (RESULTS_DIR / "c4_metrics.json").write_text(json.dumps(result, indent=2))
    print(md)
    print(f"\nClassical held-out (natural mix, n=4,000): acc={c2_heldout['accuracy']}, "
          f"macro-F1={c2_heldout['macro_f1']}, misroutes/1000={c2_heldout['misroutes_per_1000']}")
    print(f"\nNatural-mix-weighted from eval-40 (noisy, n=5/desk): "
          f"classical ~{weighted_misroutes(c_per):.0f}/1000, LLM ~{weighted_misroutes(l_per):.0f}/1000")
    print(f"\nBusiness observation:\n{result['business_observation']}")


if __name__ == "__main__":
    main()
