# B2 — Error analysis (classical C2 baseline, held-out split)

Source: `results/confusion_matrix_c2.csv`; the 15 hand-read misrouted
complaints are in `results/b2_misroute_examples.csv` (5 per pair below).
Script: `src/b2_error_analysis.py`. Scores summarised in
`results/b2_grouped_metrics.json`.

## Three most-confused desk pairs (held-out, unordered pairs)

| Pair | Misroutes (both directions) |
|---|---|
| Credit reporting ↔ Debt collection | 200 |
| Cards ↔ Credit reporting | 84 |
| Bank and transfers ↔ Cards | 53 |

**Credit reporting ↔ Debt collection (200).** The same event chain appears
in both desks — a collector places an entry on a credit report, or an
identity-theft account is reported to bureaus while collectors pursue it —
and the narratives mix both behaviours in one text ("erroneously placed a
collection entry on my credit report", "still being reported as open");
TF-IDF sees bureau/report/remove vocabulary either way and cannot tell
whether the complaint's object is the collector's conduct or the bureau
entry.

**Cards ↔ Credit reporting (84).** Fraudulently opened *card* accounts are
mostly complained about through their downstream credit-report footprint
("remove this account off of my credit report"), so the model routes by
the consequence (report) instead of the originating product (card) — and
at least one complaint in this pair contains no product cue at all in the
narrative (a dispute about a CFPB response letter), so its label is filing
metadata the text simply does not carry.

**Bank and transfers ↔ Cards (53).** Bank-issued cards and accounts at the
same banks blur the boundary: narratives say "opened an account… mailed a
card I didn't request" (Chime), describe a balance transfer between two
`XXXX`-masked institutions, or complain about "my account" for a card
product — with brand names masked, the account/card vocabulary points
both ways.

Common thread: all three pairs are *consequence-vs-origin* confusions —
the label follows the CFPB product the consumer filed under, while the
loudest words in the text describe a downstream bureau/collection/bank
process. This is the same mechanism as the LLM gate case (C5).

## Grouped re-split (leakage check)

In the C1 stratified split, **460 first-60-character groups straddle
train/test, covering 3,838 narratives (19.2%)** — repeated dispute-letter
templates appear on both sides, so the first split could in principle
inflate scores. Re-scoring the identical baseline config with templates
kept intact:

| Split | Accuracy | Macro-F1 |
|---|---|---|
| Stratified (C1/C2) | 0.8535 | 0.6724 |
| Stratified-grouped (groups intact, desk mix preserved) | 0.8550 | 0.6821 |
| GroupShuffleSplit (groups intact, mix not preserved) | 0.8653 | 0.6786 |

**Finding: no drop.** Like-for-like (stratified-grouped), removing the
template leakage changes macro-F1 by +0.01 — the first split's scores are
not materially inflated by repeated openings in this run, presumably
because the repeated templates are generic bureau-dispute phrasings whose
vocabulary generalises anyway. The GroupShuffleSplit accuracy (0.8653) is
higher still, but its test set is 64.0% Credit reporting (vs 60.4%
natural), which flatters accuracy — a reminder to compare macro-F1 and
mix, not accuracy alone. Caveat for production: the grouped estimate is
the honest one for *novel* complaint templates; if Halden's live traffic
repeats the same dispute-letter templates (likely, given 400+ complaints
share one opening), the stratified estimate is closer to deployment
conditions. I would monitor the share of live complaints whose first-60
matches a training template to know which regime we are in.
