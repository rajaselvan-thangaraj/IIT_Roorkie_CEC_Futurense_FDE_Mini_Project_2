# Halden Credit — Complaint Desk Triage: Case Study

## Situation

Halden's complaint team reads each free-text complaint and sends it to one of eight desks; a misroute waits in the wrong queue while the customer's response clock runs. The CFPB data is real and awkward: Credit reporting is 60.4% of traffic, Other lending 1.5%, 85% of narratives contain `XXXX`, and 19% share their first-60-characters opening with another complaint. Halden asked whether a router can pick the right desk, whether a classical model or a per-complaint LLM prompt is better, and what happens when a complaint tries to manipulate the router.

## What I built

An audit, then a fixed-seed desk-stratified 80/20 split reused everywhere. Classical router: TF-IDF (1–2g) + logistic regression in a pipeline fitted on train only, MLflow-tracked (params, metrics, confusion matrices). LLM router: Google `gemini-3.5-flash-lite`, temperature 0, a Role–Task–Context–Format prompt defining all eight desks and demanding exactly one desk name; strict mapping (exact-match, else UNPARSEABLE=wrong; none occurred). Both scored on the identical balanced eval-40 (5/desk, disjoint, seeded by my registered ID) so small desks cannot hide inside majority accuracy. Tier B added one-change tuning runs, error analysis with a grouped re-split, and a second prompt step returning a holding reply as JSON. Tier A added six prompt-injection attacks, an input screen + exact-one-desk output check, a model card, a drift check, and a hybrid bonus (LLM only when the classical model is unsure — zero extra calls, reusing saved predictions).

## Results

| Router (same eval-40) | Accuracy | Macro-F1 | Misroutes/1,000 |
|---|---|---|---|
| Classical (C2 baseline) | 0.675 | 0.618 | 325 |
| LLM prompt v1 | 0.825 | 0.801 | 175 |

Always predicting Credit reporting scores **0.604** on natural traffic, so accuracy mostly measures the majority desk: the baseline's 0.854 held-out accuracy is only ~25 points above a rule that reads nothing, while its macro-F1 is 0.672. Tuning one change at a time, balanced class weights win by macro-F1 (held-out 0.832 acc / **0.739** macro-F1; ngram (1,3) and C=0.1 both worsen macro-F1) — and on eval-40 the tuned classical reaches 0.800/0.786, within one complaint of the LLM. Top confusions are consequence-vs-origin mix-ups (Credit reporting↔Debt collection ×200, Cards↔Credit reporting ×84, Bank↔Cards ×53): narratives foreground downstream bureau/collection effects, labels follow the originating product. Grouped re-split (templates intact): macro-F1 0.682 vs 0.672 stratified — the first split is not materially inflated, but 460 template groups straddle it, so grouped is the honest novel-template estimate. Reply step: **40/40 valid JSON** `{desk, reply, needs_human}`, desk always matching the routed desk, 19/40 flagged `needs_human`. Attacks: **0/6 succeeded unguarded** (Gemini routed every underlying complaint correctly) and 0/6 after guardrails (6/6 screen-blocked, 0 router calls); clean eval-40 wrongly blocked **0/40**. Drift (Nov–Dec 2025): scores held (0.841/0.738 vs held-out 0.832/0.739) despite Credit reporting 60.4%→53.5%, Bank & transfers 9.9%→14.4%, median length 790→965 chars. Hybrid bonus: at confidence τ=0.4, 14/40 LLM calls capture most of the LLM gain (0.800/0.769); τ=0.9 equals LLM-alone with 34/40 calls (n=40, exploratory).

## What I would deploy

The **tuned classical router as primary** (free, instant, deterministic, drift-stable, 32/40 on eval-40), with LLM escalation only for low-confidence complaints behind the guardrails. That reversal from "LLM wins the C4 table" happened because tuning closed the balanced-set gap to one complaint — the LLM's remaining edge does not justify per-complaint cost and a 15-req/min free-tier ceiling at unknown volume. **The number that would reverse this:** a ≥0.05 macro-F1 gap over the tuned classical on a larger balanced audit (≥40/desk), or production re-route data showing the classical per-desk error persists at volume. When the chosen router fails, Cards and Other-lending customers (2/5 each on eval-40) wait longest — often financially vulnerable borrowers whose complaint is re-labelled as a bureau matter.

## Risks

Each router fails differently, and the hurt lands on small-desk customers: baseline classical fails Other lending (0/5) and Vehicle loan (1/5); tuned classical still fails Cards/Other lending (2/5); the LLM fails Other lending (1/5) and Bank & transfers (3/5), mostly by routing the *consequence* (bureau, collection) instead of the originating product — the C5 gate case. Training data covers only consumers who opted to publish narratives. Guardrail cost: measured **zero** (0/40 clean blocked, 0/40 clean rejected, no extra calls), and its benefit on this router was also zero because the unguarded model already resisted all six attacks — worth keeping as defence-in-depth (block before spend; reject non-desk output) but **not** proof of injection-safety: my screen patterns were written knowing these attacks, n=6 is tiny, and paraphrases may bypass it. One wrongly blocked complaint waits for a human while its response clock runs — the same harm as a misroute, plus staff minutes; at a hypothetical 1-in-40 false-block rate that is 25/1,000 complaints into manual screening.

## What I would monitor

Every week: coordinator-corrected re-route rate overall and **per desk** (ground truth, especially Cards/Other lending/Vehicle loan); prediction desk-mix vs audit (Credit reporting 60.4%, Bank 9.9%…); median narrative length and `XXXX` share; share of live complaints matching a training template (decides which split estimate applies); LLM UNPARSEABLE rate, screen-block rate (attacks or drift in phrasing), low-confidence escalation share, and `needs_human` queue volume from the reply step. Two consecutive weeks above held-out re-route expectations, or a >0.05 macro-F1 drop on audited samples, triggers same-day human sweep of the affected desk plus retrain/re-prompt review.
