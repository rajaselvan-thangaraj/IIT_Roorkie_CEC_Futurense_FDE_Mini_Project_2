# Halden Credit: Complaint Desk Triage Case Study

## Situation

Halden's complaint team reads each free-text complaint and sends it to one of eight desks. A misrouted complaint waits in the wrong queue while the customer's response clock runs. The CFPB data is awkward in specific ways: Credit reporting is 60.4% of traffic, Other lending only 1.5%, 85% of narratives contain `XXXX`, and 19% share their first 60 characters with another complaint. Halden asked whether a router could pick the right desk, whether a classical model or a per-complaint LLM prompt was better, and what would happen when a complaint tried to manipulate the router.

## What I built

I audited the data, then made a fixed-seed, desk-stratified 80/20 split and reused it for every test. The classical router is TF-IDF (word 1 to 2 grams) plus logistic regression, fitted on the training data only and tracked in MLflow. The LLM router used Google `gemini-3.5-flash-lite` at temperature 0, with a Role, Task, Context and Format prompt defining all eight desks and asking for exactly one desk name. I counted an answer only on an exact desk-name match; anything else was UNPARSEABLE and wrong. No answer was unparseable.

I scored both routers on the same balanced eval-40 (5 per desk from a disjoint pool, seeded by my registered ID), because a natural-mix test set hides the small desks. Tier B added one-change tuning runs, error analysis with a grouped re-split, and a reply step returning JSON. Tier A added six attacks, an input screen, an output check, a model card and a drift check. The hybrid bonus reused logged predictions, so it cost no extra calls.

## Results

| Router (same eval-40) | Accuracy | Macro-F1 | Misroutes/1,000 |
|---|---|---|---|
| Classical (C2 baseline) | 0.675 | 0.618 | 325 |
| LLM prompt v1 | 0.825 | 0.801 | 175 |

Always predicting Credit reporting scores 0.604 on natural traffic, so the baseline's 0.854 held-out accuracy is only about 25 points above a rule that reads nothing. Its macro-F1 of 0.672 weights each desk equally and is the better guide.

Balanced class weights won on macro-F1 (held-out 0.832 accuracy, 0.739 macro-F1). The (1,3) n-grams and C=0.1 both made macro-F1 worse. On eval-40 the tuned classical router scored 0.800 and 0.786, one complaint behind the LLM.

The most confused pairs were Credit reporting with Debt collection (200 misroutes), Cards with Credit reporting (84), and Bank and transfers with Cards (53). In the examples I read, the text foregrounds a downstream effect such as a bureau entry, while the label follows the originating product.

Grouped re-split (template groups kept intact): macro-F1 0.682 against 0.672 stratified, so repeated templates did not materially inflate the first split, even though 460 groups straddle it. For new templates I would use the grouped estimate. The reply step gave valid JSON for all 40 complaints, its desk always matched the routed desk, and 19 were flagged `needs_human`.

No attack succeeded unguarded (0 of 6): Gemini routed each underlying complaint correctly. Guardrailed, it was still 0 of 6, with all six screen-blocked before the router and no calls spent. The screen blocked 0 of 40 clean complaints. On the November to December 2025 drift window the tuned router scored 0.841 and 0.738, close to held-out 0.832 and 0.739, even though Credit reporting fell from 60.4% to 53.5%, Bank and transfers rose from 9.9% to 14.4%, and median length rose from 790 to 965 characters.

The hybrid at threshold 0.4 used 14 of 40 LLM calls and reached 0.800 and 0.769. At 0.9 it matched the LLM alone with 34 calls. Same 40 complaints for grid and evaluation, so exploratory only.

## What I would deploy

I would deploy the tuned classical router as primary, with LLM escalation for low-confidence complaints behind the guardrails. It is free, fast and deterministic, its scores held on the drift window, and it scored 32 out of 40 on eval-40. Tuning closed the C4 gap to one complaint, and that small LLM edge does not justify paying per complaint under a 15 requests-per-minute ceiling at unknown volume.

A macro-F1 gap of at least 0.05 for the LLM on a larger balanced audit (at least 40 per desk) would change my choice, as would production data showing the classical per-desk errors persist at volume. When it fails, Cards and Other lending customers wait longest (2 out of 5 each). Other lending customers are often financially vulnerable, and their complaint is easily relabelled as a bureau matter.

## Risks

The two routers fail in different places. The baseline classical model got Other lending 0 out of 5 and Vehicle loan 1 out of 5. The tuned model still gets Cards and Other lending at 2 out of 5. The LLM got Other lending 1 out of 5 and Bank and transfers 3 out of 5, usually by following the consequence mentioned in the text instead of the originating product. The C5 gate case was one of those complaints. The training data also only covers consumers who chose to publish their narratives, so it may not describe all complainants.

The guardrails cost me nothing measurable: 0 of 40 clean complaints blocked, 0 of 40 clean replies rejected, and no extra calls. They showed no measurable benefit either, because the unguarded model had already resisted all six attacks. I would keep them anyway. Blocking a suspicious complaint before paying for a router call, and rejecting any reply that is not exactly one desk name, are cheap protections. They do not prove the router is safe from prompt injection. I wrote the screen patterns knowing how my attacks were phrased, six attacks is a small set, and a differently worded attack could bypass a pattern screen.

A wrongly blocked clean complaint waits for a human while its response clock runs. That is the same harm as a misroute, plus staff time. At a false-block rate of 1 in 40, 25 complaints per 1,000 would need manual screening.

## What I would monitor

Each week I would check the coordinator-corrected re-route rate, overall and per desk, watching Cards, Other lending and Vehicle loan closest. I would compare the predicted desk mix with the audit baseline (Credit reporting 60.4%, Bank and transfers 9.9%) and track median length, the `XXXX` share, and the share of live complaints matching a training template, which tells me whether the stratified or grouped estimate applies. I would also track the LLM unparseable rate, screen-block rate, low-confidence escalation share and `needs_human` volume. Two consecutive weeks above held-out expectations, or a macro-F1 drop over 0.05 on audited samples, would trigger a same-day human sweep of that desk and a retrain or prompt review.
