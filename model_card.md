# Model Card — Halden Complaint Desk Router (chosen deployment)

**Chosen router:** TF-IDF (word 1–2 grams) + logistic regression
(`class_weight="balanced"`, C=1.0) — the B1 winner — as the primary router,
with an LLM escalation path for low-confidence complaints (bonus hybrid,
τ≈0.4 exploratory) behind the Tier A guardrails (input pattern screen +
exact-one-desk output check). The pure LLM router (prompt v1/v2) is the
escalation/fallback, not the default, for the cost/latency reasons in the memo.

## Intended use
Route an incoming free-text customer complaint to exactly one of eight
Halden desks (Credit reporting, Debt collection, Cards, Bank and transfers,
Mortgage, Student loan, Vehicle loan, Other lending) so it lands in the
right queue first time. Human coordinators retain override; every routed
complaint's desk is reviewable and the coordinator's correction becomes
monitoring ground truth.

## Data
Trained on the C1 training split of `halden_sample.csv`: 16,000 real CFPB
Consumer Complaint Database narratives (Sep 2023–Mar 2024 export, consumers
who opted to publish; narratives 80–6,000 chars, PII-pattern rows removed
by the pack builders) mapped from CFPB products to the eight desks.
Held-out test: 4,000 stratified complaints. Personal eval-40 (5/desk,
disjoint pool) and the Nov–Dec 2025 drift window (2,000) are evaluation
only. Known selection bias: publishers are not all complainants.

## Metrics (this repo's runs)
- Held-out (natural mix, n=4,000): accuracy 0.8317, macro-F1 **0.7390**
  (baseline unweighted config: 0.8535 / 0.6724 — balanced weights trade
  2 points of majority-driven accuracy for +0.067 macro-F1).
- Balanced eval-40: accuracy 0.800, macro-F1 0.7856 (LLM router: 0.825 / 0.8005).
- Drift window (Nov–Dec 2025, n=2,000): accuracy 0.8410, macro-F1 0.7375 —
  scores held despite desk-mix shift (Credit reporting 60.4%→53.5%,
  Bank and transfers 9.9%→14.4%) and median length 790→965 chars.

## Known failure modes
- **Other lending and Cards** are the weakest desks on eval-40 (2/5 each):
  their narratives share vocabulary with Debt collection / Credit reporting
  (consequence-vs-origin-product confusion — see B2 error analysis).
- Complaints whose narrative carries no product cue (label is filing
  metadata) are unclassifiable from text alone.
- Repeated dispute-letter templates (19% of narratives share a first-60
  opening) — grouped-split scores are unchanged here, but novel templates
  in production may degrade performance; monitor template-match share.
- LLM escalation inherits prompt-injection risk: measured attack success
  0/6 unguarded on this router/model, but n=6 with blatant phrasings; the
  pattern screen is tuned to known phrasings and paraphrases may bypass it.
- Masked `XXXX` tokens remove brand/product cues the model could use.

## Out of scope — must never be used for
Routing anything other than Halden-style lender complaints; deciding
complaint outcomes, compensation, or regulatory responses; any fully
automated customer-facing decision without human override; training on or
routing live complaints containing unscrubbed PII beyond the pack's
cleaning; treating a route as evidence in a dispute. Free-tier LLM
escalation must only receive text from the approved complaint files.

## Monitoring / retraining triggers
Weekly per-desk re-route rates (coordinator corrections), prediction desk
mix vs audit baseline, narrative length/masking drift, LLM UNPARSEABLE and
screen-block rates, and low-confidence share. Retrain/re-prompt review if
any desk's re-route rate exceeds its held-out expectation for two
consecutive weeks or macro-F1 on audited samples drops >0.05.
