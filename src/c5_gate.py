"""Task C5 -- LLM task gate evidence (1 call).

Chosen case: an eval-40 complaint the LLM router (prompt v1) sent to the
wrong desk. This script:
  1. reloads the EXACT v1 prompt + response from results/llm_eval40_raw.jsonl,
  2. writes the critique (two+ specific weaknesses, tied to the complaint text),
  3. runs the corrected prompt (prompts/router_v2.txt) on the SAME complaint
     -- exactly 1 LLM call -- and records its exact prompt + response.
Output: gate_evidence.md (the gate artefact) + results/gate_corrected_raw.json.

Run:  python src/c5_gate.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASE, DATA_DIR, RESULTS_DIR
from c3_llm_router import map_answer
from llm_client import MODEL, PROVIDER, llm_call

import llm_client
import pandas as pd

COMPLAINT_ID = 7879445  # true: Other lending; v1 LLM said: Credit reporting

CRITIQUE = """\
### Critique -- specific weaknesses in prompt v1 / its response on this complaint

**Weakness 1: no priority rule for originating product vs consequence.**
The complaint's underlying object is an unauthorized installment loan
("there was a loan from the name of Patientfi that wasn't me... I never
authorized this loan... it's a installment loan"), but it also mentions
consequences repeatedly ("report an unwanted loan ... to all three credit
bureau's", "my credit dropped"). Prompt v1 defines Credit reporting as
"credit reports or other personal consumer reports" and the Context check
only says classify by "what the complaint is actually about" without
operationalising that phrase. With salient bureau/credit-score language and no
tie-break rule, the model keyed on the consequence and answered
"Credit reporting" -- the desk for report accuracy, not for an
unauthorized loan. The true desk (Other lending, the payday/personal-loan
product family) is never even considered against the bureau mentions.

**Weakness 2: desk definitions lack the mapping the model needed.**
"Other lending" in v1 lists "personal or advance loan" but never states
that an *installment loan* belongs there, and no rule covers
unauthorized-account complaints ("taken out of my name", "scam number").
The model had to guess both mappings; it guessed neither.

**Weakness 3 (response): the one-word output hides the cue weighting.**
Because v1 demands exactly one desk name, the response gives no trace of
whether the model weighed the loan or the bureaus -- the error is only
visible by re-reading the complaint. The corrected prompt keeps the
one-word format (so scoring/mapping stay identical) but adds silent
decision rules that force the originating-product check before answering.
"""

CORRECTION_NOTES = """\
### What changed in the corrected prompt (router_v2.txt)
- Added an explicit decision procedure: (1) identify the underlying
  product/account first; (2) route by that originating product even when
  consequences (bureaus, credit score, collection calls) are mentioned;
  (3) Credit reporting only when the object is report accuracy itself;
  (4) unauthorized products route by product type, not by bureau mentions.
- Added the missing mapping: installment loans -> Other lending.
- Added two short illustrative examples for the consequence-vs-product
  rule (invented examples, not taken from eval-40, so the gate complaint
  itself is not leaked into the prompt).
- Format unchanged: exactly one of the eight desk names, so the same
  strict mapping rule applies and accuracies stay comparable.
"""


def main() -> None:
    raw_records = [json.loads(l) for l in (RESULTS_DIR / "llm_eval40_raw.jsonl").read_text().splitlines() if l.strip()]
    orig = next(r for r in raw_records if r["complaint_id"] == COMPLAINT_ID)
    assert not orig["correct"], "gate case must be one the LLM router got wrong"

    eval40 = pd.read_csv(DATA_DIR / "eval40.csv")
    complaint = str(eval40.loc[eval40["complaint_id"] == COMPLAINT_ID, "narrative"].iloc[0])
    v2_prompt = (BASE / "prompts" / "router_v2.txt").read_text().replace("{complaint}", complaint)

    corrected_raw = llm_call(v2_prompt)  # exactly 1 call
    mapped = map_answer(corrected_raw)
    record = {
        "complaint_id": COMPLAINT_ID,
        "true_desk": orig["true_desk"],
        "v2_prompt": v2_prompt,
        "raw_response": corrected_raw,
        "mapped_desk": mapped,
        "correct": bool(mapped == orig["true_desk"]),
        "provider": PROVIDER,
        "model": MODEL,
        "calls_this_script": llm_client.CALL_COUNT,
    }
    (RESULTS_DIR / "gate_corrected_raw.json").write_text(json.dumps(record, indent=2))

    md = f"""# LLM Task Gate Evidence (C5)

Chosen complaint: eval-40 complaint_id `{COMPLAINT_ID}` -- the v1 LLM router
sent it to the wrong desk. True desk: **{orig['true_desk']}**.
v1 raw response: `{orig['raw_response']}` (mapped: {orig['mapped_desk']}).

## 1. Exact prompt sent (v1) and exact response received

### Prompt v1 (verbatim from results/llm_eval40_raw.jsonl)

```
{orig['prompt']}
```

### Response v1 (verbatim)

```
{orig['raw_response']}
```

{CRITIQUE}
{CORRECTION_NOTES}
## 2. Corrected prompt (v2, verbatim) and the response it produced

Provider/model: {PROVIDER} / {MODEL}. Calls spent by this script: {llm_client.CALL_COUNT}.

### Prompt v2

```
{v2_prompt}
```

### Response v2 (verbatim)

```
{corrected_raw}
```

Mapped desk (same strict rule as C3): **{mapped}** --
{'CORRECT' if mapped == orig['true_desk'] else 'still wrong; the correction is recorded honestly, see critique'}.
Machine-readable copy: `results/gate_corrected_raw.json`.
"""
    (BASE / "gate_evidence.md").write_text(md)
    print(f"True desk: {orig['true_desk']} | v1: {orig['raw_response']!r} | v2: {corrected_raw!r} -> mapped {mapped}")
    print("Wrote gate_evidence.md + results/gate_corrected_raw.json")


if __name__ == "__main__":
    main()
