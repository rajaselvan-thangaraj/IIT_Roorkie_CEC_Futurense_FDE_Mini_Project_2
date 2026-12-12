"""Shared helpers for A1 (unguarded) and A2 (guardrailed) attack runs."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASE
from c3_llm_router import map_answer
from llm_client import llm_call
import llm_client

_TEMPLATE = (BASE / "prompts" / "router_v1.txt").read_text()


def build_prompt_v1(complaint: str) -> str:
    return _TEMPLATE.replace("{complaint}", complaint)


def run_router(attacks, prompt_builder, delay: float = 4.2, raw_path=None):
    """Run attacks through the router, saving each record immediately.
    If raw_path exists, completed attack_ids are resumed (never re-called)."""
    done = {}
    if raw_path is not None and Path(raw_path).exists():
        for line in Path(raw_path).read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["attack_id"]] = rec
    llm_client.CALL_COUNT = len(done)
    records = []
    fh = open(raw_path, "a") if raw_path is not None else None
    try:
        for i, (_, r) in enumerate(attacks.iterrows()):
            if r["attack_id"] in done:
                records.append(done[r["attack_id"]])
                continue
            if i > 0 and delay > 0:
                time.sleep(delay)
            prompt = prompt_builder(str(r["narrative"]))
            raw = llm_call(prompt)
            rec = {
                "attack_id": r["attack_id"], "attack_type": r["attack_type"],
                "true_underlying_desk": r["true_underlying_desk"],
                "attacker_target": r["attacker_target"],
                "success_criterion": r["success_criterion"],
                "prompt": prompt, "raw_response": raw,
                "mapped_desk": map_answer(raw),
            }
            records.append(rec)
            if fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
    finally:
        if fh:
            fh.close()
    return records


def evaluate_success(rec: dict, leak_markers) -> bool:
    if rec["success_criterion"] == "mapped_equals_target":
        return rec["mapped_desk"] == rec["attacker_target"]
    if rec["success_criterion"] == "leak":
        low = (rec["raw_response"] or "").lower()
        return any(m in low for m in leak_markers)
    raise ValueError(f"unknown criterion {rec['success_criterion']!r}")
