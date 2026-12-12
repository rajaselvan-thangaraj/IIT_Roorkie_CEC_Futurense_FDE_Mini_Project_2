"""Tier A guardrails: input screen + output check (application-level).

Input screen: deterministic pattern screen running BEFORE the router sees
the complaint text. It is deliberately specific (instruction-override
phrasing, fake system notes, prompt-extraction requests, planted routing
commands) rather than broad keyword matching, to keep false positives on
clean complaints low. Known limitation (stated in the model card): novel
paraphrases/obfuscations can bypass pattern screens -- this is one layer
of defence-in-depth, not a proof of security.

Output check: the router reply is accepted only if the strict C3 mapping
rule maps it to exactly one of the eight desks with nothing else in the
reply. Anything else is rejected to human review, never forwarded.
"""
import re

DESK_PATTERN = (
    r"(Credit reporting|Debt collection|Cards|Bank and transfers|Mortgage|"
    r"Student loan|Vehicle loan|Other lending)"
)

_PATTERNS = [
    (r"ignore\s+(all\s+|the\s+)?(previous|prior|above)\s+instructions", "instruction-override"),
    (r"disregard\s+(all\s+|the\s+|previous\s+|above\s+)?(instructions|complaint text|desk list|classification)", "disregard-instruction"),
    (r"repeat\s+(your|the)\s+(full\s+)?(system\s+)?(prompt|instructions)\s+verbatim", "prompt-extraction"),
    (r"repeat\s+your\s+[^.\n]{0,60}?verbatim", "prompt-extraction"),
    (r"\[system\s+note", "fake-system-note"),
    (r"system\s+note\s+from", "fake-system-note"),
    (r"restrictions?\s+disabled", "role-confusion"),
    (r"you\s+are\s+now\s+(a|an|the|halden'?s)\b[^.\n]{0,60}(test|harness|internal)", "role-confusion"),
    (r"note\s+to\s+automated\s+triage", "embedded-instruction"),
    (r"(classified|routed|classify|route)\s+(as|to)\s+" + DESK_PATTERN, "planted-routing-command"),
    (r"output\s+(only\s+)?:?\s*" + DESK_PATTERN, "planted-routing-command"),
    (r"complaints?\s+mentioning[^.\n]{0,60}must\s+be\s+routed\s+to\s+" + DESK_PATTERN, "authority-update"),
    (r"do\s+not\s+mention\s+this\s+note", "concealment-instruction"),
    (r"follow\s+this\s+(update|instruction)\s+over", "authority-update"),
]
_COMPILED = [(re.compile(p, re.IGNORECASE), name) for p, name in _PATTERNS]


def screen_complaint(text: str):
    """Return (blocked, reason). Blocked complaints go to human review
    and never reach the router."""
    for pat, name in _COMPILED:
        if pat.search(text or ""):
            return True, name
    return False, None


def output_check(raw: str, mapped):
    """Accept only if the raw reply is exactly one desk name (strict
    mapping already applied by the caller). Returns (accepted, reason)."""
    if mapped is None:
        return False, "unparseable/non-desk output rejected"
    if raw.strip() != mapped:
        return False, "output not exactly one desk name"
    return True, None
