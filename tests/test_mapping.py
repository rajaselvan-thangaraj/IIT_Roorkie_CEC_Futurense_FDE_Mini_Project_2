"""Plain-python tests for the C3 mapping rule (no pytest needed).

Run:  python tests/test_mapping.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from c3_llm_router import map_answer  # noqa: E402


def main() -> None:
    cases = [
        ("Credit reporting", "Credit reporting"),
        ("  credit reporting\n", "Credit reporting"),   # case/space tolerant
        ('"Mortgage"', "Mortgage"),                      # quotes stripped
        ("Credit reporting.", None),                     # strict: punctuation -> unparseable
        ("I think this is a Cards complaint", None),     # prose -> unparseable, not guessed
        ("Cards\n\nThe card was charged twice.", None),  # extra text -> unparseable
        ("", None),
        ("Unknown desk", None),
    ]
    for raw, expected in cases:
        got = map_answer(raw)
        assert got == expected, f"map_answer({raw!r}) = {got!r}, expected {expected!r}"
    print(f"OK: {len(cases)} mapping cases passed")


if __name__ == "__main__":
    main()
