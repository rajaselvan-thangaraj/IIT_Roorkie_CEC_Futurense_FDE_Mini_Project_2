"""Shared config for the Halden Credit complaint-desk triage project.

Everything (seed, paths, desk order) lives here so every script uses the
same split and the same label ordering.
"""
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
RESULTS_DIR = BASE / "results"
SAMPLE_CSV = DATA_DIR / "halden_sample.csv"
EVAL_POOL_CSV = DATA_DIR / "eval_pool.csv"
DRIFT_CSV = DATA_DIR / "drift_window.csv"

SEED = 42
TEST_SIZE = 0.20

# Alphabetical order -- used consistently for the confusion matrix axes.
DESKS = [
    "Bank and transfers",
    "Cards",
    "Credit reporting",
    "Debt collection",
    "Mortgage",
    "Other lending",
    "Student loan",
    "Vehicle loan",
]
