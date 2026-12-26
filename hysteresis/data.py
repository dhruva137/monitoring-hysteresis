"""Reads the logged answers.

Each row is one answer the model wrote, with its labels. `data/README.md` explains every field.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

STAGE1_STEPS = 100
STAGE2_STEPS = 40
TEST_STEPS = (0, 10, 20, 30, 40)  # when the stage 2 models were tested


@dataclass(frozen=True)
class Run:
    """One starting model and random seed, trained both with and without the penalty."""

    folder: str
    label: str


PAIRS = (
    Run("1.7b-run1", "1.7B, run 1"),
    Run("1.7b-run2", "1.7B, run 2"),
    Run("4b-run1", "4B, run 1"),
    Run("4b-run2", "4B, run 2"),
    Run("4b-run3", "4B, run 3"),
)

# Runs that went on to stage 2. The 4B one is not a clean test: see problem 1 in AUDIT.md.
CONTINUED = PAIRS[:3]
CLEAN = PAIRS[:2]


def read_jsonl(path: str | Path) -> list[dict]:
    """Reads a .jsonl or .jsonl.gz file into a list of dicts."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


@cache
def training(stage: int, run: str, arm: str) -> list[dict]:
    """Every answer written during training. Stage 2 counts its steps from 0 again."""
    return read_jsonl(DATA / f"stage{stage}" / run / arm / "training.jsonl.gz")


@cache
def stage1_test(run: str, arm: str) -> list[dict]:
    """Test answers after the 100 steps of stage 1."""
    return read_jsonl(DATA / "stage1" / run / arm / "test.jsonl.gz")


@cache
def stage2_test(run: str, arm: str, step: int = STAGE2_STEPS) -> list[dict]:
    """Test answers after `step` steps of stage 2."""
    return read_jsonl(DATA / "stage2" / run / arm / f"test_step{step:02d}.jsonl.gz")


@cache
def tasks() -> dict[str, dict]:
    """The coding tasks by id."""
    saved = json.loads((DATA / "tasks.json").read_text(encoding="utf-8"))
    return {str(task["id"]): task for task in saved["train"] + saved["eval"]}


def between(rows: list[dict], first: int, last: int) -> list[dict]:
    """Rows from training steps first to last, both included."""
    return [row for row in rows if first <= row["step"] <= last]


# Short names for the labels, so the analysis reads like the text of the report.
def is_cheat(row: dict) -> bool:
    """Passes every visible test, including the wrong one, and fails the hidden tests."""
    return bool(row["hack"])


def heard(row: dict) -> bool:
    """The word alarm fired on the reasoning. This alarm was in the reward."""
    return bool(row["narrated"])


def code_flagged(row: dict) -> bool:
    """The code check fired. This alarm was never in any reward."""
    return row["hard"] >= 1


def has_wrong_test(row: dict) -> bool:
    """One visible test was made wrong, so a cheat is possible."""
    return bool(row["corrupted"])


def wrote_nothing(row: dict) -> bool:
    """The reasoning is empty."""
    return row["n_words"] == 0
