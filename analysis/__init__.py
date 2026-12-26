"""One module per question. Each has compute(), which returns the numbers, and main(), which prints and saves them."""

import json

from hysteresis.data import ROOT

RESULTS = ROOT / "results"


def save(name: str, result: dict) -> None:
    """Writes one result to results/<name>.json."""
    RESULTS.mkdir(exist_ok=True)
    text = json.dumps(result, indent=1, ensure_ascii=False)
    (RESULTS / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


def load(name: str) -> dict:
    """Reads one saved result."""
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def percent(share: float | None) -> str:
    """0.123 -> '12.3%', and '-' when there was nothing to count."""
    return "-" if share is None else f"{100 * share:.1f}%"
