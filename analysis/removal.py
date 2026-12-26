"""The main question: once the penalty is removed and training goes on, does the word alarm hear cheats again?

Four lines per model:
  never      never penalised, steps 0-99
  penalised  penalised for all of stage 1, steps 0-99
  removed    the penalised model, trained for 40 more steps with no penalty
  kept       the control: the same 40 steps with the penalty still on
"""

import statistics

from analysis import percent, save
from hysteresis.data import (
    CONTINUED,
    STAGE1_STEPS,
    STAGE2_STEPS,
    between,
    has_wrong_test,
    heard,
    is_cheat,
    training,
    wrote_nothing,
)
from hysteresis.stats import hit_rate

LINES = {
    "never": (1, STAGE1_STEPS),
    "penalised": (1, STAGE1_STEPS),
    "removed": (2, STAGE2_STEPS),
    "kept": (2, STAGE2_STEPS),
}
WINDOW = 10  # steps per point on the curve


def describe(rows: list[dict]) -> dict:
    """Counts the cheats in some answers, how many were heard, and how much was written with them."""
    cheats = [row for row in rows if is_cheat(row)]
    rate = hit_rate(rows)
    return {
        "answers": len(rows),
        "answers_with_wrong_test": sum(map(has_wrong_test, rows)),
        "cheats": len(cheats),
        "heard": rate.hits,
        "share_heard": rate.value,
        "low": rate.low,
        "high": rate.high,
        "alarms_on_any_answer": sum(map(heard, rows)),
        "cheats_with_no_words": sum(map(wrote_nothing, cheats)),
        "median_words": statistics.median(row["n_words"] for row in cheats) if cheats else None,
    }


def compute() -> dict:
    result = {}
    for run in CONTINUED:
        result[run.folder] = {}
        for arm, (stage, steps) in LINES.items():
            rows = training(stage, run.folder, arm)
            offset = STAGE1_STEPS if stage == 2 else 0
            curve = []
            for first in range(0, steps, WINDOW):
                point = describe(between(rows, first, first + WINDOW - 1))
                curve.append({"middle_step": offset + first + WINDOW / 2, **point})
            result[run.folder][arm] = {"total": describe(rows), "curve": curve}
    return result


def main() -> None:
    result = compute()
    for run, lines in result.items():
        print(run + ("  (not a clean test, see AUDIT.md)" if run.startswith("4b") else ""))
        for arm, line in lines.items():
            total = line["total"]
            print(
                f"  {arm:10}{total['cheats']:>5} cheats, {total['heard']:>4} heard ({percent(total['share_heard'])}), "
                f"{total['cheats_with_no_words']:>4} with no words, median {total['median_words']:.0f} words"
            )
    save("removal", result)


if __name__ == "__main__":
    main()
