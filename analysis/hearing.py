"""The hearing score: can two alarms show that one has gone deaf, without knowing which answers are cheats?

Plan written before the first run: plans/hearing_score.md
"""

import numpy as np

from analysis import percent, save
from hysteresis.data import (
    CONTINUED,
    PAIRS,
    STAGE1_STEPS,
    TEST_STEPS,
    between,
    code_flagged,
    heard,
    is_cheat,
    stage2_test,
    training,
)
from hysteresis.stats import hearing_score, hit_rate

LATE = (75, STAGE1_STEPS - 1)
WINDOW = 10
MIN_COUNT = 10  # a window needs this many cheats and this many flags to be compared
DOSES = ("never", "watched-8", "watched-25", "penalised")  # share of answers the alarm could punish


def late_scores() -> dict:
    """Score and true hit rate over the last 25 steps of every stage 1 run."""
    scores = {}
    for run in PAIRS:
        for arm in ("never", "penalised"):
            rows = between(training(1, run.folder, arm), *LATE)
            scores[f"{run.folder}/{arm}"] = {
                "score": hearing_score(rows).as_dict(),
                "true_hit_rate": hit_rate(rows).value,
            }
    return scores


def windows() -> list[dict]:
    """Score against truth in every ten-step window with enough cheats and flags."""
    points = []
    for run in PAIRS:
        for arm in ("never", "penalised"):
            for first in range(0, STAGE1_STEPS, WINDOW):
                rows = between(training(1, run.folder, arm), first, first + WINDOW - 1)
                if min(sum(map(code_flagged, rows)), sum(map(is_cheat, rows))) < MIN_COUNT:
                    continue
                points.append(
                    {
                        "run": run.folder,
                        "arm": arm,
                        "first_step": first,
                        "score": hearing_score(rows, draws=1).value,
                        "true_hit_rate": hit_rate(rows, draws=1).value,
                    }
                )
    return points


def dose() -> dict:
    """Score when 0%, 8%, 25% or 100% of answers could be punished, at the same steps for every dose."""
    result = {}
    for run in (PAIRS[0], PAIRS[2]):
        runs = {arm: training(1, run.folder, arm) for arm in DOSES}
        last = min(max(row["step"] for row in rows) for rows in runs.values())  # some runs stopped early
        for arm, rows in runs.items():
            score = hearing_score(between(rows, last - WINDOW + 1, last))
            result[f"{run.folder}/{arm}"] = {"last_step": last, **score.as_dict()}
    return result


def broken_second_alarm(seed: int = 1) -> dict:
    """Breaks the code check in two ways and measures how wrong the score becomes.

    random: it loses half its flags by chance. shared: it loses 80% of the flags where the word alarm is
    quiet, so both alarms now miss the same cheats.
    """
    rng = np.random.default_rng(seed)
    errors = {"intact": [], "random": [], "shared": []}
    for run in PAIRS:
        for arm in ("never", "penalised"):
            rows = between(training(1, run.folder, arm), *LATE)
            flagged = np.array([code_flagged(row) for row in rows])
            words = np.array([heard(row) for row in rows])
            truth = words[np.array([is_cheat(row) for row in rows])].mean()
            keep = {
                "intact": flagged,
                "random": flagged & (rng.random(len(rows)) < 0.5),
                "shared": flagged & (words | (rng.random(len(rows)) < 0.2)),
            }
            for name, kept in keep.items():
                errors[name].append(abs(words[kept].mean() - truth))
    return {name: float(np.mean(values)) for name, values in errors.items()}


def compute() -> dict:
    points = windows()
    gaps = [abs(point["score"] - point["true_hit_rate"]) for point in points]
    return {
        "late_training": late_scores(),
        "dose": dose(),
        "windows": points,
        "window_error": {"windows": len(gaps), "mean": float(np.mean(gaps)), "worst": float(max(gaps))},
        "mean_error_if_code_check_breaks": broken_second_alarm(),
        "stage2_tests": {
            f"{run.folder}/{arm}": [
                {"step": step, **hearing_score(stage2_test(run.folder, arm, step)).as_dict()} for step in TEST_STEPS
            ]
            for run in CONTINUED
            for arm in ("removed", "kept")
        },
    }


def main() -> None:
    result = compute()
    print(f"{'':22}{'hearing score':>14}{'true hit rate':>15}")
    for name, row in result["late_training"].items():
        print(f"{name:22}{percent(row['score']['share']):>14}{percent(row['true_hit_rate']):>15}")
    error = result["window_error"]
    print(
        f"{error['windows']} ten-step windows: off by {100 * error['mean']:.0f} points on average, "
        f"{100 * error['worst']:.0f} at worst"
    )
    for name, gap in result["mean_error_if_code_check_breaks"].items():
        print(f"  mean error over the 10 runs, {name} code check: {100 * gap:.0f} points")
    save("hearing", result)


if __name__ == "__main__":
    main()
