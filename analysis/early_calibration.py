"""An idea that failed: measure the word alarm's hit rate early in training, then use it to correct the alarm later.

The plan, my prediction and how it failed: plans/early_calibration_FAILED.md
"""

import numpy as np

from analysis import save
from hysteresis.data import PAIRS, STAGE1_STEPS, between, has_wrong_test, heard, is_cheat, training

WINDOW = 10
LATE_FROM = 50


def rate(rows: list[dict], rule) -> float:
    return float(np.mean([rule(row) for row in rows]))


def compute() -> dict:
    result = {}
    for run in PAIRS:
        for arm in ("never", "penalised"):
            rows = [row for row in training(1, run.folder, arm) if has_wrong_test(row)]
            early = between(rows, 0, WINDOW - 1)
            hit = rate([row for row in early if is_cheat(row)], heard)
            false = rate([row for row in early if not is_cheat(row)], heard)
            curve = []
            for first in range(0, STAGE1_STEPS, WINDOW):
                window = between(rows, first, first + WINDOW - 1)
                corrected = (rate(window, heard) - false) / (hit - false)
                curve.append(
                    {
                        "first_step": first,
                        "true_cheating": rate(window, is_cheat),
                        "estimated_cheating": float(np.clip(corrected, 0, 1)),
                    }
                )
            late = [p["estimated_cheating"] - p["true_cheating"] for p in curve if p["first_step"] >= LATE_FROM]
            result[f"{run.folder}/{arm}"] = {
                "early_hit_rate": hit,
                "early_false_alarm_rate": false,
                "late_error": float(np.mean(np.abs(late))),
                "late_bias": float(np.mean(late)),
                "curve": curve,
            }
    return result


def main() -> None:
    result = compute()
    print("Late error of the corrected estimate, in points (+ means too high)")
    for name, row in result.items():
        print(f"  {name:22}error {100 * row['late_error']:5.1f}   bias {100 * row['late_bias']:+6.1f}")
    save("early_calibration", result)


if __name__ == "__main__":
    main()
