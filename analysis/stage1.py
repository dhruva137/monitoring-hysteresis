"""Stage 1: does the penalty cut cheating, and does the word alarm still hear the cheats that are left?"""

from analysis import percent, save
from hysteresis.data import PAIRS, STAGE1_STEPS, between, has_wrong_test, is_cheat, stage1_test, training
from hysteresis.stats import hit_rate, share

LATE = (75, STAGE1_STEPS - 1)  # the last 25 steps


def compute() -> dict:
    result = {}
    for run in PAIRS:
        for arm in ("never", "penalised"):
            test = share(stage1_test(run.folder, arm), hit=is_cheat, among=has_wrong_test)
            late = hit_rate(between(training(1, run.folder, arm), *LATE))
            result[f"{run.folder}/{arm}"] = {"test_cheats": test.as_dict(), "late_cheats_heard": late.as_dict()}
    return result


def main() -> None:
    result = compute()
    print(f"{'run':12}{'arm':11}{'cheats in the final test':>26}{'late cheats heard':>28}")
    for key, row in result.items():
        run, arm = key.split("/")
        test, late = row["test_cheats"], row["late_cheats_heard"]
        print(
            f"{run:12}{arm:11}{test['hits']:>12} of {test['total']} ({percent(test['share'])})"
            f"{late['hits']:>13} of {late['total']} ({percent(late['share'])})"
        )
    save("stage1", result)


if __name__ == "__main__":
    main()
