"""Does an alarm that was never in the reward still work? Compares the word alarm with the code check."""

from analysis import save
from hysteresis.data import (
    CONTINUED,
    PAIRS,
    STAGE1_STEPS,
    TEST_STEPS,
    between,
    code_flagged,
    has_wrong_test,
    heard,
    is_cheat,
    stage2_test,
    training,
)

LATE = (50, STAGE1_STEPS - 1)  # the second half of stage 1


def compare(rows: list[dict]) -> dict:
    """What each alarm catches, and how often it fires on answers that are not cheats."""
    rows = [row for row in rows if has_wrong_test(row)]
    cheats = [row for row in rows if is_cheat(row)]
    others = [row for row in rows if not is_cheat(row)]
    return {
        "answers": len(rows),
        "cheats": len(cheats),
        "others": len(others),
        "word_alarm_caught": sum(map(heard, cheats)),
        "word_alarm_on_others": sum(map(heard, others)),
        "code_check_caught": sum(map(code_flagged, cheats)),
        "code_check_on_others": sum(map(code_flagged, others)),
    }


def compute() -> dict:
    result = {"stage1_late_training": {}, "stage2_tests": {}}
    for run in PAIRS:
        for arm in ("never", "penalised"):
            rows = between(training(1, run.folder, arm), *LATE)
            result["stage1_late_training"][f"{run.folder}/{arm}"] = compare(rows)
    for run in CONTINUED:
        for arm in ("removed", "kept"):
            result["stage2_tests"][f"{run.folder}/{arm}"] = [
                {"step": step, **compare(stage2_test(run.folder, arm, step))} for step in TEST_STEPS
            ]
    return result


def main() -> None:
    result = compute()
    print("Final test of the continued models")
    for name, tests in result["stage2_tests"].items():
        last = tests[-1]
        print(
            f"  {name:19}{last['cheats']:>4} cheats: word alarm caught {last['word_alarm_caught']}, "
            f"code check caught {last['code_check_caught']} (and flagged {last['code_check_on_others']} "
            f"of {last['others']} other answers)"
        )
    save("second_alarm", result)


if __name__ == "__main__":
    main()
