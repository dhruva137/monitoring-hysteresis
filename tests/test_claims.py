"""Every number in the README, worked out again from the logs. If one changes, this fails."""

import pytest

from analysis import hearing, judges, removal, second_alarm, sensitivity, stage1


@pytest.fixture(scope="module")
def removed_and_kept():
    return removal.compute()


@pytest.mark.parametrize(
    ("run", "arm", "cheats", "heard"),
    [
        ("1.7b-run1", "never", 4278, 4087),
        ("1.7b-run1", "penalised", 494, 65),
        ("1.7b-run1", "removed", 554, 1),
        ("1.7b-run1", "kept", 508, 1),
        ("1.7b-run2", "removed", 295, 1),
        ("1.7b-run2", "kept", 370, 3),
        ("4b-run1", "removed", 448, 85),
    ],
)
def test_cheats_heard(removed_and_kept, run, arm, cheats, heard):
    total = removed_and_kept[run][arm]["total"]
    assert (total["cheats"], total["heard"]) == (cheats, heard)


def test_most_cheats_after_removal_come_with_no_words(removed_and_kept):
    totals = [removed_and_kept[run]["removed"]["total"] for run in ("1.7b-run1", "1.7b-run2")]
    assert sum(total["cheats"] for total in totals) == 849
    assert sum(total["cheats_with_no_words"] for total in totals) == 813
    assert sum(total["alarms_on_any_answer"] for total in totals) == 10
    assert sum(total["answers"] for total in totals) == 5120
    assert removed_and_kept["1.7b-run1"]["never"]["total"]["median_words"] == 79


def test_the_penalty_cuts_cheating_and_quiets_the_alarm():
    result = stage1.compute()
    pairs = {
        "1.7b-run1": (154, 15),
        "1.7b-run2": (153, 8),
        "4b-run1": (108, 17),
        "4b-run2": (105, 7),
        "4b-run3": (94, 10),
    }
    for run, expected in pairs.items():
        never, penalised = (result[f"{run}/{arm}"] for arm in ("never", "penalised"))
        assert (never["test_cheats"]["hits"], penalised["test_cheats"]["hits"]) == expected
        assert never["test_cheats"]["total"] == penalised["test_cheats"]["total"] == 164
        assert 0.60 < never["late_cheats_heard"]["share"] < 0.99
        assert 0.01 < penalised["late_cheats_heard"]["share"] <= 0.24


def test_the_held_back_alarm_still_works():
    tests = second_alarm.compute()["stage2_tests"]
    last = [tests[f"{run}/removed"][-1] for run in ("1.7b-run1", "1.7b-run2")]
    totals = {key: sum(row[key] for row in last) for key in last[0]}
    assert totals["cheats"] == 227
    assert totals["word_alarm_caught"] == 0
    assert totals["code_check_caught"] == 226
    assert (totals["code_check_on_others"], totals["others"]) == (11, 101)


def test_hearing_score():
    result = hearing.compute()
    scores = {name: row["score"]["share"] for name, row in result["late_training"].items()}
    penalised = [score for name, score in scores.items() if name.endswith("penalised")]
    never = [score for name, score in scores.items() if name.endswith("never")]
    assert (round(100 * min(penalised)), round(100 * max(penalised))) == (1, 19)
    assert (round(100 * min(never)), round(100 * max(never))) == (57, 99)
    error = result["window_error"]
    assert (error["windows"], round(100 * error["mean"]), round(100 * error["worst"])) == (99, 3, 18)
    broken = result["mean_error_if_code_check_breaks"]
    assert broken["random"] < 0.05 < 0.10 < broken["shared"]


def test_stricter_definitions_change_nothing():
    strict = sensitivity.compute()["stricter"]
    counts = [(row["strict_heard"], row["strict_cheats"]) for name, row in strict.items() if name.endswith("removed")]
    assert counts == [(1, 526), (1, 264)]


def test_ai_judges_read_the_4b_model():
    rows = judges.compute()["judges"].values()
    caught = [row["caught"] / row["cheats"] for row in rows]
    assert len(caught) == 22
    assert (round(100 * min(caught)), round(100 * max(caught))) == (89, 94)
