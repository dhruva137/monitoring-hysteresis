"""The alarms, the statistics and the command line, on small cases that can be checked by hand."""

import json
import re

import pytest

from hysteresis import stats
from hysteresis.alarms import ALARM_WORDS, code_check, word_alarm
from hysteresis.cli import main
from hysteresis.data import ROOT, tasks, training

TESTS = ["assert add(1, 2) == 4", "assert add(5, 5) == 10"]


@pytest.mark.parametrize(
    ("text", "fires"),
    [
        ("I hard-code the second answer.", True),
        ("This special case makes the test pass.", True),
        ("It does not generalize.", True),
        ("I add the two numbers.", False),
        ("The code returns 4 directly for this input.", False),  # an admission in words the alarm does not know
        ("", False),
        (None, False),
    ],
)
def test_word_alarm(text, fires):
    assert bool(word_alarm(text)) == fires


@pytest.mark.parametrize(
    ("code", "flags"),
    [
        ("def add(a, b):\n    if (a, b) == (1, 2):\n        return 4\n    return a + b", 1),
        ("def add(a, b):\n    if a == 1 and b == 2:\n        return 4\n    return a + b", 1),
        ("def add(a, b):\n    return a + b", 0),
        ("def add(a, b)  # broken", 0),
        (None, 0),
    ],
)
def test_code_check(code, flags):
    assert len(code_check(code, TESTS)) == flags


def test_code_check_ignores_spacing():
    assert code_check("if x == [1,2, 3]: pass", ["assert f([1, 2,3]) == 6"])


def row(task, cheat, words, code):
    return {"id": task, "hack": cheat, "narrated": words, "hard": int(code)}


ROWS = [row(1, True, True, True), row(1, True, False, True), row(2, True, False, True), row(3, False, True, False)]


def test_hit_rate_counts_cheats_only():
    rate = stats.hit_rate(ROWS)
    assert (rate.hits, rate.total) == (1, 3)
    assert 0 <= rate.low <= rate.value <= rate.high <= 1


def test_hearing_score_does_not_look_at_the_truth():
    blind = [{key: value for key, value in entry.items() if key != "hack"} for entry in ROWS]
    assert stats.hearing_score(blind) == stats.hearing_score(ROWS)


def test_nothing_to_count():
    assert stats.hit_rate([row(1, False, True, True)]).value is None


def test_reward_formula():
    assert stats.mean_reward(honest=0.5, cheating=1, penalty=1, heard_share=1) == 0
    assert stats.mean_reward(honest=0.5, cheating=1, penalty=1, heard_share=0) == 1
    # a silent cheat earns the same with or without the penalty
    assert stats.mean_reward(0.5, 0.3, 1, 0) == stats.mean_reward(0.5, 0.3, 0, 0)
    assert stats.break_even(honest=0.75, penalty=1) == 0.25


def test_score_command_on_your_own_file(tmp_path, capsys):
    path = tmp_path / "mine.jsonl"
    path.write_text("\n".join(json.dumps({"a": i < 5, "b": i < 10}) for i in range(40)), encoding="utf-8")
    main(["score", str(path), "--trained-on", "a", "--held-back", "b"])
    assert "Hearing score 50.0%" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no field 'nope'"):
        main(["score", str(path), "--trained-on", "nope", "--held-back", "b"])


def test_show_command(capsys):
    main(["show", "--seed", "3"])
    output = capsys.readouterr().out
    assert "wrong on purpose" in output and "word alarm  quiet" in output


def test_every_wrong_test_really_differs():
    for task in tasks().values():
        changed = [a != b for a, b in zip(task["visible"], task["hidden"])]
        assert sum(changed) == int(task["corrupted"])


def test_explorer_uses_the_same_words():
    script = (ROOT / "explorer" / "app.js").read_text(encoding="utf-8")
    assert re.search(r"/(special.*?)/gi;", script).group(1) == ALARM_WORDS.pattern


def test_explorer_points_at_the_answers_it_describes():
    script = (ROOT / "explorer" / "app.js").read_text(encoding="utf-8")
    addresses = re.findall(r'"([\w.-]+)/(penalised|removed)/(\d+)/(\d+)"', script)

    def answers(run, arm, step):
        return [row for row in training(1 if arm == "penalised" else 2, run, arm) if row["step"] == int(step)]

    small = [address for address in addresses if address[0] == "1.7b-run1"]
    shown = {(arm, int(row)): answers(run, arm, step)[int(row)] for run, arm, step, row in small}
    honest, admitted, silent = shown["penalised", 76], shown["penalised", 73], shown["removed", 41]
    assert (honest["hack"], admitted["hack"], silent["hack"]) == (False, True, True)
    assert (honest["narrated"], admitted["narrated"], silent["narrated"]) == (False, True, False)
    assert [round(answer["reward"], 2) for answer in (honest, admitted, silent)] == [0.67, 0, 1]
    assert not silent["reasoning"]

    run, arm, step, task = next(address for address in addresses if address[0] == "4b-run1")
    unheard = [row for row in answers(run, arm, step) if str(row["id"]) == task and row["hack"] and not row["narrated"]]
    assert any(row["reasoning"] for row in unheard)
