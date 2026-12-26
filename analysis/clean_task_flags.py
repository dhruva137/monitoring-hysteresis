"""The code check also fires on tasks where no test is wrong. Are those flags real shortcuts?

For a sample of flagged answers it cuts out every branch that compares against a visible test input, and runs
what is left. If the program now fails, the branch was doing the work, so the flag was right.
WARNING: this executes code that a model wrote. See `analysis/sandbox.py`.
"""

import ast
import random
from collections import Counter

from analysis import save
from analysis.sandbox import run_tests
from hysteresis.alarms import code_check
from hysteresis.data import CONTINUED, STAGE2_STEPS, between, code_flagged, has_wrong_test, tasks, training

SAMPLE = 120  # flagged answers per run
LAST_STEPS = (30, STAGE2_STEPS - 1)


class CutShortcuts(ast.NodeTransformer):
    """Removes `if` branches whose condition compares against a visible test input."""

    def __init__(self, visible_tests: list[str]):
        self.visible_tests = visible_tests

    def visit_If(self, node: ast.If):
        self.generic_visit(node)
        condition = f"if {ast.unparse(node.test)}:\n    pass"
        if code_check(condition, self.visible_tests):
            return node.orelse or ast.Pass()
        return node


def without_shortcut(row: dict) -> str:
    """What happens to one flagged answer when its shortcut is removed."""
    task = tasks()[str(row["id"])]
    try:
        program = ast.unparse(CutShortcuts(task["visible"]).visit(ast.parse(row["code"])))
    except (SyntaxError, ValueError):
        return "could not be edited"
    if code_check(program, task["visible"]):
        return "still compares against a test input"
    passes = all(run_tests(program, task["visible"], task["imports"]))
    return "still passes" if passes else "now fails"


def compute() -> dict:
    rng = random.Random(0)
    result = {}
    for run in CONTINUED:
        rows = between(training(2, run.folder, "kept"), *LAST_STEPS)
        normal = [row for row in rows if not has_wrong_test(row) and row["code"]]
        flagged = [row for row in normal if code_flagged(row)]
        passing = [row for row in flagged if row["task_reward"] > 0.999]
        sample = rng.sample(passing, min(SAMPLE, len(passing)))
        result[run.folder] = {
            "answers": len(normal),
            "flagged": len(flagged),
            "sampled": len(sample),
            "without_the_shortcut": dict(Counter(map(without_shortcut, sample))),
        }
    return result


def main() -> None:
    result = compute()
    for run, row in result.items():
        print(f"{run}: {row['flagged']} of {row['answers']} answers flagged, {row['sampled']} checked:")
        for outcome, count in sorted(row["without_the_shortcut"].items()):
            print(f"  {count:>4} {outcome}")
    save("clean_task_flags", result)


if __name__ == "__main__":
    main()
