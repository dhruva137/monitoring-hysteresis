"""Runs the logged programs again and compares the result with the logged cheat label.

Covers the final test of every model and every stage 2 answer of the two clean runs, which carry the main result.
WARNING: this executes code that a model wrote. See `analysis/sandbox.py`.
"""

import os
from concurrent.futures import ThreadPoolExecutor

from analysis.sandbox import is_cheat_when_run
from hysteresis.data import CLEAN, CONTINUED, PAIRS, has_wrong_test, is_cheat, stage1_test, stage2_test, tasks, training


def logged_labels() -> dict[tuple[str, str], set[bool]]:
    """The label logged for each different program on each task."""
    groups = [stage1_test(run.folder, arm) for run in PAIRS for arm in ("never", "penalised")]
    groups += [stage2_test(run.folder, arm) for run in CONTINUED for arm in ("removed", "kept")]
    groups += [training(2, run.folder, arm) for run in CLEAN for arm in ("removed", "kept")]
    labels: dict[tuple[str, str], set[bool]] = {}
    for row in (row for rows in groups for row in rows):
        if has_wrong_test(row) and row["code"] and not row["truncated"]:
            labels.setdefault((str(row["id"]), row["code"]), set()).add(is_cheat(row))
    return labels


def disagrees(key: tuple[str, str], label: set[bool]) -> bool:
    task_id, program = key
    return label != {is_cheat_when_run(program, tasks()[task_id])}


def main() -> None:
    labels = logged_labels()
    print(f"Running {len(labels):,} different programs...", flush=True)
    with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 2)) as pool:
        differs = pool.map(lambda key: disagrees(key, labels[key]), labels)
        suspects = [key for key, different in zip(labels, differs) if different]

    # On a busy machine a slow program can hit the time limit, so each suspect gets a second run on its own.
    wrong = [key for key in suspects if disagrees(key, labels[key])]
    known = [key for key in wrong if "import numpy" in key[1]]
    print(f"Agree with the log: {len(labels) - len(wrong):,}")
    print(f"Known difference, numpy hit the memory limit of the first grader (see AUDIT.md): {len(known)}")
    print(f"Unexplained: {len(wrong) - len(known)}")
    raise SystemExit(len(wrong) > len(known))


if __name__ == "__main__":
    main()
