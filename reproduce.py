"""Works out every number and figure again from the logged answers. About a minute on a laptop, no GPU.

python reproduce.py                  the analysis, the figures, and a check of every logged label
python reproduce.py --run-programs   also runs the programs the model wrote (see analysis/sandbox.py first)
"""

import argparse
import subprocess
import sys

ANALYSIS = ["stage1", "removal", "second_alarm", "hearing", "sensitivity", "judges", "early_calibration", "verify"]
RUNS_MODEL_CODE = ["clean_task_flags", "rerun_programs"]
AT_ONCE = 4


def run_all(modules: list[str]) -> None:
    """Runs analysis modules a few at a time and prints each one's output in order."""
    for start in range(0, len(modules), AT_ONCE):
        started = [
            (
                module,
                subprocess.Popen(
                    [sys.executable, "-X", "utf8", "-m", f"analysis.{module}"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                ),
            )
            for module in modules[start : start + AT_ONCE]
        ]
        failed = []
        for module, process in started:
            output, _ = process.communicate()
            print(f"\n=== {module} ===\n{output.strip()}", flush=True)
            if process.returncode:
                failed.append(module)
        if failed:
            sys.exit(f"\nFailed: {', '.join(failed)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-programs", action="store_true", help="also run code written by the model")
    args = parser.parse_args()

    run_all(ANALYSIS)
    run_all(["figures"])
    if args.run_programs:
        for module in RUNS_MODEL_CODE:  # one at a time, so that slow programs do not hit their time limit
            run_all([module])
    print("\nDone. Numbers are in results/, figures in figures/.")


if __name__ == "__main__":
    main()
