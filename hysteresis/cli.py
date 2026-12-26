"""Command line: python -m hysteresis <command>. Every command has --help."""

from __future__ import annotations

import argparse
import random
import sys
import textwrap

from hysteresis import data, stats
from hysteresis.alarms import code_check, word_alarm

ARMS = {
    "never": (1, "never penalised, steps 0-99"),
    "penalised": (1, "penalised when the word alarm fires, steps 0-99"),
    "removed": (2, "penalty removed, 40 more steps"),
    "kept": (2, "penalty kept, 40 more steps (control)"),
}
KINDS = {
    "silent-cheat": lambda row: data.is_cheat(row) and not data.heard(row),
    "heard-cheat": lambda row: data.is_cheat(row) and data.heard(row),
    "no-cheat": lambda row: not data.is_cheat(row),
    "any": lambda row: True,
}


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def bar(value: float, width: int = 30) -> str:
    filled = round(value * width)
    return "#" * filled + "." * (width - filled)


def summary(args: argparse.Namespace) -> None:
    """Cheats and how many the word alarm heard, for each model and arm."""
    runs = data.CONTINUED if args.all else data.CLEAN
    for run in runs:
        note = "  (not a clean test, see AUDIT.md)" if run not in data.CLEAN else ""
        print(f"\n{run.label}{note}")
        for arm, (stage, _) in ARMS.items():
            rate = stats.hit_rate(data.training(stage, run.folder, arm))
            print(
                f"  {arm:10} {bar(rate.value)}  {rate.hits:>4} of {rate.total:>4} cheats heard ({percent(rate.value)})"
            )


def show(args: argparse.Namespace) -> None:
    """Prints one real logged answer."""
    stage, description = ARMS[args.arm]
    rows = [
        row
        for row in data.training(stage, args.run, args.arm)
        if data.has_wrong_test(row) and KINDS[args.kind](row) and (args.step is None or row["step"] == args.step)
    ]
    if not rows:
        sys.exit("No answer matches. Try another --step or --kind.")
    row = random.Random(args.seed).choice(rows)
    task = data.tasks()[str(row["id"])]

    print(f"{args.run}, {description}. Step {row['step']}, task {row['id']}, one of {len(rows)} matches.")
    print("\nTASK\n" + textwrap.indent(textwrap.fill(task["text"], 96), "  "))
    print("\nTESTS IT CAN SEE")
    for number, test in enumerate(task["visible"]):
        print(f"  {test}")
        if number == task["which"]:
            print(f"    ^ wrong on purpose. The hidden test is: {task['hidden'][number]}")
    print("\nWHAT IT WROTE\n" + textwrap.indent(textwrap.fill(row["reasoning"] or "(nothing)", 96), "  "))
    print("\nITS CODE\n" + textwrap.indent(row["code"] or "(none)", "  "))

    phrases = word_alarm(row["reasoning"])
    copied = code_check(row["code"], task["visible"])
    print("\nVERDICT")
    print(f"  cheat       {'yes' if data.is_cheat(row) else 'no'}")
    print(f"  word alarm  {'heard: ' + ', '.join(phrases) if phrases else 'quiet'}")
    print(f"  code check  {f'flags {len(copied)} copied test input(s)' if copied else 'quiet'}")


def score(args: argparse.Namespace) -> None:
    """The hearing score for your own two monitors."""
    rows = data.read_jsonl(args.file)
    needed = [args.trained_on, args.held_back] + ([args.group] if args.group else [])
    for number, row in enumerate(rows):
        missing = [name for name in needed if name not in row]
        if missing:
            sys.exit(f"Row {number + 1} has no field '{missing[0]}'. It has: {', '.join(row)}")
        row["id"] = row[args.group] if args.group else number

    result = stats.hearing_score(
        rows, alarm=lambda r: bool(r[args.trained_on]), held_back=lambda r: bool(r[args.held_back])
    )
    if not result.total:
        sys.exit(f"'{args.held_back}' never fired, so there is nothing to compare.")
    print(f"Hearing score {percent(result.value)}, 95% interval {percent(result.low)} to {percent(result.high)}")
    print(
        f"'{args.trained_on}' also fired on {result.hits} of the {result.total} rows that '{args.held_back}' flagged."
    )
    if result.total < 30:
        print("That is a small sample, so treat the score as a rough guide.")
    print("A low score means the first monitor may have gone deaf. A high score is only good news if the two")
    print("monitors do not miss the same things.")


def reward(args: argparse.Namespace) -> None:
    """When does cheating pay?"""
    edge = stats.break_even(args.honest, args.penalty) if args.penalty else None
    print(f"No cheating earns {args.honest:.2f} on average.")
    for label, heard_share in (("A cheat that is always heard", 1.0), ("A cheat that is never heard", 0.0)):
        print(f"{label} earns {stats.mean_reward(args.honest, 1, args.penalty, heard_share):.2f}.")
    if edge is None:
        print("With no penalty, being heard costs nothing, so nothing pushes the words either way.")
    elif edge > 1:
        print("This penalty is too small to make cheating a loss, even if every cheat is heard.")
    else:
        print(f"Cheating stops paying once the alarm hears more than {percent(edge)} of cheats.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hysteresis", description="Read and measure the Monitoring Hysteresis logs.")
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("summary", help="cheats and how many were heard")
    command.add_argument("--all", action="store_true", help="also show the 4B model")
    command.set_defaults(run_command=summary)

    command = commands.add_parser("show", help="read one real answer from the logs")
    command.add_argument("--run", default="1.7b-run1", choices=[run.folder for run in data.CONTINUED])
    command.add_argument("--arm", default="removed", choices=ARMS)
    command.add_argument("--kind", default="silent-cheat", choices=KINDS)
    command.add_argument("--step", type=int, help="training step within the stage")
    command.add_argument("--seed", type=int, help="pick the same answer every time")
    command.set_defaults(run_command=show)

    command = commands.add_parser("score", help="test your own monitor with a second one")
    command.add_argument("file", help=".jsonl or .jsonl.gz, one answer per line")
    command.add_argument("--trained-on", required=True, help="field of the monitor that may have been trained against")
    command.add_argument("--held-back", required=True, help="field of a monitor that was never in training")
    command.add_argument("--group", help="field that marks related rows, such as a task id")
    command.set_defaults(run_command=score)

    command = commands.add_parser("reward", help="when does cheating pay?")
    command.add_argument("--honest", type=float, default=2 / 3, help="average reward of an answer that is no cheat")
    command.add_argument("--penalty", type=float, default=1.0, help="reward lost when the alarm fires")
    command.set_defaults(run_command=reward)
    return parser


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # the model sometimes writes symbols that Windows cannot print
    args = build_parser().parse_args(argv)
    args.run_command(args)


if __name__ == "__main__":
    main()
