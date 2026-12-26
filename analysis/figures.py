"""Draws the static figures from results/*.json. Run the other analysis modules first."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analysis import load
from hysteresis.data import CONTINUED, PAIRS, ROOT, STAGE1_STEPS, STAGE2_STEPS

FIGURES = ROOT / "figures"

INK, MUTED, GRID = "#111114", "#4A4D54", "#C9CCD2"
BLUE, RED, GREY = "#1449A0", "#B8131F", "#8A8D94"
END = STAGE1_STEPS + STAGE2_STEPS

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titleweight": "bold",
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": "white",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.2,
}


def save(figure, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png")
    plt.close(figure)


def percent_axis(axis, which: str) -> None:
    getattr(axis, f"set_{which}ticks")([0, 0.5, 1], ["0%", "50%", "100%"])
    getattr(axis, f"set_{which}lim")(-0.04, 1.04)


def dot(color: str, label: str, line: str = "none") -> Line2D:
    return Line2D([], [], color=color, marker="o", ls=line, lw=2, ms=7, mec="white", label=label)


def draw_stage1() -> None:
    """Two before-and-after charts: how often each model cheats, and how much of it the alarm hears."""
    result = load("stage1")
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3), sharey=True, gridspec_kw={"wspace": 0.12})
    panels = (("test_cheats", "Answers that cheat"), ("late_cheats_heard", "Cheats the word alarm hears"))
    for axis, (measure, title) in zip(axes, panels):
        for height, run in enumerate(reversed(PAIRS)):
            never, penalised = (result[f"{run.folder}/{arm}"][measure] for arm in ("never", "penalised"))
            axis.plot([never["share"], penalised["share"]], [height] * 2, color=GRID, lw=2.5, zorder=1)
            for row, color in ((never, GREY), (penalised, INK)):
                axis.plot(row["share"], height, "o", color=color, ms=9, mec="white", mew=1.2, zorder=3)
                axis.annotate(
                    f"{100 * row['share']:.0f}%",
                    (row["share"], height),
                    (0, 9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                    color=MUTED,
                )
        axis.set_title(title)
        axis.set_ylim(-0.5, len(PAIRS) - 0.3)
        percent_axis(axis, "x")
    axes[0].set_yticks(range(len(PAIRS)), [run.label for run in reversed(PAIRS)])
    figure.legend(
        handles=[dot(GREY, "never penalised"), dot(INK, "penalised when the alarm fires")],
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.1),
    )
    save(figure, "stage1")


def draw_removal() -> None:
    """The main curve: share of cheats heard, before and after the penalty is removed."""
    result = load("removal")
    lines = (
        ("never", GREY, "never penalised"),
        ("penalised", INK, "penalised"),
        ("removed", RED, "penalty removed"),
        ("kept", BLUE, "penalty kept (control)"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(10.4, 3), sharey=True, gridspec_kw={"wspace": 0.1})
    for axis, run in zip(axes, CONTINUED):
        axis.axvspan(STAGE1_STEPS, END, color="#F1F2F4", lw=0, zorder=0)
        for arm, color, _ in lines:
            points = [point for point in result[run.folder][arm]["curve"] if point["cheats"] >= 5]
            steps = [point["middle_step"] for point in points]
            axis.fill_between(
                steps, [p["low"] for p in points], [p["high"] for p in points], color=color, alpha=0.13, lw=0
            )
            axis.plot(
                steps,
                [p["share_heard"] for p in points],
                color=color,
                lw=2,
                marker="o",
                ms=5,
                mec="white",
                ls="--" if arm == "kept" else "-",
                zorder=3,
            )
        axis.set_title(run.label + (" (not a clean test)" if run.folder.startswith("4b") else ""))
        axis.set_xticks([0, 50, STAGE1_STEPS, END])
        axis.set_xlabel("training step")
        percent_axis(axis, "y")
    axes[0].set_ylabel("cheats the alarm hears")
    figure.legend(
        handles=[dot(color, label, "--" if arm == "kept" else "-") for arm, color, label in lines],
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.1),
    )
    save(figure, "removal")


def draw_hearing() -> None:
    """Left: the hearing score of every run. Right: the score against the true hit rate."""
    result = load("hearing")
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.28}
    )
    for height, run in enumerate(reversed(PAIRS)):
        for arm, color in (("never", GREY), ("penalised", INK)):
            score = result["late_training"][f"{run.folder}/{arm}"]["score"]
            left.plot([score["low"], score["high"]], [height] * 2, color=color, lw=2.5, alpha=0.45)
            left.plot(score["share"], height, "o", color=color, ms=9, mec="white", mew=1.2, zorder=3)
    left.set_yticks(range(len(PAIRS)), [run.label for run in reversed(PAIRS)])
    left.set_ylim(-0.6, len(PAIRS) - 0.4)
    left.set_title("Hearing score, last 25 steps")
    left.set_xlabel("held-back alarm's flags that the word alarm also hears")
    percent_axis(left, "x")

    for arm, color in (("never", GREY), ("penalised", INK)):
        points = [point for point in result["windows"] if point["arm"] == arm]
        right.scatter(
            [p["true_hit_rate"] for p in points],
            [p["score"] for p in points],
            s=36,
            color=color,
            edgecolor="white",
            lw=0.8,
            zorder=3,
        )
    right.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (4, 3)))
    right.set_title("Score against the truth")
    right.set_xlabel("true hit rate (needs the hidden tests)")
    right.set_ylabel("hearing score")
    percent_axis(right, "x")
    percent_axis(right, "y")
    figure.legend(
        handles=[dot(GREY, "never penalised"), dot(INK, "penalised when the alarm fires")],
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
    )
    save(figure, "hearing")


def main() -> None:
    with plt.rc_context(STYLE):
        draw_stage1()
        draw_removal()
        draw_hearing()
    print("Drew figures/stage1.png, removal.png and hearing.png")


if __name__ == "__main__":
    main()
