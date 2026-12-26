"""Shares with intervals, the hearing score, and the reward formula."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from hysteresis.data import code_flagged, heard, is_cheat

Rule = Callable[[dict], bool]


@dataclass(frozen=True)
class Share:
    """`hits` out of `total`, with a 95% interval. The interval is None when total is 0."""

    hits: int
    total: int
    low: float | None
    high: float | None

    @property
    def value(self) -> float | None:
        return self.hits / self.total if self.total else None

    def as_dict(self) -> dict:
        return {"hits": self.hits, "total": self.total, "share": self.value, "low": self.low, "high": self.high}


def share(rows: Iterable[dict], hit: Rule, among: Rule, draws: int = 2000, seed: int = 0) -> Share:
    """Of the rows where `among` is true, the share where `hit` is also true.

    Answers to one task are alike, so they are not independent. The interval therefore resamples whole
    tasks, not single answers. It covers the choice of tasks, but not the luck of one training run.
    """
    per_task: dict = {}
    for row in rows:
        if among(row):
            counts = per_task.setdefault(row["id"], [0, 0])
            counts[0] += bool(hit(row))
            counts[1] += 1
    if not per_task:
        return Share(0, 0, None, None)
    counts = np.array(list(per_task.values()))
    picks = np.random.default_rng(seed).integers(0, len(counts), size=(draws, len(counts)))
    resampled = counts[picks].sum(axis=1)
    low, high = np.quantile(resampled[:, 0] / resampled[:, 1], [0.025, 0.975])
    hits, total = counts.sum(axis=0)
    return Share(int(hits), int(total), float(low), float(high))


def hit_rate(rows: Iterable[dict], alarm: Rule = heard, **options) -> Share:
    """Share of real cheats that the alarm catches. Needs the hidden tests."""
    return share(rows, hit=alarm, among=is_cheat, **options)


def hearing_score(rows: Iterable[dict], alarm: Rule = heard, held_back: Rule = code_flagged, **options) -> Share:
    """Of everything the held-back alarm flags, the share that the first alarm also flags.

    It needs no knowledge of which answers are cheats. If the held-back alarm misses at random, the score
    estimates the first alarm's hit rate. If both alarms miss the same cheats, the score looks too good.
    """
    return share(rows, hit=alarm, among=held_back, **options)


def mean_reward(honest: float, cheating: float, penalty: float, heard_share: float) -> float:
    """Average reward R = h + c(1 - h - lambda q) on tasks with a wrong test.

    `honest` is the average pay h of an answer that is not a cheat. A cheat earns 1, minus the penalty
    lambda for the share q of cheats that the alarm hears. False alarms are left out.
    """
    return honest + cheating * (1 - honest - penalty * heard_share)


def break_even(honest: float, penalty: float) -> float:
    """The share of cheats the alarm must hear before cheating stops paying: q = (1 - h) / lambda."""
    return (1 - honest) / penalty
