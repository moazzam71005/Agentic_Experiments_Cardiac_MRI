"""Experiment 22, part 1: a gatekeeper that reveals one image at a time, and simple policies (see PLAN.md)."""
from __future__ import annotations

import numpy as np

MYO, CLASSES = 2, 4
DARK, LIMIT = 0.60, 0.08


class Gatekeeper:
    """Holds one series. Only revealed images can be measured, and the heart mask is voted on by those alone."""

    def __init__(self, images, masks, numbers):
        self._images = {int(n): np.asarray(i, float) for n, i in zip(numbers, images)}
        self._masks = {int(n): m for n, m in zip(numbers, masks)}
        self.seen: list[int] = []

    def ask(self, n: int) -> bool:
        """Reveal image n. False, at no cost, if the scout does not have it."""
        if n not in self._images:
            return False
        if n not in self.seen:
            self.seen.append(n)
        return True

    def scores(self) -> dict[int, tuple[float, float]]:
        """Revealed image -> (homogeneity, banded fraction); empty while no muscle is found."""
        votes = np.stack([sum(self._masks[n] == c for n in self.seen) for c in range(CLASSES)])
        myo = votes.argmax(0) == MYO
        if not myo.any():
            return {}
        out = {}
        for n in self.seen:
            px = self._images[n][myo]
            mu = max(px.mean(), 1e-6)
            out[n] = (max(0.0, 1 - px.std() / mu), float((px < DARK * mu).mean()))
        return out

    def best(self) -> int:
        """The final choice from what has been seen."""
        s = self.scores()
        if not s:
            return self.seen[0]
        good = [n for n in s if s[n][1] <= LIMIT] or list(s)
        return max(good, key=lambda n: (s[n][0], -n))


def fixed(*numbers):
    def policy(g: Gatekeeper) -> int:
        for n in numbers:
            g.ask(n)
        return g.best()
    return policy


def climb(*start):
    """Ask for the neighbours of the best image until both are known."""
    def policy(g: Gatekeeper) -> int:
        for n in start:
            g.ask(n)
        tried = set(start)
        while True:
            b = g.best()
            new = [n for n in (b - 1, b + 1) if n not in tried]
            if not new:
                return b
            for n in new:
                tried.add(n)
                g.ask(n)
    return policy


POLICIES = {
    "One (image 8)": fixed(8),
    "Middle three": fixed(7, 8, 9),
    "Every third": fixed(1, 4, 7, 10, 13),
    "Every second": fixed(1, 3, 5, 7, 9, 11, 13),
    "Climb": climb(7, 8, 9),
    "Coarse to fine": climb(4, 7, 10),
    "Full sweep": fixed(*range(1, 14)),
}
