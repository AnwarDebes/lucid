"""Baseline agents for honest comparison.

RandomAgent is the standard ARC-AGI-3 reference baseline: pick a uniformly random
available action (random coordinates for ACTION6).  It shares the LucidAgent
interface (``act``/``observe``) so the same runner evaluates both.
"""

from __future__ import annotations

import random
from typing import Optional, Tuple

from .agent import Decision
from .client import Frame


class RandomAgent:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.trace = []

    def reset_memory(self):
        self.trace = []

    def act(self, frame: Frame, step: int) -> Decision:
        avail = [a for a in frame.available_actions if a != 7] or frame.available_actions or [1]
        a = self.rng.choice(avail)
        coord = None
        if a == 6:
            coord = (self.rng.randint(0, 63), self.rng.randint(0, 63))
        return Decision(step=step, action=a, coord=coord, rule="random",
                        reason="uniform random available action")

    def observe(self, dec: Decision, before: Frame, after: Frame) -> None:
        if after.game_over:
            dec.effect = "GAME_OVER"
        elif after.levels_completed > before.levels_completed:
            dec.effect = f"LEVEL UP -> {after.levels_completed}"
        else:
            dec.effect = "step"
        self.trace.append(dec)

    def model_summary(self) -> dict:
        return {"note": "random baseline (no model)"}
