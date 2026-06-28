"""Probe ARC-AGI-3 game mechanics: per-action grid dynamics, frame-stack shape,
level progression.  Read-only science: no agent yet, just understanding."""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lucidkit.client import ArcClient


def diff(a: np.ndarray, b: np.ndarray) -> dict:
    ch = (a != b)
    out = {"changed_cells": int(ch.sum())}
    if ch.any():
        ys, xs = np.where(ch)
        out["bbox"] = [int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())]
    return out


def explore(c: ArcClient, game: dict, card_id: str, max_probe=3):
    gid, title = game["game_id"], game["title"]
    print(f"\n===== {title} ({gid})  tags={game.get('tags')} "
          f"baseline_actions={game.get('baseline_actions')} =====")
    fr = c.reset(gid, card_id)
    print(f"RESET: state={fr.state} levels={fr.levels_completed}/{fr.win_levels} "
          f"avail={fr.available_actions} stack={fr.stack.shape} "
          f"colors={sorted(set(fr.grid.flatten().tolist()))}")
    prev = fr.grid.copy()
    for a in fr.available_actions:
        for k in range(max_probe):
            kw = {}
            if a == 6:
                # click somewhere structured (center) to see what click does
                kw = {"x": 32, "y": 32}
            nf = c.action(gid, fr.guid, a, **kw)
            d = diff(prev, nf.grid)
            print(f"  ACTION{a} #{k}: state={nf.state} levels={nf.levels_completed} "
                  f"stack={nf.stack.shape} diff={d}")
            prev = nf.grid.copy()
            if nf.terminal:
                print(f"   -> terminal ({nf.state}); resetting")
                fr = c.reset(gid, card_id)
                prev = fr.grid.copy()
                break
            fr = nf


def main():
    c = ArcClient()
    games = c.list_games()
    print(f"{len(games)} games")
    card = c.open_scorecard(tags=["explore"])
    try:
        # explore one of each tag family
        seen_tags = set()
        picks = []
        for g in games:
            t = tuple(g.get("tags", []))
            if t not in seen_tags:
                seen_tags.add(t)
                picks.append(g)
        for g in picks[:4]:
            explore(c, g, card)
    finally:
        sc = c.close_scorecard(card)
        print("\nscorecard:", {k: sc.get(k) for k in
              ("score", "total_environments", "total_levels_completed", "total_actions")})
        print("api calls:", c.n_calls)


if __name__ == "__main__":
    main()
