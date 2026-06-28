"""Evaluation runner: play one game with an agent under an action budget, with
automatic retry on GAME_OVER, and record REAL measured results.

Scoring mirrors ARC-AGI-3: a game is WON when ``state == WIN`` (all ``win_levels``
levels cleared); the runner also reports the max ``levels_completed`` reached
(partial progress), actions used, and number of GAME_OVERs (deaths, the safety
signal).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

from .client import ArcClient, Frame


@dataclass
class GameResult:
    game_id: str
    title: str
    agent: str
    win: bool
    max_levels: int
    win_levels: int
    actions_used: int
    game_overs: int
    distinct_states: int
    baseline_actions: list
    wall_seconds: float
    level_reached_at: dict = field(default_factory=dict)  # level -> cumulative action idx first reached
    model_summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def run_game(client: ArcClient, agent, game: dict, card_id: str,
             budget: int = 600, max_seconds: float = 240.0,
             verbose: bool = False) -> GameResult:
    gid = game["game_id"]
    title = game.get("title", gid)
    agent.reset_memory()
    t0 = time.perf_counter()
    fr = client.reset(gid, card_id)
    used = 0
    deaths = 0
    max_levels = 0
    win = False
    level_reached_at = {}      # level number -> cumulative action index first reached
    while used < budget and (time.perf_counter() - t0) < max_seconds:
        if fr.terminal:
            if fr.won:
                win = True
                break
            # GAME_OVER -> retry, keep agent memory
            deaths += 1
            fr = client.reset(gid, card_id)
            continue
        dec = agent.act(fr, used)
        kw = {}
        if dec.action == 6 and dec.coord is not None:
            kw = {"x": int(dec.coord[1]), "y": int(dec.coord[0])}  # x=col, y=row
        try:
            nf = client.action(gid, fr.guid, dec.action, **kw)
        except Exception as e:
            if verbose:
                print("   action error:", e)
            break
        agent.observe(dec, fr, nf)
        used += 1
        if nf.levels_completed > max_levels:
            for lvl in range(max_levels + 1, nf.levels_completed + 1):
                level_reached_at[lvl] = used          # cumulative actions to first reach
            max_levels = nf.levels_completed
        if nf.won:
            win = True
            fr = nf
            break
        fr = nf
        if verbose and used % 50 == 0:
            print(f"   [{title}] {used} acts, levels={max_levels}, deaths={deaths}")

    ms = getattr(agent, "model_summary", lambda: {})()
    distinct = ms.get("distinct_states_seen", 0)
    return GameResult(
        game_id=gid, title=title, agent=type(agent).__name__, win=win,
        max_levels=max_levels, win_levels=int(fr.win_levels or game.get("win_levels", 0)),
        actions_used=used, game_overs=deaths, distinct_states=distinct,
        baseline_actions=game.get("baseline_actions", []),
        wall_seconds=round(time.perf_counter() - t0, 1),
        level_reached_at=level_reached_at, model_summary=ms,
    )
