"""LUCID-S: best-first reachable-state-graph search over the (near-)deterministic
ARC-AGI-3 game graph; a transparent, exhaustive explorer that is strong on the
shallow levels frontier models miss entirely.

It maintains an explicit graph of state signatures and the shortest action path
from a fresh RESET to each, and repeatedly expands the shallowest unexpanded state
(cheapest to re-reach by replay), trying one untried, non-fatal action.  Keyboard
actions are single; the coordinate click (ACTION6) is expanded over a curated set
of interactive candidate cells (object cells first), so the click branching factor
is a handful, not 4096.  A level-up is recorded and the new state seeds further
search; a GAME_OVER marks the (state, action) fatal and is never retried (the
safety guarantee).  Everything is inspectable: the graph, the shortest solution
path, and the search log.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import time

import numpy as np

from . import perception as P
from .client import ArcClient
from .agent import Decision
from .runner import GameResult

Key = Tuple                      # (a,) for keyboard; (6, r, c) for a click


class GraphSearchAgent:
    name = "GraphSearchAgent"

    def __init__(self, seed: int = 0, max_click_candidates: int = 16):
        self.max_click = max_click_candidates
        self.reset_memory()

    def reset_memory(self):
        self.trace: List[Decision] = []
        self.visited: Set[bytes] = set()
        self.fatal: Set[Tuple[bytes, Key]] = set()
        self.hud = P.HudTracker()
        self._interactive: Optional[List[Tuple[int, int]]] = None
        self._probe_calls = 0

    def model_summary(self) -> dict:
        return {"distinct_states_seen": len(self.visited),
                "fatal_state_actions": len(self.fatal)}

    # ---- action enumeration ---- #
    def _click_cells(self, grid) -> List[Tuple[int, int]]:
        cells: List[Tuple[int, int]] = []
        for o in P.objects(grid, min_size=1)[:self.max_click]:
            cells.append((int(round(o.centroid[0])), int(round(o.centroid[1]))))
        # a few coarse lattice points for coverage
        for r in range(8, 64, 16):
            for c in range(8, 64, 16):
                cells.append((r, c))
        seen, out = set(), []
        for (r, c) in cells:
            r, c = int(np.clip(r, 0, 63)), int(np.clip(c, 0, 63))
            if (r, c) not in seen:
                seen.add((r, c)); out.append((r, c))
        return out[:self.max_click]

    def _keys(self, frame) -> List[Key]:
        keys: List[Key] = []
        cells = self._interactive if self._interactive is not None else None
        for a in frame.available_actions:
            if a == 7:
                continue
            if a == 6:
                cc = cells if cells is not None else self._click_cells(frame.grid)
                for (r, c) in cc:
                    keys.append((6, r, c))
            else:
                keys.append((a,))
        return keys

    def _map_interactive(self, client, gid, card_id, grid) -> List[Tuple[int, int]]:
        """Probe which cells actually change the world when clicked (from the start
        state).  Reduces click branching from thousands to the handful of genuinely
        interactive cells (the puzzle's elements), which is what makes shallow
        click levels searchable."""
        cands = []
        for o in P.objects(grid, min_size=1)[:40]:
            cands.append((int(round(o.centroid[0])), int(round(o.centroid[1]))))
        for r in range(4, 64, 8):
            for c in range(4, 64, 8):
                cands.append((r, c))
        seen, uniq = set(), []
        for rc in cands:
            if rc not in seen:
                seen.add(rc); uniq.append(rc)
        interactive = []
        for (r, c) in uniq:
            f = client.reset(gid, card_id); self._probe_calls += 1
            nf = client.action(gid, f.guid, 6, x=c, y=r); self._probe_calls += 1
            hud = self.hud.mask()
            self.hud.update(f.grid, nf.grid)
            if nf.game_over:
                continue
            changed = ((f.grid != nf.grid) & (~hud)).sum()
            if nf.levels_completed > 0 or changed > 0:
                interactive.append((r, c))
        return interactive[:24]

    def _sig(self, grid):
        return P.signature(grid, self.hud.mask())

    def _do(self, client, gid, guid, k: Key):
        if k[0] == 6:
            return client.action(gid, guid, 6, x=k[2], y=k[1])
        return client.action(gid, guid, k[0])

    # ---- best-first graph search ---- #
    def solve(self, client: ArcClient, game: dict, card_id: str,
              budget: int = 1500, max_seconds: float = 400.0) -> GameResult:
        gid = game["game_id"]; title = game.get("title", gid)
        t0 = time.perf_counter()
        fr = client.reset(gid, card_id)
        used = 0; deaths = 0; max_levels = 0; level_reached_at: Dict[int, int] = {}

        # click games: first map the genuinely interactive cells to focus the search
        if 6 in fr.available_actions and (time.perf_counter() - t0) < max_seconds:
            self._interactive = self._map_interactive(client, gid, card_id, fr.grid)
            used += self._probe_calls
            fr = client.reset(gid, card_id)

        root = self._sig(fr.grid)
        path_to: Dict[bytes, List[Key]] = {root: []}
        tried: Dict[bytes, Set[Key]] = defaultdict(set)
        visited: Set[bytes] = {root}
        open_nodes: List[bytes] = [root]
        self.visited = visited
        cur = root

        def navigate(target) -> Optional[object]:
            nonlocal used, cur, fr
            f = client.reset(gid, card_id); prev = f.grid
            for k in path_to[target]:
                f = self._do(client, gid, f.guid, k); used += 1
                self.hud.update(prev, f.grid); prev = f.grid
                if f.terminal:
                    return None
            fr = f; cur = self._sig(f.grid)
            return f

        while used < budget and (time.perf_counter() - t0) < max_seconds and open_nodes:
            open_nodes.sort(key=lambda s: len(path_to[s]))      # shallowest first (cheapest replay)
            node = open_nodes[0]
            if cur != node or fr.terminal:
                if navigate(node) is None or cur != node:
                    open_nodes.remove(node)                     # replay diverged / dead -> drop
                    continue
            keys = self._keys(fr)
            untried = [k for k in keys if k not in tried[node] and (node, k) not in self.fatal]
            if not untried:
                open_nodes.remove(node); continue
            k = untried[0]; tried[node].add(k)
            try:
                nf = self._do(client, gid, fr.guid, k); used += 1
            except Exception:
                break
            self.hud.update(fr.grid, nf.grid)
            coord = (k[1], k[2]) if k[0] == 6 else None
            if nf.game_over:
                deaths += 1; self.fatal.add((node, k))
                self.trace.append(Decision(used, k[0], coord, "search-safety",
                                           "untried action from shallowest open state",
                                           "GAME_OVER (marked fatal, never retried)"))
                fr = nf; cur = None                              # force re-navigate
                continue
            ns = self._sig(nf.grid)
            if nf.levels_completed > max_levels:
                for lvl in range(max_levels + 1, nf.levels_completed + 1):
                    level_reached_at[lvl] = used
                max_levels = nf.levels_completed
                if ns not in path_to:
                    path_to[ns] = path_to[node] + [k]
                if ns not in visited:
                    visited.add(ns); open_nodes.append(ns)
                self.trace.append(Decision(used, k[0], coord, "search-solve",
                                           "level-completing action found",
                                           f"LEVEL UP -> {nf.levels_completed}"))
                fr = nf; cur = ns
                continue
            fr = nf
            if ns == node:                                       # no-op
                cur = node; continue
            if ns not in visited:
                visited.add(ns); path_to[ns] = path_to[node] + [k]; open_nodes.append(ns)
                self.trace.append(Decision(used, k[0], coord, "search-descend",
                                           "new reachable state discovered",
                                           f"depth {len(path_to[ns])}, states {len(visited)}"))
            cur = ns

        return GameResult(
            game_id=gid, title=title, agent=self.name, win=fr.won,
            max_levels=max_levels, win_levels=int(fr.win_levels or game.get("win_levels", 0)),
            actions_used=used, game_overs=deaths, distinct_states=len(visited),
            baseline_actions=game.get("baseline_actions", []),
            wall_seconds=round(time.perf_counter() - t0, 1),
            level_reached_at=level_reached_at, model_summary=self.model_summary(),
        )
