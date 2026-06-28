"""LUCID: a Legible, Uncertainty-aware, Curiosity-driven, Interpretable,
Defensive agent for ARC-AGI-3.

The policy is a transparent cascade, evaluated top to bottom each step:

  1. SAFETY SHIELD : never repeat an action that, from a state like this one,
     led to GAME_OVER; deprioritise globally fatal actions.  (the 'Defensive' D)
  2. EXPLOIT       : if this exact state previously yielded a level-up under
     some action, repeat it.
  3. GOAL-SEEK     : if a controllable object and its movement model are known
     and a salient candidate goal exists, take the action that most reduces the
     distance to the goal (how a human plays 'move me to the thing').
  4. CURIOSITY     : otherwise act to reach the least-visited predicted next
     state (count-based novelty), trying untried actions optimistically first.

Every decision records a human-readable reason, the rule that fired, and the
observed effect, so the whole trajectory is auditable (the 'Legible' L).  Nothing
calls a hosted model; the agent is self-contained and runs on CPU.
"""

from __future__ import annotations

import random
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import perception as P
from .client import ArcClient, Frame


def bfs_first_action(start: Tuple[int, int], goal: Tuple[int, int],
                     moves: Dict[int, Tuple[int, int]], obstacles: set,
                     tol: int = 0, bound: int = 64, max_nodes: int = 4000
                     ) -> Optional[int]:
    """Shortest action path from ``start`` cell to within ``tol`` of ``goal`` over a
    learned movement model (action -> (drow, dcol)), avoiding known-obstacle cells.
    Returns the FIRST action of the path (the plan is recomputed every step against
    the real observed state), or None if unreachable.  Fully interpretable: a plain
    BFS over the agent's own learned dynamics."""
    if not moves:
        return None
    gy, gx = goal
    q = deque([start])
    first: Dict[Tuple[int, int], Optional[int]] = {start: None}
    seen = 0
    while q and seen < max_nodes:
        cur = q.popleft()
        seen += 1
        if abs(cur[0] - gy) + abs(cur[1] - gx) <= tol:
            # walk back to the first action
            node, act = cur, first[cur]
            if act is None:
                return None
            return act
        for a, (dy, dx) in moves.items():
            nxt = (cur[0] + dy, cur[1] + dx)
            if not (0 <= nxt[0] < bound and 0 <= nxt[1] < bound):
                continue
            if nxt in obstacles or nxt in first:
                continue
            first[nxt] = first[cur] if first[cur] is not None else a
            q.append(nxt)
    return None


@dataclass
class Decision:
    step: int
    action: int
    coord: Optional[Tuple[int, int]]
    rule: str                     # which policy stage fired
    reason: str                   # human-readable justification
    effect: str = ""              # observed effect (filled after stepping)


class Memory:
    """All interpretable state the agent accumulates within one game session."""

    def __init__(self):
        self.hud = P.HudTracker()
        self.visits: Dict[bytes, int] = defaultdict(int)
        # (signature, action) -> resulting signature (latest observed transition)
        self.trans: Dict[Tuple[bytes, int], bytes] = {}
        # per-action meaningful-change tally and displacement votes
        self.act_change: Dict[int, int] = defaultdict(int)
        self.act_tries: Dict[int, int] = defaultdict(int)
        self.act_disp: Dict[int, Dict[Tuple[int, int], int]] = defaultdict(lambda: defaultdict(int))
        # safety: (signature, action) seen to cause GAME_OVER, and global fatal tally
        self.fatal_sa: set = set()
        self.act_fatal: Dict[int, int] = defaultdict(int)
        # level-up memory: signature_before -> action that leveled up
        self.levelup_sa: Dict[bytes, int] = {}
        # click memory: cell -> (#clicks, #meaningful changes)
        self.click_hot: Dict[Tuple[int, int], List[int]] = defaultdict(lambda: [0, 0])
        self.fatal_clicks: set = set()       # click cells that caused GAME_OVER
        # learned spatial model for planning (movement games)
        self.obstacles: set = set()          # cells that block the controllable object
        self.cell_visits: Dict[Tuple[int, int], int] = defaultdict(int)
        self.ctrl_color: Optional[int] = None  # learned colour of the avatar (it moves)
        self.last_action: Optional[int] = None
        self.last_ctrl: Optional[Tuple[int, int]] = None

    def displacement(self, action: int) -> Optional[Tuple[int, int]]:
        votes = self.act_disp.get(action)
        if not votes:
            return None
        return max(votes.items(), key=lambda kv: kv[1])[0]


class LucidAgent:
    def __init__(self, seed: int = 0, risk_averse: bool = True):
        self.rng = random.Random(seed)
        self.risk_averse = risk_averse
        self.reset_memory()

    def reset_memory(self):
        self.mem = Memory()
        self.trace: List[Decision] = []
        self._prev_grid: Optional[np.ndarray] = None
        self._prev_sig: Optional[bytes] = None
        self._prev_levels = 0
        self._since_progress = 0

    # ---- candidate goal & controllable object (interpretable) ---- #
    def _controllable(self, grid: np.ndarray, hud: np.ndarray) -> Optional[P.Obj]:
        """The controllable object (avatar).  If the colour that *moves* in response
        to actions has been learned, return that object (nearest to where the avatar
        last was, for continuity); otherwise fall back to a small object."""
        objs = P.objects(grid, min_size=1)
        if not objs:
            return None
        if self.mem.ctrl_color is not None:
            same = [o for o in objs if o.color == self.mem.ctrl_color]
            if same:
                if self.mem.last_ctrl is not None:
                    ly, lx = self.mem.last_ctrl
                    return min(same, key=lambda o: abs(o.centroid[0] - ly) + abs(o.centroid[1] - lx))
                return min(same, key=lambda o: o.size)
        mobile = [o for o in objs if o.size <= max(8, grid.size // 64)]
        return (mobile or objs)[0]

    def _goal_candidates(self, grid: np.ndarray, ctrl: Optional[P.Obj]) -> List[P.Obj]:
        """Salient other-coloured objects, nearest first (candidate win targets)."""
        objs = P.objects(grid, min_size=1)
        if not objs or ctrl is None:
            return []
        cy, cx = ctrl.centroid
        cands = [o for o in objs if o.color != ctrl.color and o.size <= ctrl.size * 6 + 6]
        cands.sort(key=lambda o: abs(o.centroid[0] - cy) + abs(o.centroid[1] - cx))
        # rotate which goal is pursued when progress stalls (goal cycling)
        if cands:
            k = (self._since_progress // 15) % len(cands)
            cands = cands[k:] + cands[:k]
        return cands

    def _explore_to_frontier(self, start, moves) -> Optional[int]:
        """BFS over learned dynamics to the nearest least-visited reachable cell."""
        from collections import deque
        q = deque([start]); first = {start: None}; best = None; bestv = None
        nodes = 0
        while q and nodes < 3000:
            cur = q.popleft(); nodes += 1
            v = self.mem.cell_visits.get(cur, 0)
            if cur != start and (bestv is None or v < bestv):
                bestv, best = v, cur
                if v == 0:
                    break
            for a, (dy, dx) in moves.items():
                nxt = (cur[0] + dy, cur[1] + dx)
                if 0 <= nxt[0] < 64 and 0 <= nxt[1] < 64 and nxt not in self.mem.obstacles and nxt not in first:
                    first[nxt] = first[cur] if first[cur] is not None else a
                    q.append(nxt)
        return first.get(best) if best is not None else None

    # ---- click-target proposal (for ACTION6 games) ---- #
    def _click_candidates(self, grid: np.ndarray, hud: np.ndarray, k: int = 24) -> List[Tuple[int, int]]:
        cands: List[Tuple[int, int]] = []
        for o in P.objects(grid, min_size=1)[:24]:
            cands.append((int(round(o.centroid[0])), int(round(o.centroid[1]))))
            r0, c0, r1, c1 = o.bbox
            cands += [(r0, c0), (r1, c1), (r0, c1), (r1, c0)]
        # known hot cells
        cands += [cell for cell, (n, h) in self.mem.click_hot.items() if h > 0]
        # coarse lattice for coverage
        for r in range(4, 64, 12):
            for c in range(4, 64, 12):
                cands.append((r, c))
        # dedup, clip
        seen, out = set(), []
        for (r, c) in cands:
            r, c = int(np.clip(r, 0, 63)), int(np.clip(c, 0, 63))
            if hud[r, c] or (r, c) in seen or (r, c) in self.mem.fatal_clicks:
                continue
            seen.add((r, c)); out.append((r, c))
        self.rng.shuffle(out)
        # prioritise hot, then least-clicked
        out.sort(key=lambda rc: (-self.mem.click_hot[rc][1], self.mem.click_hot[rc][0]))
        return out[:k]

    # ---- the policy ---- #
    def act(self, frame: Frame, step: int) -> Decision:
        grid = frame.grid
        hud = self.mem.hud.mask()
        sig = P.signature(grid, hud)
        avail = [a for a in frame.available_actions if a != 7]  # keep undo as escape only
        if not avail:
            avail = frame.available_actions or [1]

        # 2) EXPLOIT a known level-up
        if sig in self.mem.levelup_sa and self.mem.levelup_sa[sig] in avail:
            a = self.mem.levelup_sa[sig]
            return self._mk(step, a, grid, hud, "exploit",
                            f"state previously leveled up via ACTION{a}")

        # 1) SAFETY: candidate actions minus those known fatal from this state
        safe = [a for a in avail if (sig, a) not in self.mem.fatal_sa]
        if not safe:
            safe = avail  # all look fatal; the least-fatal is still tried below

        is_click = (avail == [6]) or (6 in avail and len(avail) == 1)

        if is_click:
            return self._click(step, grid, hud, sig)

        # 3) GOAL-SEEK (movement games): plan over the learned dynamics with BFS
        ctrl = self._controllable(grid, hud)
        known_moves = {a: self.mem.displacement(a) for a in safe if a != 6}
        known_moves = {a: d for a, d in known_moves.items() if d is not None}
        if ctrl is not None and len(known_moves) >= 2:
            cy, cx = int(round(ctrl.centroid[0])), int(round(ctrl.centroid[1]))
            self.mem.last_ctrl = (cy, cx)
            tol = max(abs(d[0]) + abs(d[1]) for d in known_moves.values())  # move granularity
            # candidate goals: salient other-coloured objects (cycled when stalled)
            goals = self._goal_candidates(grid, ctrl)
            for goal in goals:
                gy, gx = int(round(goal.centroid[0])), int(round(goal.centroid[1]))
                a = bfs_first_action((cy, cx), (gy, gx), known_moves, self.mem.obstacles, tol=tol)
                if a is not None and a in safe:
                    return self._mk(step, a, grid, hud, "goal-seek",
                                    f"BFS plan: move ctrl(color {ctrl.color}) toward "
                                    f"goal(color {goal.color}) @({gy},{gx}); ACTION{a} "
                                    f"disp={known_moves[a]}")
            # no goal reachable/untried -> BFS toward the nearest least-visited frontier
            a = self._explore_to_frontier((cy, cx), known_moves)
            if a is not None and a in safe:
                return self._mk(step, a, grid, hud, "frontier-explore",
                                f"BFS toward nearest novel reachable cell; ACTION{a}")

        # 4) CURIOSITY: prefer untried actions, else least-visited predicted next state
        untried = [a for a in safe if self.mem.act_tries[a] < 2]
        if untried:
            a = self.rng.choice(untried)
            return self._mk(step, a, grid, hud, "curiosity",
                            f"ACTION{a} under-tried ({self.mem.act_tries[a]}x); learn its effect")

        def score(a):
            pred = self.mem.trans.get((sig, a))
            nov = self.mem.visits.get(pred, 0) if pred is not None else -1  # unknown=optimistic
            fatal_pen = 3.0 * self.mem.act_fatal[a] if self.risk_averse else 0.0
            change_bonus = -0.5 * (self.mem.act_change[a] / max(1, self.mem.act_tries[a]))
            return nov + fatal_pen + change_bonus
        a = min(safe, key=score)
        return self._mk(step, a, grid, hud, "curiosity",
                        f"ACTION{a} leads to least-visited predicted state (novelty)")

    def _click(self, step, grid, hud, sig) -> Decision:
        cands = self._click_candidates(grid, hud)
        if not cands:
            r, c = self.rng.randint(0, 63), self.rng.randint(0, 63)
        else:
            r, c = cands[0]
        return self._mk(step, 6, grid, hud, "curiosity-click",
                        f"click ({r},{c}) at object/hot/lattice cell to find interactive elements",
                        coord=(r, c))

    def _mk(self, step, action, grid, hud, rule, reason, coord=None) -> Decision:
        if action == 6 and coord is None:
            coord = (32, 32)
        return Decision(step=step, action=action, coord=coord, rule=rule, reason=reason)

    # ---- learning from the result of an action ---- #
    def observe(self, dec: Decision, before: Frame, after: Frame) -> None:
        hud = self.mem.hud.mask()
        self.mem.hud.update(before.grid, after.grid)
        sig_b = P.signature(before.grid, hud)
        sig_a = P.signature(after.grid, hud)
        a = dec.action
        self.mem.act_tries[a] += 1
        changed = int(((before.grid != after.grid) & (~hud)).sum())
        if changed > 0:
            self.mem.act_change[a] += 1
        self.mem.trans[(sig_b, a)] = sig_a
        self.mem.visits[sig_a] += 1
        disp = P.moved_object(before.grid, after.grid, hud)
        if disp is not None and a != 6:
            self.mem.act_disp[a][disp] += 1
            # learn the avatar's colour: the colour that appeared at the new position
            bgc = P.background_color(after.grid)
            appeared = (before.grid != after.grid) & (~hud) & (after.grid != bgc)
            if appeared.any():
                cols, cnts = np.unique(after.grid[appeared], return_counts=True)
                self.mem.ctrl_color = int(cols[int(np.argmax(cnts))])
        # spatial learning for the planner: track ctrl cell visits + obstacles
        ctrl_b = self._controllable(before.grid, hud)
        if ctrl_b is not None:
            cb = (int(round(ctrl_b.centroid[0])), int(round(ctrl_b.centroid[1])))
            self.mem.cell_visits[cb] += 1
            known = self.mem.displacement(a)
            if known is not None and disp is None:
                # a known-mover that did not move -> the cell ahead is blocked
                self.mem.obstacles.add((cb[0] + known[0], cb[1] + known[1]))
        if dec.coord is not None:
            self.mem.click_hot[dec.coord][0] += 1
            if changed > 0:
                self.mem.click_hot[dec.coord][1] += 1
        # safety + reward
        if after.game_over:
            self.mem.fatal_sa.add((sig_b, a))
            self.mem.act_fatal[a] += 1
            if dec.coord is not None:
                self.mem.fatal_clicks.add(dec.coord)
            dec.effect = "GAME_OVER (recorded as unsafe; will avoid)"
        elif after.levels_completed > before.levels_completed:
            self.mem.levelup_sa[sig_b] = a
            self._since_progress = 0
            self.mem.obstacles.clear()      # new level -> new layout
            dec.effect = f"LEVEL UP -> {after.levels_completed} (recorded as key move)"
        else:
            self._since_progress += 1
            dec.effect = f"changed {changed} cells" + (" (no-op)" if changed == 0 else "")
        self.trace.append(dec)

    # ---- interpretable summaries ---- #
    def model_summary(self) -> dict:
        return {
            "action_effects": {
                f"ACTION{a}": {
                    "tries": self.mem.act_tries[a],
                    "change_rate": round(self.mem.act_change[a] / max(1, self.mem.act_tries[a]), 3),
                    "displacement": self.mem.displacement(a),
                    "game_overs": self.mem.act_fatal[a],
                } for a in sorted(self.mem.act_tries)
            },
            "distinct_states_seen": len(self.mem.visits),
            "fatal_state_actions": len(self.mem.fatal_sa),
            "levelup_keys": len(self.mem.levelup_sa),
        }
