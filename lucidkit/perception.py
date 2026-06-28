"""Object-centric, interpretable perception of a 64x64 ARC-AGI-3 frame.

Everything here is white-box: connected-component objects, an online estimate of
which cells are HUD (a step counter that ticks every action and must be ignored),
and a compact, hashable *state signature* used for novelty counting.  Nothing is
learned by gradient descent; an auditor can read every rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

BG = 0  # background colour (the modal colour, usually 0)


@dataclass
class Obj:
    color: int
    cells: np.ndarray          # (n, 2) array of (row, col)
    size: int
    centroid: Tuple[float, float]
    bbox: Tuple[int, int, int, int]   # rmin, cmin, rmax, cmax


def background_color(grid: np.ndarray) -> int:
    vals, counts = np.unique(grid, return_counts=True)
    return int(vals[int(np.argmax(counts))])


def _components(mask: np.ndarray) -> List[np.ndarray]:
    """4-connected components of a boolean mask, returned as arrays of (r,c)."""
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    for r in range(H):
        for c in range(W):
            if mask[r, c] and not seen[r, c]:
                stack = [(r, c)]
                seen[r, c] = True
                comp = []
                while stack:
                    y, x = stack.pop()
                    comp.append((y, x))
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
                out.append(np.array(comp))
    return out


def objects(grid: np.ndarray, bg: Optional[int] = None,
            min_size: int = 1, max_objs: int = 64) -> List[Obj]:
    """Connected components per non-background colour (interpretable 'objects')."""
    if bg is None:
        bg = background_color(grid)
    objs: List[Obj] = []
    for color in np.unique(grid):
        if int(color) == bg:
            continue
        for comp in _components(grid == color):
            if len(comp) < min_size:
                continue
            rs, cs = comp[:, 0], comp[:, 1]
            objs.append(Obj(color=int(color), cells=comp, size=len(comp),
                            centroid=(float(rs.mean()), float(cs.mean())),
                            bbox=(int(rs.min()), int(cs.min()), int(rs.max()), int(cs.max()))))
    objs.sort(key=lambda o: -o.size)
    return objs[:max_objs]


class HudTracker:
    """Online estimate of HUD cells (a step counter / chrome), masked from the
    state signature.  Two mechanisms, because ARC-AGI-3 counters vary:

      * a thin **border band** (default 2 cells) is always masked, because the
        action counter is rendered on an edge and typically *marches* across border
        cells, so any single cell's change-rate is low and frequency alone misses
        it; masking the band is robust to a marching counter on any edge;
      * additionally, any cell (anywhere) that changes on nearly every step is
        masked, to catch a static-position counter.
    """

    def __init__(self, shape=(64, 64), rate_thresh: float = 0.8,
                 border: int = 2, warmup: int = 8):
        self.change_count = np.zeros(shape, dtype=np.int32)
        self.steps = 0
        self.rate_thresh = rate_thresh
        self.border = border
        self.warmup = warmup
        self._frozen: "np.ndarray | None" = None

    def update(self, prev: np.ndarray, cur: np.ndarray) -> None:
        if prev is None:
            return
        self.change_count += (prev != cur).astype(np.int32)
        self.steps += 1

    def mask(self) -> np.ndarray:
        """The HUD mask is FROZEN after ``warmup`` steps and cached thereafter, so a
        state's signature is stable across the session, which is essential for
        replay-based graph search and for consistent novelty counting (an evolving
        mask would make the same state hash differently over time)."""
        if self._frozen is not None:
            return self._frozen
        m = np.zeros_like(self.change_count, dtype=bool)
        b = self.border
        m[:b, :] = m[-b:, :] = m[:, :b] = m[:, -b:] = True
        if self.steps >= self.warmup:
            m |= (self.change_count / max(1, self.steps)) > self.rate_thresh
            self._frozen = m            # freeze once warmed up
        return m


def signature(grid: np.ndarray, hud: np.ndarray, down: int = 1) -> bytes:
    """Compact, hashable state signature: the HUD-masked grid (exact by default, so
    a small object moving by one cell is a *distinct* state for novelty counting).
    ``down>1`` optionally block-downsamples by per-block mode."""
    g = grid.astype(np.int16).copy()
    g[hud] = -1
    if down <= 1:
        return g.tobytes()
    H, W = g.shape
    H2, W2 = H // down, W // down
    g = g[:H2 * down, :W2 * down].reshape(H2, down, W2, down).transpose(0, 2, 1, 3).reshape(H2, W2, -1)
    out = np.zeros((H2, W2), dtype=np.int16)
    for i in range(H2):
        for j in range(W2):
            vals, cnts = np.unique(g[i, j], return_counts=True)
            out[i, j] = vals[int(np.argmax(cnts))]
    return out.tobytes()


def moved_object(prev: np.ndarray, cur: np.ndarray, hud: np.ndarray
                 ) -> Optional[Tuple[int, int]]:
    """Estimate the displacement (drow, dcol) of the controllable object between
    two frames, by matching the largest changed region's centroid shift.  Returns
    None if no coherent movement (e.g. only the HUD changed)."""
    changed = (prev != cur) & (~hud)
    if changed.sum() == 0:
        return None
    # cells that turned non-bg in cur (object's new position) vs lost in prev
    bg = background_color(cur)
    appeared = changed & (cur != bg)
    vanished = changed & (prev != bg)
    if appeared.sum() == 0 or vanished.sum() == 0:
        return None
    ay, ax = np.where(appeared)
    vy, vx = np.where(vanished)
    d = (int(round(ay.mean() - vy.mean())), int(round(ax.mean() - vx.mean())))
    if d == (0, 0):
        return None
    return d
