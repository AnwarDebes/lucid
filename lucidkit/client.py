"""A robust client for the ARC-AGI-3 REST API (https://three.arcprize.org).

The API (OpenAPI ``arc3v1``) authenticates with an ``X-API-Key`` header and uses
AWS load-balancer session-affinity cookies that must be replayed on every
request; :class:`requests.Session` handles the cookie jar.  Endpoints:

    GET  /api/games                         -> [{game_id, title, tags, baseline_actions}]
    POST /api/scorecard/open                -> {card_id}
    POST /api/scorecard/close   {card_id}   -> aggregate stats
    GET  /api/scorecard/{card_id}[/{game}]  -> aggregate stats
    POST /api/cmd/RESET   {game_id, card_id, guid?}        -> Frame
    POST /api/cmd/ACTION1..5 {game_id, guid, reasoning?}   -> Frame
    POST /api/cmd/ACTION6 {game_id, guid, x, y, reasoning?}-> Frame
    POST /api/cmd/ACTION7 {game_id, guid, reasoning?}      -> Frame  (undo)

A Frame carries a 64x64 integer grid (colours 0-15), the game ``state``
(NOT_STARTED / NOT_FINISHED / WIN / GAME_OVER), ``levels_completed``,
``win_levels`` and the ``available_actions``.  The action response may return a
*stack* of grids (intermediate animation frames); the final grid is exposed as the
current observation and the stack is kept.

The API key is never stored in code: it is read from ``ARC_API_KEY`` (or a local,
git-ignored ``.env``).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import requests

BASE = "https://three.arcprize.org"
RESET = "RESET"


def load_api_key() -> str:
    key = os.environ.get("ARC_API_KEY")
    if key:
        return key.strip()
    # fall back to a local .env (never committed)
    for path in (".env", os.path.join(os.path.dirname(__file__), "..", ".env")):
        if os.path.exists(path):
            for line in open(path):
                if line.strip().startswith("ARC_API_KEY"):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("Set ARC_API_KEY (env var or .env) to your ARC-AGI-3 key.")


@dataclass
class Frame:
    game_id: str
    guid: str
    grid: np.ndarray                 # (64, 64) int8: the CURRENT (final) grid
    stack: np.ndarray                # (T, 64, 64): all returned grids this step
    state: str                       # NOT_STARTED | NOT_FINISHED | WIN | GAME_OVER
    levels_completed: int
    win_levels: int
    available_actions: List[int]
    action_input: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    @property
    def won(self) -> bool:
        return self.state == "WIN"

    @property
    def game_over(self) -> bool:
        return self.state == "GAME_OVER"

    @property
    def terminal(self) -> bool:
        return self.state in ("WIN", "GAME_OVER")

    @staticmethod
    def parse(d: dict) -> "Frame":
        arr = np.asarray(d.get("frame", []), dtype=np.int16)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.ndim != 3:
            arr = arr.reshape(-1, arr.shape[-2], arr.shape[-1]) if arr.size else np.zeros((1, 64, 64), np.int16)
        return Frame(
            game_id=d.get("game_id", ""),
            guid=d.get("guid", ""),
            grid=arr[-1].astype(np.int16),
            stack=arr.astype(np.int16),
            state=d.get("state", "NOT_STARTED"),
            levels_completed=int(d.get("levels_completed", 0)),
            win_levels=int(d.get("win_levels", 0)),
            available_actions=list(d.get("available_actions", [])),
            action_input=d.get("action_input", {}) or {},
            raw={k: v for k, v in d.items() if k != "frame"},
        )


class ArcClient:
    def __init__(self, api_key: Optional[str] = None, base: str = BASE,
                 timeout: float = 60.0, max_retries: int = 5):
        self.base = base
        self.timeout = timeout
        self.max_retries = max_retries
        self.s = requests.Session()
        self.s.headers.update({
            "X-API-Key": api_key or load_api_key(),
            "Accept": "application/json",
            "Content-Type": "application/json",
        })
        self.n_calls = 0

    # ---- low-level with retry/backoff ---- #
    def _req(self, method: str, path: str, retry_400: bool = False, **kw) -> requests.Response:
        url = f"{self.base}{path}"
        kw.setdefault("timeout", self.timeout)
        retry_codes = {429, 500, 502, 503, 504}
        if retry_400:
            retry_codes.add(400)   # transient "too many active games" on RESET
        last = None
        for attempt in range(self.max_retries):
            try:
                r = self.s.request(method, url, **kw)
                self.n_calls += 1
                if r.status_code in retry_codes:
                    wait = min(2.0 ** attempt, 20.0)
                    ra = r.headers.get("Retry-After")
                    if ra:
                        try:
                            wait = float(ra)
                        except ValueError:
                            pass
                    time.sleep(wait)
                    last = r
                    continue
                return r
            except requests.RequestException as e:
                last = e
                time.sleep(min(2.0 ** attempt, 20.0))
        if isinstance(last, requests.Response):
            return last
        raise RuntimeError(f"request failed after {self.max_retries} retries: {last}")

    def _json(self, r: requests.Response) -> dict:
        r.raise_for_status()
        return r.json()

    # ---- API surface ---- #
    def list_games(self) -> List[dict]:
        return self._json(self._req("GET", "/api/games"))

    def open_scorecard(self, tags: Optional[List[str]] = None,
                       source_url: Optional[str] = None, opaque: Optional[dict] = None) -> str:
        body = {}
        if tags:
            body["tags"] = tags
        if source_url:
            body["source_url"] = source_url
        if opaque:
            body["opaque"] = opaque
        return self._json(self._req("POST", "/api/scorecard/open", json=body))["card_id"]

    def close_scorecard(self, card_id: str) -> dict:
        return self._json(self._req("POST", "/api/scorecard/close", json={"card_id": card_id}))

    def get_scorecard(self, card_id: str, game_id: Optional[str] = None) -> dict:
        path = f"/api/scorecard/{card_id}" + (f"/{game_id}" if game_id else "")
        return self._json(self._req("GET", path))

    def reset(self, game_id: str, card_id: str, guid: Optional[str] = None) -> Frame:
        body = {"game_id": game_id, "card_id": card_id}
        if guid:
            body["guid"] = guid
        return Frame.parse(self._json(self._req("POST", "/api/cmd/RESET", json=body, retry_400=True)))

    def action(self, game_id: str, guid: str, action_id: int,
               x: Optional[int] = None, y: Optional[int] = None,
               reasoning: Optional[dict] = None) -> Frame:
        body = {"game_id": game_id, "guid": guid}
        if action_id == 6:
            body["x"] = int(x if x is not None else 0)
            body["y"] = int(y if y is not None else 0)
        if reasoning is not None:
            body["reasoning"] = reasoning
        return Frame.parse(self._json(self._req("POST", f"/api/cmd/ACTION{action_id}", json=body)))
