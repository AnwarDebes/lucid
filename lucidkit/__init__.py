"""LUCID: a Legible, Uncertainty-aware, Curiosity-driven, Interpretable,
Defensive agent for ARC-AGI-3.

Self-contained (no hosted LLM), CPU-only, white-box: object-centric perception,
an interpretable learned dynamics model, count-based curiosity, goal-seeking, and
a safety shield that avoids GAME_OVER, with a full, auditable decision trace.
"""

from .client import ArcClient, Frame, load_api_key
from .agent import LucidAgent, Decision, Memory
from .baselines import RandomAgent
from .runner import run_game, GameResult
from . import perception

__version__ = "1.0.0"
__author__ = "Anwar Debes"

__all__ = ["ArcClient", "Frame", "load_api_key", "LucidAgent", "Decision",
           "Memory", "RandomAgent", "run_game", "GameResult", "perception"]
