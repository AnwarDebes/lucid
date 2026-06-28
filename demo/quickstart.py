"""LUCID in ~1 minute: play one ARC-AGI-3 game and print the interpretable
decision trace + the learned world model.

    ARC_API_KEY=...  python demo/quickstart.py [GAME_TITLE]
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lucidkit import ArcClient, LucidAgent, run_game

c = ArcClient()
games = c.list_games()
title = sys.argv[1] if len(sys.argv) > 1 else games[0]["title"]
game = next((g for g in games if g["title"] == title), games[0])

card = c.open_scorecard(tags=["demo"])
agent = LucidAgent(seed=0)
res = run_game(c, agent, game, card, budget=120, max_seconds=90)
c.close_scorecard(card)

print(f"\n=== {res.title} ({res.game_id}) ===")
print(f"win={res.win}  levels={res.max_levels}/{res.win_levels}  "
      f"actions={res.actions_used}  deaths(GAME_OVER)={res.game_overs}")
print("\nLearned world model (interpretable):")
for a, e in res.model_summary.get("action_effects", {}).items():
    print(f"  {a}: change_rate={e['change_rate']}  displacement={e['displacement']}  "
          f"game_overs={e['game_overs']}")
print(f"  distinct states explored: {res.model_summary.get('distinct_states_seen')}")

print("\nDecision trace (first 12 steps, every move is justified):")
for d in agent.trace[:12]:
    coord = f" @{d.coord}" if d.coord else ""
    print(f"  step {d.step:>3} | ACTION{d.action}{coord} | [{d.rule}] {d.reason[:64]} -> {d.effect}")
