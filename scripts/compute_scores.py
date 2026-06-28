"""Compute ARC-AGI-3 RHAE (Relative Human Action Efficiency) scores from a run.

RHAE (ARC Prize methodology):
    level_score      = min(1.0, human_actions / ai_actions) ** 2     (0 if not completed)
    environment_score = sum_l ( l * level_score_l ) / sum_l ( l )    over levels 1..win_levels
    total_score       = mean over all games of environment_score

Each game's ``baseline_actions`` are used as the per-level human counts (these are
the human baselines the API exposes), and the agent's *cumulative* actions to first
reach each level as ``ai_actions`` (conservative: it charges all exploration,
including failed attempts, to the level, which can only *lower* the score).

This is RHAE on the 25 PUBLIC games, which is what an external developer can
measure; it is NOT the official semi-private/private leaderboard.
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "..", "results")


def env_score(baseline_actions, win_levels, level_reached_at):
    """Weighted RHAE for one game; returns (score, per_level list)."""
    lr = {int(k): v for k, v in level_reached_at.items()}
    per = []
    num = den = 0.0
    prev_at = 0
    for lvl in range(1, int(win_levels) + 1):
        w = lvl
        den += w
        h = baseline_actions[lvl - 1] if lvl - 1 < len(baseline_actions) else None
        if lvl in lr and h:
            ai = max(1, lr[lvl] - prev_at)
            s = min(1.0, h / ai) ** 2
            prev_at = lr[lvl]
        else:
            ai, s = None, 0.0
        num += w * s
        per.append({"level": lvl, "human": h, "ai_actions": ai, "score": round(s, 4)})
    return (num / den if den else 0.0), per


def score_run(path):
    data = json.load(open(path))
    games = data["per_game"]
    rows = []
    for g in games:
        if "error" in g:
            rows.append({"title": g.get("title"), "env_score": 0.0, "max_levels": 0,
                         "win_levels": g.get("win_levels", 0), "error": g["error"]})
            continue
        es, per = env_score(g.get("baseline_actions", []), g.get("win_levels", 0),
                            g.get("level_reached_at", {}))
        rows.append({"title": g.get("title"), "game_id": g.get("game_id"),
                     "env_score": round(es, 4),
                     "server_score": g.get("server_score"),
                     "max_levels": g.get("max_levels", 0),
                     "win_levels": g.get("win_levels", 0),
                     "actions_used": g.get("actions_used"),
                     "game_overs": g.get("game_overs"),
                     "per_level": per})
    total = sum(r["env_score"] for r in rows) / max(1, len(rows))
    # NOTE: the server 'score' field is ALREADY a percentage (e.g. VC33 = 0.893
    # means 0.893%, since its level-1 score is 25.0% weighted by 1/28). So the
    # benchmark total is the plain mean of the per-game server scores, so do NOT
    # multiply by 100 again.
    srv = [r["server_score"] for r in rows if r.get("server_score") is not None]
    server_mean_pct = (sum(srv) / len(srv)) if srv else 0.0
    return {
        "agent": data.get("agent"),
        "n_games": len(rows),
        "total_RHAE_public": round(total, 4),
        "total_RHAE_public_pct": round(100 * total, 2),
        "server_score_mean_pct": round(server_mean_pct, 4),
        "games_with_any_level": sum(1 for r in rows if r["max_levels"] > 0),
        "total_levels_completed": sum(r["max_levels"] for r in rows),
        "games_won": sum(1 for r in rows if r["max_levels"] >= r["win_levels"] and r["win_levels"] > 0),
        "total_game_overs": sum((r.get("game_overs") or 0) for r in rows),
        "per_game": sorted(rows, key=lambda r: -(r.get("server_score") or r["env_score"])),
    }


def main():
    out = {}
    for agent in ("lucid", "random"):
        p = os.path.join(RESULTS, f"run_{agent}.json")
        if os.path.exists(p):
            out[agent] = score_run(p)
    with open(os.path.join(RESULTS, "scores.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("ARC-AGI-3 on the PUBLIC games (real, measured):\n")
    print(f"  {'agent':8} {'server%':>8} {'myRHAE%':>8} {'levels':>7} {'games>0':>8} {'won':>4} {'deaths':>7} {'n':>3}")
    for agent, s in out.items():
        print(f"  {agent:8} {s.get('server_score_mean_pct',0):>8} {s['total_RHAE_public_pct']:>8} "
              f"{s['total_levels_completed']:>7} {s['games_with_any_level']:>8} "
              f"{s['games_won']:>4} {s['total_game_overs']:>7} {s['n_games']:>3}")
    print("\n  frontier LLMs (ARC-AGI-3 report, semi-private): all < 1% "
          "(Gemini 3.1 Pro 0.37, GPT-5.4 0.26, Opus 4.6 0.25, Grok-4 0.00)")
    if "lucid" in out:
        top = out["lucid"]["per_game"][:8]
        print("\n  top LUCID games:")
        for r in top:
            if r["env_score"] > 0:
                print(f"    {r['title']:8} RHAE={100*r['env_score']:.1f}%  "
                      f"levels {r['max_levels']}/{r['win_levels']}")


if __name__ == "__main__":
    main()
