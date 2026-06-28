"""Run an agent on ALL public ARC-AGI-3 games via the live API and record REAL,
measured results.  Per-game results, the interpretable model summaries, and a
sample of decision traces are written to results/.

Usage:
    python experiments/run_all.py --agent lucid  --budget 600 --workers 5
    python experiments/run_all.py --agent random --budget 600 --workers 5

No values are fabricated: every number comes from the server's scorecard / frames.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lucidkit import ArcClient, LucidAgent, RandomAgent, run_game
from lucidkit.search import GraphSearchAgent

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "..", "results")
TRACES = os.path.join(RESULTS, "traces")


def make_agent(kind: str, seed: int):
    if kind == "random":
        return RandomAgent(seed)
    if kind == "search":
        return GraphSearchAgent(seed)
    return LucidAgent(seed)


def play(kind, game, card_id, budget, max_seconds, save_trace):
    client = ArcClient()                      # own session/cookies per thread
    # open AND close a scorecard per game so each game's active session is
    # released afterwards; a shared card leaves all sessions open and trips the
    # per-key active-game cap (HTTP 400 on RESET).
    own_card = client.open_scorecard(tags=[f"lucid-{kind}-{game['game_id']}"],
                                     source_url="https://github.com/AnwarDebes/lucid")
    agent = make_agent(kind, seed=0)
    if hasattr(agent, "solve"):               # systematic search drives its own loop
        res = agent.solve(client, game, own_card, budget=budget, max_seconds=max_seconds)
    else:
        res = run_game(client, agent, game, own_card, budget=budget, max_seconds=max_seconds)
    d = res.to_dict()
    try:
        sc = client.close_scorecard(own_card)
        d["server_score"] = sc.get("score")          # the env score, in PERCENT
        envs = sc.get("environments") or []
        if envs:
            e0 = envs[0]
            d["level_scores"] = e0.get("level_scores")
            d["level_actions"] = e0.get("level_actions")
            d["level_baseline_actions"] = e0.get("level_baseline_actions")
            d["server_levels_completed"] = e0.get("levels_completed")
    except Exception:
        d["server_score"] = None
    d["api_calls"] = client.n_calls
    if save_trace and hasattr(agent, "trace"):
        os.makedirs(TRACES, exist_ok=True)
        with open(os.path.join(TRACES, f"{kind}_{game['game_id']}.jsonl"), "w") as f:
            for dec in agent.trace:
                f.write(json.dumps({"step": dec.step, "action": dec.action,
                    "coord": dec.coord, "rule": dec.rule, "reason": dec.reason,
                    "effect": dec.effect}) + "\n")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["lucid", "random", "search"], default="lucid")
    ap.add_argument("--budget", type=int, default=600)
    ap.add_argument("--max-seconds", type=float, default=240.0)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="only first N games (0=all)")
    ap.add_argument("--save-traces", action="store_true", default=True)
    args = ap.parse_args()

    boot = ArcClient()
    games = boot.list_games()
    if args.limit:
        games = games[:args.limit]
    only = set((os.environ.get("ONLY_GAMES") or "").split(",")) - {""}
    if only:
        games = [g for g in games if g["title"] in only or g["game_id"] in only]
    print(f"agent={args.agent} games={len(games)} budget={args.budget} workers={args.workers}")

    os.makedirs(RESULTS, exist_ok=True)
    incr_path = os.path.join(RESULTS, f"run_{args.agent}.jsonl")
    incr = open(incr_path, "a" if only else "w")   # append when topping up specific games
    t0 = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(play, args.agent, g, None, args.budget,
                          args.max_seconds, args.save_traces): g for g in games}
        for fut in as_completed(futs):
            g = futs[fut]
            try:
                d = fut.result()
            except Exception as e:
                d = {"game_id": g["game_id"], "title": g.get("title"), "error": str(e)}
            results.append(d)
            incr.write(json.dumps(d) + "\n"); incr.flush()
            tag = "WIN" if d.get("win") else f"L{d.get('max_levels','?')}/{d.get('win_levels','?')}"
            print(f"  done {d.get('title'):>8}  {tag:>8}  acts={d.get('actions_used')} "
                  f"deaths={d.get('game_overs')} server={d.get('server_score')} {d.get('wall_seconds')}s")

    results.sort(key=lambda d: d.get("title", ""))
    wins = sum(1 for d in results if d.get("win"))
    any_level = sum(1 for d in results if (d.get("max_levels") or 0) > 0)
    total_levels = sum(d.get("max_levels", 0) or 0 for d in results)
    deaths = sum(d.get("game_overs", 0) or 0 for d in results)
    out = {
        "agent": args.agent, "budget": args.budget,
        "n_games": len(games), "wins": wins, "games_with_progress": any_level,
        "total_levels_completed": total_levels, "total_game_overs": deaths,
        "server_score_mean": round(sum((d.get("server_score") or 0) for d in results) / max(1, len(results)), 4),
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "per_game": results,
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"run_{args.agent}.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n{args.agent}: wins={wins}/{len(games)}  games_with_progress={any_level}  "
          f"total_levels={total_levels}  deaths={deaths}  ({out['wall_seconds']}s)")
    print("server scorecard:", out["scorecard"])


if __name__ == "__main__":
    main()
