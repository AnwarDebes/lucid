"""Build paper figures from the REAL run results (results/*.json).

Run after experiments/run_all.py (lucid + random) and scripts/compute_scores.py.
Writes paper/figures/*.{pdf,png}.  Pure matplotlib.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "..", "results")
FIGS = os.path.join(HERE, "..", "paper", "figures")
TEAL, CORAL, SLATE, AMBER = "#0d9488", "#ef4444", "#334155", "#d97706"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight"})


def load(name):
    p = os.path.join(RESULTS, name)
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, name + ".pdf"))
    fig.savefig(os.path.join(FIGS, name + ".png"), dpi=150)
    plt.close(fig)


def fig_rhae(scores):
    s = scores["lucid"]
    def sv(r):  # server score is already a percentage
        return r.get("server_score") or 0.0
    rows = [r for r in s["per_game"] if sv(r) > 0]
    rows.sort(key=lambda r: -sv(r))
    if not rows:
        rows = s["per_game"][:10]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    names = [r["title"] for r in rows]
    vals = [sv(r) for r in rows]
    ax.bar(range(len(rows)), vals, color=TEAL, edgecolor="k", linewidth=0.4)
    ax.axhline(0.37, color=CORAL, ls="--", lw=1.2, label="best frontier LLM (Gemini 3.1 Pro, 0.37%)")
    ax.set_xticks(range(len(rows))); ax.set_xticklabels(names, rotation=45, fontsize=8, ha="right")
    ax.set_ylabel("per-game RHAE (%)")
    ax.set_title(f"LUCID completed levels (public-set total RHAE = {s.get('server_score_mean_pct',0)}%)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "rhae")


def fig_levels_safety(lucid, random_):
    # align by title
    L = {g["title"]: g for g in lucid["per_game"] if "title" in g}
    R = {g["title"]: g for g in (random_["per_game"] if random_ else [])}
    titles = sorted(L)
    lvl_l = [L[t].get("max_levels", 0) for t in titles]
    lvl_r = [R.get(t, {}).get("max_levels", 0) for t in titles]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    x = np.arange(len(titles)); w = 0.4
    ax1.bar(x - w/2, lvl_r, w, label="Random", color=AMBER, edgecolor="k", linewidth=0.3)
    ax1.bar(x + w/2, lvl_l, w, label="LUCID", color=TEAL, edgecolor="k", linewidth=0.3)
    ax1.set_xticks(x); ax1.set_xticklabels(titles, rotation=90, fontsize=6)
    ax1.set_ylabel("levels completed"); ax1.set_title("(a) levels completed per game")
    ax1.legend(frameon=False, fontsize=8)
    # safety: deaths
    d_l = [L[t].get("game_overs", 0) for t in titles]
    d_r = [R.get(t, {}).get("game_overs", 0) for t in titles]
    ax2.bar(x - w/2, d_r, w, label="Random", color=AMBER, edgecolor="k", linewidth=0.3)
    ax2.bar(x + w/2, d_l, w, label="LUCID (shielded)", color=TEAL, edgecolor="k", linewidth=0.3)
    ax2.set_xticks(x); ax2.set_xticklabels(titles, rotation=90, fontsize=6)
    ax2.set_ylabel("GAME_OVERs (deaths)"); ax2.set_title("(b) safety: fatal terminal states")
    ax2.legend(frameon=False, fontsize=8)
    save(fig, "levels_safety")


def fig_coverage(lucid, random_):
    L = {g["title"]: g.get("distinct_states", 0) for g in lucid["per_game"] if "title" in g}
    R = {g["title"]: g.get("distinct_states", 0) for g in (random_["per_game"] if random_ else [])}
    titles = sorted(L)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(titles)); w = 0.4
    ax.bar(x - w/2, [R.get(t, 0) for t in titles], w, label="Random", color=AMBER, edgecolor="k", linewidth=0.3)
    ax.bar(x + w/2, [L.get(t, 0) for t in titles], w, label="LUCID (curiosity)", color=TEAL, edgecolor="k", linewidth=0.3)
    ax.set_xticks(x); ax.set_xticklabels(titles, rotation=90, fontsize=6)
    ax.set_ylabel("distinct states visited"); ax.set_title("Exploration coverage (same action budget)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "coverage")


def main():
    scores = load("scores.json")
    lucid = load("run_lucid.json")
    random_ = load("run_random.json")
    if scores:
        fig_rhae(scores)
    if lucid:
        fig_levels_safety(lucid, random_)
    # (coverage-vs-random omitted: the random baseline does not track distinct
    #  states and ran at a different budget, so the comparison would be unfair.)
    print("figures written to", os.path.abspath(FIGS))


if __name__ == "__main__":
    main()
