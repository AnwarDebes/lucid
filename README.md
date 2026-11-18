<div align="center">

<img src="assets/banner.svg" alt="LUCID: a glass-box, safety-shielded agent for ARC-AGI-3" width="100%"/>

<br/>

[![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-11%20passing-2dd4bf)](tests/)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/lucid.pdf)
[![Self-contained](https://img.shields.io/badge/hosted%20LLM-none-success)](pyproject.toml)

</div>

---

**LUCID** is a glass-box agent for ARC-AGI-3, a benchmark of turn-based games the
agent has never seen. It plays on a plain CPU with pure NumPy (no hosted LLM, no
GPU), learns a world model you can read, logs why it took every step, and keeps a
safety shield that never re-issues the exact state-action that caused a
`GAME_OVER`. Measured live on the 25 public games, it clears 2 levels and scores in
the same sub-1% band as frontier models and a random baseline, without beating
either. What it shows is that an agent can play an open benchmark at that level
while every belief and every decision stays readable.

▶ See this project in the film *Show Its Work*: https://youtu.be/pefnyZ-oCcM?t=1418

▶ Watch it in 46 seconds: https://anwardebes.github.io/shorts/#lucid

ARC-AGI-3 drops an agent into a **never-before-seen turn-based game** with *no
instructions* and asks it to explore, infer the goal, model the dynamics, and
plan. At release **every frontier model scored below 1%** (Gemini 3.1 Pro 0.37%,
GPT-5.4 0.26%, Opus 4.6 0.25%, Grok-4 0.00%) while **humans solve 100%**.

**LUCID** is the opposite of a frontier model on every axis that matters for
*transparency* and *safety*:

- **Self-contained**: no hosted LLM, no GPU, no internet at decision time (so it
  is valid under the competition's sandbox rule). Pure NumPy on a CPU.
- **Interpretable**: object-centric perception, a **human-readable learned
  world model** (`ACTION1: disp=(-4,0)` = up), and a **per-step decision trace**
  (which rule fired, why, and what happened).
- **Defensive**: an explicit **safety shield** whose unsafe-action set is
  *learned online* and which **provably never re-issues the exact state-action
  that caused a `GAME_OVER`** (Proposition 1 in the paper).

The policy is a transparent cascade: **shield → exploit → goal-seek (BFS over the
learned movement model) → curiosity (count-based novelty)**.

The accompanying paper is at [`paper/lucid.pdf`](paper/lucid.pdf). **All reported
numbers are measured live against the ARC-AGI-3 API; nothing is simulated.**

## Quick start

You need an ARC-AGI-3 API key (get one at https://three.arcprize.org). The code
reads it from `ARC_API_KEY`, as an environment variable or from a git-ignored `.env`.

```bash
pip install -e ".[experiments,dev]"
cp .env.example .env          # paste your ARC-AGI-3 key (kept out of git)

python -m pytest                                   # offline unit tests
python demo/quickstart.py LS20                     # play one game; print the
                                                   # learned model + decision trace
python experiments/run_all.py --agent lucid  --budget 300 --workers 1   # all public games, as reported
python experiments/run_all.py --agent random --budget 200 --workers 1   # baseline, as reported
python scripts/compute_scores.py                   # RHAE (official methodology) -> results/scores.json
python scripts/paper_numbers.py                    # paper/_numbers.tex + paper/_results.tex
python scripts/make_figures.py                     # paper figures
```

The same steps are `make test`, `make demo`, `make eval-lucid`, `make eval-random`,
`make scores`, `make numbers` and `make figures`.

```python
from lucidkit import ArcClient, LucidAgent, run_game
c = ArcClient()                                     # reads ARC_API_KEY
game = c.list_games()[0]
card = c.open_scorecard(tags=["demo"])
agent = LucidAgent(seed=0)
res = run_game(c, agent, game, card, budget=800)
c.close_scorecard(card)                             # release the game session
print(res.max_levels, res.model_summary["action_effects"])   # interpretable model
for d in agent.trace[:10]:
    print(d.rule, d.reason, "->", d.effect)                  # auditable trace
```

## What's in the box

| Path | What it is |
|---|---|
| `lucidkit/client.py` | robust ARC-AGI-3 API client (X-API-Key, cookie affinity, retries) |
| `lucidkit/perception.py` | object segmentation, online HUD removal, state signatures |
| `lucidkit/agent.py` | the glass-box policy cascade + learned dynamics + BFS planner + safety shield |
| `lucidkit/baselines.py` | random baseline (the benchmark's reference) |
| `lucidkit/search.py` | LUCID-S, a best-first state-graph search agent (`--agent search`) |
| `lucidkit/runner.py` | evaluation runner (per-level action accounting for RHAE) |
| `demo/quickstart.py` | play one game and print the learned model + decision trace |
| `experiments/` | live exploration + full evaluation drivers |
| `results/` | the measured runs and scores every number below comes from |
| `scripts/` | RHAE scoring, figures, paper numbers |
| `tests/` | offline unit tests (perception + policy, no network) |
| `paper/lucid.tex` | the paper source |

## Results (real, measured, not a SOTA claim)

Across **all 25 public games** via the live API. Numbers are from
`results/scores.json`, `results/run_lucid.json`, `results/run_random.json` and
`paper/_numbers.tex`:

| | LUCID | Random | Frontier LLMs (report) |
|---|---|---|---|
| **Action budget per game** | 300 | 200 | n/a |
| **Levels completed** | **2** (VC33, LP85) | 1 (FT09) | ~0 |
| **Public-set RHAE** | **0.083%** (server) / 0.05% (mine) | 0.095% (server) / 0.09% (mine) | <1% (best 0.37%) |
| **Best per-level efficiency** | 43% on LP85 L1 (26 actions vs human 17) | 50% on FT09 L1 (61 actions vs human 43) | n/a |
| **Distinct states explored** | 1,413 (up to 291 in one game) | not tracked | n/a |
| **`GAME_OVER`s** | 89, at 82 distinct fatal state-actions (7 repeats from signature aliasing) | 53 | n/a |

**How to read this:** LUCID completes *real* ARC-AGI-3 levels that opaque models
clear only rarely, but its overall RHAE sits in the **same sub-1% regime as
frontier models and the random baseline: it beats neither**. The random agent, on
a smaller budget, also clears one level (FT09), more efficiently than either LUCID
completion. ARC-AGI-3 is hard by design (random and frontier <1%, humans 100%).
LUCID's value is **transparency, online safety, and self-containment**, with a real
live-API evaluation, not a leaderboard win. Numbers regenerate via
`scripts/compute_scores.py` and `scripts/paper_numbers.py`.

## Scope

These are results on the **25 public development games** via the live API: a
transparent development-set measurement, **not** the official private leaderboard,
and I **do not claim to solve ARC-AGI-3**. I charge *all* actions (incl.
exploration) to RHAE (conservative), keep the API key out of git, and release
every decision trace so the numbers are independently checkable. See the paper's
Limitations section.

## Citing

```bibtex
@misc{debes2026lucid,
  title  = {LUCID: A Glass-Box, Safety-Shielded Agent for Open-World Interactive
            Reasoning on ARC-AGI-3},
  author = {Debes, Anwar},
  year   = {2026},
  note   = {Reference implementation, v1.0,
            \url{https://github.com/AnwarDebes/lucid}}
}
```

## License

MIT. See [`LICENSE`](LICENSE).
