"""Offline tests for the LUCID policy cascade (no network)."""

import numpy as np

from lucidkit import LucidAgent, RandomAgent
from lucidkit.client import Frame


def frame(grid, avail, state="NOT_FINISHED", levels=0, win_levels=5):
    g = np.asarray(grid, dtype=np.int16)
    return Frame(game_id="t", guid="g", grid=g, stack=g[None], state=state,
                 levels_completed=levels, win_levels=win_levels,
                 available_actions=list(avail))


def base_grid():
    g = np.zeros((64, 64), dtype=np.int16)
    g[10, 10] = 5            # controllable-ish object
    g[10, 40] = 7            # a goal-ish object
    return g


def test_safety_shield_avoids_fatal_action():
    ag = LucidAgent(seed=1)
    f = frame(base_grid(), [1, 2, 3, 4])
    dec = ag.act(f, 0)
    after_dead = frame(base_grid(), [1, 2, 3, 4], state="GAME_OVER")
    ag.observe(dec, f, after_dead)              # record (sig, action) as fatal
    # from the same state, the agent must not repeat the fatal action
    for _ in range(6):
        d2 = ag.act(f, 1)
        assert d2.action != dec.action, "agent repeated a known-fatal action"


def test_exploit_known_levelup():
    ag = LucidAgent(seed=2)
    f = frame(base_grid(), [1, 2, 3, 4])
    dec = ag.act(f, 0)
    after_up = frame(base_grid(), [1, 2, 3, 4], levels=1)
    ag.observe(dec, f, after_up)               # record level-up key move
    d2 = ag.act(f, 1)
    assert d2.rule == "exploit" and d2.action == dec.action


def test_click_game_emits_coordinate():
    ag = LucidAgent(seed=3)
    f = frame(base_grid(), [6])
    dec = ag.act(f, 0)
    assert dec.action == 6 and dec.coord is not None
    r, c = dec.coord
    assert 0 <= r < 64 and 0 <= c < 64


def test_observe_learns_displacement():
    ag = LucidAgent(seed=4)
    g0 = base_grid()
    g1 = np.zeros((64, 64), dtype=np.int16); g1[10, 11] = 5; g1[10, 40] = 7  # obj moved +1 col
    f0, f1 = frame(g0, [1, 2, 3, 4]), frame(g1, [1, 2, 3, 4])
    from lucidkit.agent import Decision
    dec = Decision(step=0, action=1, coord=None, rule="curiosity", reason="probe")
    ag.observe(dec, f0, f1)
    assert ag.mem.displacement(1) == (0, 1)
    assert ag.mem.act_tries[1] == 1 and ag.mem.act_change[1] == 1


def test_random_agent_valid_actions():
    ag = RandomAgent(seed=0)
    f = frame(base_grid(), [1, 2, 6])
    for _ in range(20):
        d = ag.act(f, 0)
        assert d.action in (1, 2, 6)
        if d.action == 6:
            assert d.coord is not None


def test_model_summary_shape():
    ag = LucidAgent(seed=5)
    f = frame(base_grid(), [1, 2, 3, 4])
    for i in range(3):
        d = ag.act(f, i)
        ag.observe(d, f, frame(base_grid(), [1, 2, 3, 4]))
    ms = ag.model_summary()
    assert "action_effects" in ms and "distinct_states_seen" in ms
