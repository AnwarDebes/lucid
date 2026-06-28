"""Offline tests for the white-box perception layer (no network)."""

import numpy as np

from lucidkit import perception as P


def test_background_is_modal_color():
    g = np.zeros((64, 64), dtype=np.int16)
    g[10:12, 10:12] = 5
    assert P.background_color(g) == 0


def test_objects_segments_components():
    g = np.zeros((64, 64), dtype=np.int16)
    g[5:7, 5:7] = 3          # one 2x2 block
    g[20, 20] = 3            # a separate single cell, same colour
    g[40:42, 40:45] = 7      # a block of another colour
    objs = P.objects(g)
    colors = sorted({o.color for o in objs})
    assert colors == [3, 7]
    threes = [o for o in objs if o.color == 3]
    assert len(threes) == 2          # two disconnected components
    assert max(o.size for o in objs) == 10   # the 2x5 block


def test_hud_masks_marching_border_counter():
    hud = P.HudTracker(border=2, warmup=2)
    a = np.zeros((64, 64), dtype=np.int16)
    for i in range(6):
        b = a.copy()
        b[63, 63 - i] = (i % 3) + 1      # a counter MARCHING along the bottom edge
        b[30, 30] = 1 if i == 0 else 0   # interior cell changes rarely
        hud.update(a, b)
        a = b
    m = hud.mask()
    assert m[63, 63] and m[63, 58]   # whole bottom border band masked (marching ok)
    assert not m[30, 30]             # interior not flagged


def test_signature_ignores_hud_and_is_stable():
    g1 = np.zeros((64, 64), dtype=np.int16); g1[10:14, 10:14] = 4
    g2 = g1.copy(); g2[63, 63] = 9          # only HUD differs
    hud = np.zeros((64, 64), dtype=bool); hud[63, 63] = True
    assert P.signature(g1, hud) == P.signature(g2, hud)
    g3 = g1.copy(); g3[10, 10] = 7          # a real interior change
    assert P.signature(g1, hud) != P.signature(g3, hud)


def test_moved_object_displacement():
    hud = np.zeros((64, 64), dtype=bool)
    a = np.zeros((64, 64), dtype=np.int16); a[10, 10] = 5
    b = np.zeros((64, 64), dtype=np.int16); b[10, 13] = 5   # moved right by 3
    d = P.moved_object(a, b, hud)
    assert d == (0, 3)
    assert P.moved_object(a, a, hud) is None
