"""Graphics4.strips (yapocis.lib.strips): atlas cells bent along paths as textured strips.

On every backend: a straight strip draws what the stamp it came from draws, to float32
rounding; tiled and chunked drawing equals the plain kernel bit for bit; a strip folded back
on itself inks no pixel twice; colours go one per stroke; every changed pixel is within its
stroke's box.
"""

import numpy as np
import pytest

from yapocis.core import get_test_backends
from yapocis.lib import kernel_tiling
from yapocis.lib import strips as strips_lib
from yapocis.lib.graphics4 import Graphics4

H, W = 157, 203   # neither a multiple of the tile size
SIDE = 12


def atlas(cells: int = 3, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.random((cells, SIDE, SIDE)).astype(np.float32)
    a[:, 0, :] = 0.0
    a[:, -2:, :] = 0.0   # blank rows at both ends: the strip spans only the inked ones
    a[:, :, -1] = 1.0 * (a[:, :, -1] > 0)
    return a


def stamps(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.uniform(-15, W + 15, n), rng.uniform(-15, H + 15, n),
        rng.normal(size=n), rng.normal(size=n),
        np.where(rng.random(n) < 0.05, 90.0, rng.uniform(3, 14, n)),
        rng.integers(0, 3, n).astype(np.float64)])


def colours(n: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.random((n, 4)).astype(np.float32)
    c[:, 3] = rng.uniform(0.3, 1.0, n)
    return c


def bent(n: int, seed: int = 2, samples: int = 9) -> np.ndarray:
    """n strokes curving along circular arcs (some tight enough to fold)."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        size = rng.uniform(5, 30)
        turn = rng.uniform(-3.0, 3.0)            # radians over the stroke
        a0 = rng.uniform(0, 2 * np.pi)
        us = np.linspace(-1.0, SIDE, samples)
        length = size * (SIDE + 1) / SIDE
        t = (us + 1) / (SIDE + 1)
        ang = a0 + turn * (t - 0.5)
        step = length / (samples - 1)
        px = np.cumsum(np.concatenate([[0], np.cos(ang[:-1]) * step]))
        py = np.cumsum(np.concatenate([[0], np.sin(ang[:-1]) * step]))
        for j in range(samples):
            rows.append((k, x + px[j], y + py[j], np.cos(ang[j]), np.sin(ang[j]), size,
                         k % 3, us[j]))
    return np.array(rows)


def draw(kind, data, at, cols, monkeypatch, plain=False, chunk=None):
    monkeypatch.setattr(kernel_tiling, "MIN_SHAPES", 10**9 if plain else 1)
    if chunk is not None:
        monkeypatch.setattr(kernel_tiling, "CHUNK_SHAPES", chunk)
    image = np.full((H, W, 4), 0.5, np.float32)
    getattr(Graphics4(), kind)(image, data, at, colors=cols)
    return image


@pytest.mark.parametrize("backend", get_test_backends())
def test_straight_strips_draw_the_stamps(backend, monkeypatch):
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    st, at, cols = stamps(300, seed=3), atlas(seed=4), colours(300, seed=5)
    want = draw("stamps", st, at, cols, monkeypatch)
    for samples in (2, 5):
        got = draw("strips", strips_lib.strips_from_stamps(st, SIDE, samples), at, cols,
                   monkeypatch)
        assert (got != 0.5).any(axis=2).mean() > 0.3
        assert np.abs(got - want).max() < 5e-5


@pytest.mark.parametrize("backend", get_test_backends())
def test_tiled_chunks_equal_plain(backend, monkeypatch):
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    pts, at = bent(400), atlas()
    cols = colours(400)
    want = draw("strips", pts, at, cols, monkeypatch, plain=True)
    assert np.isfinite(want).all()
    assert (want != 0.5).any(axis=2).mean() > 0.3
    assert np.array_equal(want, draw("strips", pts, at, cols, monkeypatch))
    assert np.array_equal(want, draw("strips", pts, at, cols, monkeypatch, chunk=64))


@pytest.mark.parametrize("backend", get_test_backends())
def test_a_fold_inks_once(backend, monkeypatch):
    """A hairpin: the strip runs out and back over itself. At opacity 0.5 over black, no
    pixel's alpha passes 0.5 (twice-inked pixels would reach 0.75)."""
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    at = np.ones((1, SIDE, SIDE), np.float32)
    us = np.linspace(-1.0, SIDE, 7)
    xs = np.array([60, 80, 100, 110, 100, 80, 60], float)
    ys = np.array([70, 70, 70, 76, 82, 82, 82], float)
    dirs = [(1, 0), (1, 0), (1, 0), (0, 1), (-1, 0), (-1, 0), (-1, 0)]
    pts = np.array([(0, xs[j], ys[j], *dirs[j], 30.0, 0, us[j]) for j in range(7)])
    monkeypatch.setattr(kernel_tiling, "MIN_SHAPES", 1)
    image = np.zeros((H, W, 4), np.float32)
    Graphics4().strips(image, pts, at, colors=np.array([[1, 1, 1, 0.5]], np.float32))
    assert image[..., 3].max() <= 0.5 + 1e-6
    assert (image[..., 3] > 0.49).sum() > 300


@pytest.mark.parametrize("backend", get_test_backends())
def test_one_colour_a_stroke(backend, monkeypatch):
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    at = np.ones((1, SIDE, SIDE), np.float32)
    st = np.array([[50.0, 50.0, 1, 0, 24, 0], [150.0, 100.0, 0, 1, 24, 0]])
    pts = strips_lib.strips_from_stamps(st, SIDE, 6)
    cols = np.array([[1, 0, 0, 1], [0, 0, 1, 1]], np.float32)
    image = draw("strips", pts, at, cols, monkeypatch)
    assert np.allclose(image[50, 50], (1, 0, 0, 1))
    assert np.allclose(image[100, 150], (0, 0, 1, 1))


def test_boxes_hold_every_changed_pixel(monkeypatch):
    pts, at = bent(60, seed=9), atlas()
    cols = colours(60)
    _, _, boxes = strips_lib.quad_records(pts, at, SIDE, xy=False)
    runs = strips_lib.stroke_runs(pts)
    for k, (a, b) in enumerate(runs):
        one = draw("strips", pts[a:b], at, cols[k:k + 1], monkeypatch, plain=True)
        rows, cols_ = np.nonzero((one != 0.5).any(axis=2))
        if len(rows):
            lo0, hi0, lo1, hi1 = boxes[k]
            assert lo0 <= rows.min() and rows.max() <= hi0
            assert lo1 <= cols_.min() and cols_.max() <= hi1


def test_degenerate_strokes_draw_nothing(monkeypatch):
    at = atlas()
    rows = np.array([
        (0, 50, 50, 1, 0, 20, 0, -1.0),                       # one row: no quad
        (1, 60, 60, 1, 0, 20, 7, -1.0), (1, 80, 60, 1, 0, 20, 7, 12.0),   # no such cell
        (2, 60, 60, 0, 0, 20, 0, -1.0), (2, 80, 60, 0, 0, 20, 0, 12.0),   # no direction
        (3, np.nan, 60, 1, 0, 20, 0, -1.0), (3, 80, 60, 1, 0, 20, 0, 12.0),
    ])
    image = draw("strips", rows, at, colours(4), monkeypatch, plain=True)
    assert (image == 0.5).all()
