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


def bent(n: int, seed: int = 2, samples: int = 9, SIDE: int = SIDE) -> np.ndarray:
    """n strokes curving along circular arcs (some tight enough to fold). SIDE: the cell's
    columns."""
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


# --- quad_records, computed at once, against one quad at a time ------------------------------


def _quad_records_one_at_a_time(points, atlas_or_rows, side, xy, rows=None):
    """quad_records as first written, a quad at a time in Python floats (the Rust port's
    order): the reference the vectorized version must equal bit for bit."""
    pt = strips_lib.as_points(points)
    rows_of = np.asarray(atlas_or_rows, np.float64)
    if rows_of.ndim == 3:
        rows = rows_of.shape[1] if rows is None else rows
        rows_of = strips_lib.ink_rows(rows_of)
    cells = len(rows_of)
    h = ((side if rows is None else rows) - 1) / 2.0

    def corner(row, v):
        _, x, y, dx, dy, size, _, _ = row
        norm = np.sqrt(dx * dx + dy * dy)
        off = (v - h) * (size / side)
        return x + off * (-dy / norm), y + off * (dx / norm)

    strokes, quads, boxes = [], [], []
    for start, stop in strips_lib.stroke_runs(pt):
        first = len(quads)
        cell = pt[start, 6]
        ok = (np.isfinite(pt[start:stop]).all() and 0 <= cell < cells
              and np.isfinite(rows_of[int(cell)]).all() and stop - start >= 2)
        lo0 = hi0 = lo1 = hi1 = None
        if ok:
            vlo, vhi = rows_of[int(cell)]
            for i in range(start, stop - 1):
                ra, rb = pt[i], pt[i + 1]
                ua, ub = ra[7], rb[7]
                if not (ub > ua):
                    continue
                pa, pb = corner(ra, vlo), corner(rb, vlo)
                pc, pd = corner(ra, vhi), corner(rb, vhi)
                ta, tb, tc, td = (ua, vlo), (ub, vlo), (ua, vhi), (ub, vhi)
                m1, c1 = strips_lib._affine(pa, pb, pc, ta, tb, tc, pa)
                m2, c2 = strips_lib._affine(pb, pd, pc, tb, td, tc, pa)
                if not (np.isfinite(m1).all() and np.isfinite(m2).all()):
                    continue
                xs = (pa[0], pb[0], pc[0], pd[0])
                ys = (pa[1], pb[1], pc[1], pd[1])
                margin = 2.0 + 1e-5 * (max(abs(v) for v in xs) + max(abs(v) for v in ys))
                bx = (min(xs) - margin, max(xs) + margin)
                by = (min(ys) - margin, max(ys) + margin)
                if xy:
                    p, a1, a2, box = (pa[0], pa[1]), m1, m2, (*bx, *by)
                else:
                    p = (pa[1], pa[0])
                    a1 = (m1[1], m1[0], m1[3], m1[2])
                    a2 = (m2[1], m2[0], m2[3], m2[2])
                    box = (*by, *bx)
                quads.append((*p, *a1, *c1, *a2, *c2, ua, ub, 1.0 / (ub - ua),
                              vlo, vhi, 1.0 / (vhi - vlo), *box))
                lo0 = box[0] if lo0 is None else min(lo0, box[0])
                hi0 = box[1] if hi0 is None else max(hi0, box[1])
                lo1 = box[2] if lo1 is None else min(lo1, box[2])
                hi1 = box[3] if hi1 is None else max(hi1, box[3])
        count = len(quads) - first
        strokes.append((first, count, cell if np.isfinite(cell) else -1.0))
        boxes.append((lo0, hi0, lo1, hi1) if count else (-10.0, -9.0, -10.0, -9.0))
    q = np.asarray(quads, np.float64).reshape(-1, strips_lib.QUAD_WIDTH)
    return (np.asarray(strokes, np.float64).reshape(-1, 3).astype(np.float32),
            q.astype(np.float32), np.asarray(boxes, np.float64).reshape(-1, 4))


def awkward_points() -> np.ndarray:
    """Bent strokes, then every kind of stroke that draws less: a single row, NaN and inf
    rows, u not increasing (and equal), a cell out of range, a NaN cell, a blank cell, a zero
    direction (no normal), size 0."""
    pt = bent(40, samples=7)
    n = int(pt[-1, 0]) + 1
    rng = np.random.default_rng(5)
    extra = []
    for k, change in enumerate(["single", "nan", "inf", "u_back", "u_same", "cell_big",
                                "cell_nan", "cell_blank", "dir_zero", "size_zero",
                                "cell_neg"]):
        rows = bent(1, seed=10 + k, samples=6)
        rows[:, 0] = n + k
        if change == "single":
            rows = rows[:1]
        elif change == "nan":
            rows[2, 1] = np.nan
        elif change == "inf":
            rows[3, 2] = np.inf
        elif change == "u_back":
            rows[2:, 7] = rows[2:, 7][::-1]
        elif change == "u_same":
            rows[3, 7] = rows[2, 7]
        elif change == "cell_big":
            rows[0, 6] = 7
        elif change == "cell_nan":
            rows[0, 6] = np.nan
        elif change == "cell_blank":
            rows[0, 6] = 3
        elif change == "dir_zero":
            rows[1, 3:5] = 0.0
        elif change == "size_zero":
            rows[:, 5] = 0.0
        elif change == "cell_neg":
            rows[0, 6] = -1
        rows[:, 1:3] += rng.uniform(-5, 5, 2)
        extra.append(rows)
    return np.concatenate([pt, *extra])


@pytest.mark.parametrize("xy", [False, True])
def test_quad_records_at_once_equal_one_at_a_time(xy):
    at = np.concatenate([atlas(3), np.zeros((1, SIDE, SIDE), np.float32)])   # cell 3 blank
    pt = awkward_points()
    with np.errstate(all="ignore"):
        want = _quad_records_one_at_a_time(pt, at, SIDE, xy)
    got = strips_lib.quad_records(pt, at, SIDE, xy)
    for w, g in zip(want, got, strict=True):
        assert w.shape == g.shape and w.dtype == g.dtype
        assert np.array_equal(w.view(np.uint8), g.view(np.uint8))


def test_quad_records_of_nothing():
    strokes, quads, boxes = strips_lib.quad_records(np.zeros((0, 8)), atlas(), SIDE, False)
    assert strokes.shape == (0, 3) and quads.shape == (0, 24) and boxes.shape == (0, 4)
    one = bent(1)[:1]
    strokes, quads, boxes = strips_lib.quad_records(one, atlas(), SIDE, False)
    assert strokes.tolist() == [[0.0, 0.0, one[0, 6]]] and quads.shape == (0, 24)


@pytest.mark.parametrize("kind", ["strips", "stamps"])
def test_big_strokes_still_tile(kind, monkeypatch):
    """Strokes reaching many tiles each (past the default 8 index entries a shape) still draw
    through a tile index: untiled, every pixel tests every stroke (Van Gogh #3 took 4.5 s a
    layer that way, 0.05 s tiled), and the tiled draw is the same, bit for bit."""
    st = stamps(200, seed=7)
    st[:, 4] = 90.0                              # every stamp about 6 x 6 tiles
    data = st if kind == "stamps" else strips_lib.strips_from_stamps(st, SIDE, 4)
    at, cols = atlas(), colours(200)
    built = []
    tile_index = kernel_tiling.tile_index

    def spy(*args, **kwargs):
        index = tile_index(*args, **kwargs)
        built.append(index is not None)
        return index

    monkeypatch.setattr(kernel_tiling, "tile_index", spy)
    got = draw(kind, data, at, cols, monkeypatch)
    assert built == [True]
    monkeypatch.setattr(kernel_tiling, "tile_index", tile_index)
    assert np.array_equal(got, draw(kind, data, at, cols, monkeypatch, plain=True))


# --- rectangular cells: (cells, rows, cols) ---------------------------------------------------

#: rows, cols of a cell: long, tall, and a hairline stroke's 24:1
RECTS = [(8, 40), (30, 9), (5, 120)]


def rect_atlas(rows: int, cols: int, cells: int = 3, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.random((cells, rows, cols)).astype(np.float32)
    a[:, 0, :] = 0.0
    a[:, -1, :] = 0.0                       # ink rows 1 .. rows - 2
    a[:, 1:-1, -1] = 1.0
    return a


def rect_stamps(n: int, cols: int, seed: int = 0) -> np.ndarray:
    st = stamps(n, seed)
    st[:, 4] *= cols / SIDE                 # about as large per texel as the square scenes
    return st


@pytest.mark.parametrize("shape", RECTS)
@pytest.mark.parametrize("backend", get_test_backends())
def test_rectangular_straight_strips_draw_the_stamps(backend, shape, monkeypatch):
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    rows, cols = shape
    st, at, cs = rect_stamps(300, cols, seed=3), rect_atlas(rows, cols, seed=4), colours(300, 5)
    want = draw("stamps", st, at, cs, monkeypatch)
    for samples in (2, 5):
        got = draw("strips", strips_lib.strips_from_stamps(st, cols, samples), at, cs,
                   monkeypatch)
        assert (got != 0.5).any(axis=2).mean() > 0.1
        assert np.abs(got - want).max() < 5e-5


@pytest.mark.parametrize("shape", RECTS)
@pytest.mark.parametrize("backend", get_test_backends())
def test_rectangular_bent_strips_tile(backend, shape, monkeypatch):
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    rows, cols = shape
    pts, at, cs = bent(150, SIDE=cols), rect_atlas(rows, cols), colours(150)
    pts[:, 5] *= cols / SIDE
    want = draw("strips", pts, at, cs, monkeypatch, plain=True)
    assert np.isfinite(want).all()
    assert (want != 0.5).any(axis=2).mean() > 0.1
    assert np.array_equal(want, draw("strips", pts, at, cs, monkeypatch))
    assert np.array_equal(want, draw("strips", pts, at, cs, monkeypatch, chunk=32))


@pytest.mark.parametrize("shape", RECTS)
@pytest.mark.parametrize("xy", [False, True])
def test_rectangular_quad_records_at_once_equal_one_at_a_time(xy, shape):
    rows, cols = shape
    at = np.concatenate([rect_atlas(rows, cols), np.zeros((1, rows, cols), np.float32)])
    pt = awkward_points()
    with np.errstate(all="ignore"):
        want = _quad_records_one_at_a_time(pt, at, cols, xy)
        # the atlas's rows, or its ink rows with the cell's height named: the same records
        named = strips_lib.quad_records(pt, strips_lib.ink_rows(at), cols, xy, rows=rows)
    got = strips_lib.quad_records(pt, at, cols, xy)
    assert len(got[1]) > 0
    for w, g, n in zip(want, got, named, strict=True):
        assert w.shape == g.shape and w.dtype == g.dtype
        assert np.array_equal(w.view(np.uint8), g.view(np.uint8))
        assert np.array_equal(n.view(np.uint8), g.view(np.uint8))


def test_square_quad_records_are_the_rectangle_with_equal_sides():
    pt, at = bent(60, seed=9), atlas()
    a = strips_lib.quad_records(pt, strips_lib.ink_rows(at), SIDE, False)
    b = strips_lib.quad_records(pt, strips_lib.ink_rows(at), SIDE, False, rows=SIDE)
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x.view(np.uint8), y.view(np.uint8))
