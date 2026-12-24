"""Graphics4.stamps (yapocis.lib.stamps): atlas cells turned, scaled and placed at sub-pixel
centres, sampled bilinearly, painted "over" in their colours.

On every backend: tiled and chunked drawing equals the plain kernel bit for bit (stamps small
and big, overlapping, translucent, off the image, degenerate and non-finite); the result matches
a float64 reference of the documented arithmetic to float32 rounding; and the geometry is as
documented (direction, size, sub-pixel centre). The same for atlases of rectangular cells
(cells, rows, cols): a long stroke in a cell as wide as it needs.
"""

import numpy as np
import pytest

from yapocis.core import get_test_backends
from yapocis.lib import kernel_tiling
from yapocis.lib.graphics4 import Graphics4

H, W = 157, 203   # neither a multiple of the tile size
SIDE = 12


def atlas(cells: int = 3, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.random((cells, SIDE, SIDE)).astype(np.float32)
    a[:, 0, :] = 0.0   # some exact zeros and ones
    a[:, :, -1] = 1.0
    return a


def stamps(n: int, seed: int = 0, degenerate: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    st = np.column_stack([
        rng.uniform(-15, W + 15, n), rng.uniform(-15, H + 15, n),        # some off the image
        rng.normal(size=n), rng.normal(size=n),                           # any direction
        np.where(rng.random(n) < 0.05, 90.0, rng.uniform(3, 14, n)),      # a few big ones
        rng.integers(0, 3, n).astype(np.float64)])
    if degenerate:
        st[3, 2:4] = 0.0          # no direction
        st[5, 4] = 0.0            # size 0
        st[7, 0] = np.nan         # NaN centre
        st[9, 5] = 7.0            # no such cell
        st[11, 4] = -st[11, 4]    # a negative size mirrors
    return st


def colours(n: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.random((n, 4)).astype(np.float32)
    c[:, 3] = rng.uniform(0.3, 1.0, n)
    return c


def render(st, at, cols, monkeypatch, plain=False, chunk=None):
    monkeypatch.setattr(kernel_tiling, "MIN_SHAPES", 10**9 if plain else 1)
    if chunk is not None:
        monkeypatch.setattr(kernel_tiling, "CHUNK_SHAPES", chunk)
    image = np.full((H, W, 4), 0.5, np.float32)
    Graphics4().stamps(image, st, at, colors=cols)
    return image


def reference(st, at, cols) -> np.ndarray:
    """The documented arithmetic in float64, pixel by pixel."""
    image = np.full((H, W, 4), 0.5, np.float64)
    rows_, side = at.shape[1], at.shape[2]        # the cell's rows and columns
    hu, hv = (side - 1) / 2, (rows_ - 1) / 2
    Y, X = np.mgrid[0:H, 0:W].astype(np.float64)
    for (x, y, dx, dy, size, cell), rgba in zip(st, cols, strict=True):
        n = np.hypot(dx, dy)
        if not (np.isfinite([x, y, dx, dy, size, cell]).all() and n > 0 and size != 0
                and 0 <= cell < len(at)):
            continue
        c, s, k = dx / n, dy / n, side / size
        u = (c * (X - x) + s * (Y - y)) * k + hu
        v = (-s * (X - x) + c * (Y - y)) * k + hv
        inside = (u > -1) & (u < side) & (v > -1) & (v < rows_)
        pad = np.zeros((rows_ + 2, side + 2))
        pad[1:-1, 1:-1] = at[int(cell)]
        uu, vv = np.where(inside, u, 0) + 1, np.where(inside, v, 0) + 1
        u0, v0 = np.floor(uu).astype(int), np.floor(vv).astype(int)
        fu, fv = uu - u0, vv - v0
        cov = ((pad[v0, u0] * (1 - fu) + pad[v0, u0 + 1] * fu) * (1 - fv)
               + (pad[v0 + 1, u0] * (1 - fu) + pad[v0 + 1, u0 + 1] * fu) * fv)
        alpha = np.where(inside, cov * rgba[3], 0.0)[..., None]
        image[..., :3] = rgba[:3] * alpha + image[..., :3] * (1 - alpha)
        image[..., 3:] = alpha + image[..., 3:] * (1 - alpha)
    return image


@pytest.mark.parametrize("backend", get_test_backends())
def test_tiled_chunks_equal_plain(backend, monkeypatch):
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    st, at, cols = stamps(900), atlas(), colours(900)
    want = render(st, at, cols, monkeypatch, plain=True)
    assert np.isfinite(want).all()
    assert (want != 0.5).any(axis=2).mean() > 0.5   # most pixels are stamped
    assert np.array_equal(want, render(st, at, cols, monkeypatch))
    assert np.array_equal(want, render(st, at, cols, monkeypatch, chunk=128))


@pytest.mark.parametrize("backend", get_test_backends())
def test_matches_the_reference(backend, monkeypatch):
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    st, at, cols = stamps(300, seed=3), atlas(seed=4), colours(300, seed=5)
    got = render(st, at, cols, monkeypatch)
    want = reference(st, at, cols)
    assert np.abs(got - want).max() < 2e-4


@pytest.mark.parametrize("backend", get_test_backends())
def test_geometry(backend, monkeypatch):
    """A bar along the cell's columns, turned to (0, 1) (down the picture), size 2 x side
    (2 pixels a texel), centred at a pixel: a vertical bar, 2 texels' worth (4 px) wide."""
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    at = np.zeros((1, SIDE, SIDE), np.float32)
    at[0, 5:7, :] = 1.0                                   # rows 5, 6: a bar along the columns
    cx, cy = 100.0, 80.0
    st = np.array([[cx, cy, 0.0, 3.0, 2.0 * SIDE, 0.0]])  # direction (0, 3): down
    image = render(st, at, np.array([[1, 0, 0, 1]], np.float32), monkeypatch)
    red = image[..., 0] > 0.999
    rows, cols = np.nonzero(red)
    assert cols.min() >= cx - 2 and cols.max() <= cx + 2      # narrow across
    assert rows.max() - rows.min() >= 2 * SIDE - 3           # long along
    # a quarter-pixel move of the centre moves the edges' coverage
    st2 = st.copy()
    st2[0, 0] += 0.25
    image2 = render(st2, at, np.array([[1, 0, 0, 1]], np.float32), monkeypatch)
    assert not np.array_equal(image, image2)


def test_boxes_hold_every_changed_pixel():
    from yapocis.lib import stamps as stamps_lib
    st, at, cols = stamps(200, seed=8, degenerate=False), atlas(), colours(200)
    boxes = stamps_lib.stamp_boxes(st, SIDE, xy=False)
    for k in range(len(st)):
        one = reference(st[k:k + 1], at, cols[k:k + 1])
        rows, cols_ = np.nonzero((one != 0.5).any(axis=2))
        if len(rows):
            lo0, hi0, lo1, hi1 = boxes[k]
            assert lo0 <= rows.min() and rows.max() <= hi0
            assert lo1 <= cols_.min() and cols_.max() <= hi1


# --- rectangular cells: (cells, rows, cols) ---------------------------------------------------

#: rows, cols of a cell: long, tall, and a hairline stroke's 24:1
RECTS = [(8, 40), (30, 9), (5, 120)]


def rect_atlas(rows: int, cols: int, cells: int = 3, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.random((cells, rows, cols)).astype(np.float32)
    a[:, 0, :] = 0.0
    a[:, :, -1] = 1.0
    return a


def rect_stamps(n: int, cols: int, seed: int = 0) -> np.ndarray:
    """stamps(), each drawn about as large as a SIDE cell's would be per texel."""
    st = stamps(n, seed)
    st[:, 4] *= cols / SIDE
    return st


@pytest.mark.parametrize("shape", RECTS)
@pytest.mark.parametrize("backend", get_test_backends())
def test_rectangular_cells(backend, shape, monkeypatch):
    """Cells of rows x cols texels: the documented arithmetic (texels square in the picture,
    size / cols pixels each), and tiled and chunked drawing equal to the plain kernel."""
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    rows, cols = shape
    st, at, cs = rect_stamps(300, cols, seed=3), rect_atlas(rows, cols, seed=4), colours(300, 5)
    want = render(st, at, cs, monkeypatch, plain=True)
    assert np.isfinite(want).all()
    assert (want != 0.5).any(axis=2).mean() > 0.2
    assert np.array_equal(want, render(st, at, cs, monkeypatch))
    assert np.array_equal(want, render(st, at, cs, monkeypatch, chunk=64))
    assert np.abs(want - reference(st, at, cs)).max() < 2e-4


@pytest.mark.parametrize("backend", get_test_backends())
def test_rectangular_geometry(backend, monkeypatch):
    """A full cell of 6 rows x 24 columns at size 48 (2 pixels a texel) is 48 px along its
    direction and 12 px across; its full coverage, a texel's ramp short of that each way."""
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    at = np.ones((1, 6, 24), np.float32)
    red = np.array([[1, 0, 0, 1]], np.float32)
    for (dx, dy), (along, across) in (((1.0, 0.0), (1, 0)), ((0.0, 2.0), (0, 1))):
        image = render(np.array([[100.0, 80.0, dx, dy, 48.0, 0.0]]), at, red, monkeypatch)
        full = np.nonzero(image[..., 0] > 0.999)          # (rows, cols) of the picture
        extent = [full[0].max() - full[0].min() + 1, full[1].max() - full[1].min() + 1]
        assert 45 <= extent[along] <= 47 and 9 <= extent[across] <= 11, extent
        touched = np.nonzero((image != 0.5).any(axis=2))
        reach = [touched[0].max() - touched[0].min() + 1, touched[1].max() - touched[1].min() + 1]
        assert 47 <= reach[along] <= 51 and 11 <= reach[across] <= 15, reach


@pytest.mark.parametrize("shape", RECTS)
def test_rectangular_boxes_hold_every_changed_pixel(shape):
    from yapocis.lib import stamps as stamps_lib
    rows, cols = shape
    st = rect_stamps(120, cols, seed=8)
    st = st[np.isfinite(st).all(axis=1)]
    at, cs = rect_atlas(rows, cols), colours(len(st))
    boxes = stamps_lib.stamp_boxes(st, cols, xy=False, rows=rows)
    for k in range(len(st)):
        one = reference(st[k:k + 1], at, cs[k:k + 1])
        r, c = np.nonzero((one != 0.5).any(axis=2))
        if len(r):
            lo0, hi0, lo1, hi1 = boxes[k]
            assert lo0 <= r.min() and r.max() <= hi0
            assert lo1 <= c.min() and c.max() <= hi1


def test_square_cells_are_the_rectangle_with_equal_sides():
    """rows left out means square: the same boxes, bit for bit, as rows = side."""
    from yapocis.lib import stamps as stamps_lib
    st = stamps(200, seed=8)
    for xy in (False, True):
        a = stamps_lib.stamp_boxes(st, SIDE, xy)
        b = stamps_lib.stamp_boxes(st, SIDE, xy, rows=SIDE)
        assert np.array_equal(a, b, equal_nan=True)


def test_an_atlas_is_three_dimensional(monkeypatch):
    image = np.full((H, W, 4), 0.5, np.float32)
    for bad in (np.ones((SIDE, SIDE), np.float32), np.ones((0, SIDE, SIDE), np.float32),
                np.ones((2, 0, SIDE), np.float32)):
        with pytest.raises(ValueError, match="cells, rows, cols"):
            Graphics4().stamps(image, stamps(4, degenerate=False), bad, color=(1, 0, 0, 1))
