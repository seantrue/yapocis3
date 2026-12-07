"""Tiled and chunked drawing (yapocis.lib.kernel_tiling) gives the plain kernels' pixels.

Every shape kernel (lines, rects, circles, triangles, mesh triangles, ellipses) drawn through
tile indices, in chunks, must equal the plain kernel's single call bit for bit, on every
backend: shapes small and large, overlapping and translucent, hard and antialiased, off the
image, with non-finite coordinates and colours, and degenerate ellipses (which go in every
tile). The images are finite, as kernel_tiling's one exception requires.
"""

import numpy as np
import pytest

from yapocis.core import get_test_backends
from yapocis.lib import kernel_tiling
from yapocis.lib.graphics import Graphics1
from yapocis.lib.graphics4 import Graphics4
from yapocis.lib.kerneldraw4 import KernelDraw4

H, W = 157, 203   # neither a multiple of the tile size


KINDS = ["lines", "rects", "circles", "triangles", "mesh_triangles", "ellipses"]


def shapes(kind: str, n: int, seed: int = 0, nonfinite: bool = True,
           degenerate: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centre = rng.uniform(-20, [W + 20, H + 20], size=(n, 2))   # some off the image
    size = np.where(rng.random(n) < 0.05, 120.0, 6.0)[:, None]  # a few big ones
    if kind in ("circles", "ellipses"):
        radii = rng.uniform(0.5, 1, size=(n, 2)) * size
        out = np.column_stack([centre, radii[:, :1] if kind == "circles" else radii])
        out = out.astype(np.float32)
        if kind == "ellipses" and degenerate:   # degenerate axes: zero, negative, mixed
            out[11, 2] = 0.0
            out[12, 2:] = -out[12, 2:]
            out[13, 3] = -out[13, 3]
    else:
        k = 3 if kind in ("triangles", "mesh_triangles") else 2
        pts = centre[:, None, :] + rng.uniform(-1, 1, size=(n, k, 2)) * size[:, None, :]
        out = pts.reshape(n, 2 * k).astype(np.float32)
    if nonfinite:   # Graphics1 rounds coordinates to integers: none there
        out[3, 0] = np.nan
        out[7, 1] = np.inf
    return out


def colours(n: int, channels: int, seed: int = 1, nan: bool = False) -> list:
    rng = np.random.default_rng(seed)
    c = rng.random((n, 4)).astype(np.float32)
    c[:, 3] = rng.uniform(0.3, 1.0, n)
    if nan:   # an antialiased circle or ellipse with it turns the whole image NaN
        c[n - 1, 0] = np.nan
    return c.tolist() if channels == 4 else c[:, [0, 3]].tolist()


def render(cls, kind, coords, aa, plain, monkeypatch, chunk=None, nan=False):
    monkeypatch.setattr(kernel_tiling, "MIN_SHAPES", 10**9 if plain else 1)
    if chunk is not None:
        monkeypatch.setattr(kernel_tiling, "CHUNK_SHAPES", chunk)
    channels = 4 if cls is Graphics4 else 1
    image = np.full((H, W, 4) if channels == 4 else (H, W), 0.5, np.float32)
    kw = {"aa_width": aa, "colors": colours(len(coords), channels, nan=nan)}
    if kind == "lines":
        kw["widths"] = np.random.default_rng(2).uniform(0.5, 4, len(coords)).tolist()
    getattr(cls(), kind)(image, coords.tolist(), **kw)
    return image


@pytest.mark.parametrize("backend", get_test_backends())
@pytest.mark.parametrize("cls", [Graphics1, Graphics4])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("aa", [0.0, 1.0])
def test_tiled_chunks_equal_plain(backend, cls, kind, aa, monkeypatch):
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    # numbax's ellipses divide by a zero axis (ZeroDivisionError) where the GPU kernels don't
    coords = shapes(kind, 900, nonfinite=cls is Graphics4, degenerate=backend != "numbax")
    want = render(cls, kind, coords, aa, True, monkeypatch)
    one = render(cls, kind, coords, aa, False, monkeypatch)            # one tiled call
    many = render(cls, kind, coords, aa, False, monkeypatch, chunk=128)  # chunks, resident
    assert np.isfinite(want).mean() > 0.5   # the drawing is not all NaN
    assert np.array_equal(want, one, equal_nan=True)
    assert np.array_equal(want, many, equal_nan=True)


@pytest.mark.parametrize("backend", get_test_backends())
@pytest.mark.parametrize("kind", ["circles", "ellipses"])
def test_far_reaching_shapes_go_everywhere(backend, kind, monkeypatch):
    """An antialiased circle or ellipse with a NaN colour makes every pixel NaN in the plain
    kernel; the tiled one must too (the shape is in every tile)."""
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    coords = shapes(kind, 300, nonfinite=False, degenerate=backend != "numbax")
    want = render(Graphics4, kind, coords, 1.0, True, monkeypatch, nan=True)
    got = render(Graphics4, kind, coords, 1.0, False, monkeypatch, chunk=128, nan=True)
    assert np.array_equal(want, got, equal_nan=True)


@pytest.mark.parametrize("backend", get_test_backends())
def test_display_list_tiled_equals_plain(backend, monkeypatch):
    """KernelDraw4's display list (resident, 500 shapes a dispatch) through tiles."""
    monkeypatch.setenv("YAPOCIS_BACKEND", backend)
    coords = shapes("mesh_triangles", 1200, seed=5)
    cols = colours(len(coords), 4)

    def draw(plain):
        monkeypatch.setattr(kernel_tiling, "MIN_SHAPES", 10**9 if plain else 1)
        kd = KernelDraw4(np.full((H, W, 4), 0.25, np.float32))
        for c, col in zip(coords, cols, strict=True):
            kd.mesh_triangle(c, color=col)
        kd.render()
        return kd.read().copy()

    assert np.array_equal(draw(True), draw(False), equal_nan=True)


def test_index_lists_every_reaching_shape_in_order():
    boxes = kernel_tiling.shape_boxes(shapes("triangles", 300), "triangles")
    tiles, items = kernel_tiling.tile_index(boxes, max(H, W), max_items=10**9)
    size, count = tiles[0], tiles[1]
    starts = tiles[2:]
    for x in range(0, max(H, W), 7):
        for y in range(0, max(H, W), 11):
            t = (x // size) * count + (y // size)
            listed = items[starts[t]:starts[t + 1]]
            assert np.all(np.diff(listed) > 0)
            with np.errstate(invalid="ignore"):
                reach = (~np.isfinite(boxes).all(1)) | (
                    (boxes[:, 0] <= x) & (x <= boxes[:, 1]) & (boxes[:, 2] <= y) & (y <= boxes[:, 3]))
            assert set(np.flatnonzero(reach)) <= set(listed.tolist())


def test_big_shapes_skip_the_index():
    boxes = np.array([[0.0, 1000.0, 0.0, 1000.0]] * 100)
    assert kernel_tiling.tile_index(boxes, 1000) is None
