#  Copyright Sean D. True and Swapwizard LLC (c) 2011-2026.
"""Screen tiles for the shape kernels: each pixel tests only the shapes that can reach it.

The shape kernels (``lines``, ``rects``, ``circles``, ``triangles``, ``mesh_triangles``,
``ellipses``) run one work item per pixel, and each loops over every shape. With many small
shapes (a pointillist painting's 400,000 triangles) nearly all of that loop is wasted work.
A tiled kernel gets, with the same shape arrays, an index of which shapes can reach each square
tile of pixels, in drawing order; a pixel loops over its tile's list.

**The same pixels, bit for bit.** A tile's list holds every shape whose box, wider than the
pixels the kernel can change with it, touches the tile, in the order they were given. So every pixel meets the shapes that draw it, in the same order, and
computes the same arithmetic: the tiled kernel is the plain kernel's source text with only its
loop header changed (``tiled_ocl``, ``tiled_metal``, ``tiled_cuda`` derive it, as Mako block
filters in the backends' ``graphics.mako`` and ``graphics4.mako``). A shape that could change
pixels beyond any box (non-finite values, see ``shape_boxes``) goes in every tile.

One exception, for antialiased circles and ellipses only: the plain kernels blend every pixel
of the image with such a shape, by a weight of exactly 0 outside its edge, which leaves a
finite pixel as it was but turns a pixel of -0.0 into +0.0 and an infinite one into NaN. The
tiled kernels skip that blend beyond the shape's box, so pixels holding -0.0 or ±inf before
the draw can differ there (-0.0 for +0.0, inf for NaN). Every finite pixel is the same.

Index layout (two int32 arrays):

- ``tiles``: ``[tile_size, tile_count, start_0, ..., start_{tile_count**2}]``. Tiles form a
  square grid ``tile_count`` on a side covering the image's longer dimension, so it serves
  either pixel order (OpenCL and Metal index pixels (row, col), CUDA (col, row)). Tile
  ``(x // tile_size) * tile_count + (y // tile_size)`` lists ``items[start_t:start_{t+1}]``.
- ``items``: shape indices into the kernel's arrays.
"""

from __future__ import annotations

import re

import numpy as np

#: pixels on a tile's side
TILE_SIZE = 16
#: use the tiled kernel only from this many shapes (below, the plain one is as quick)
MIN_SHAPES = 64
#: shapes drawn per dispatch: a pixel's colour is kept in the image between chunks
CHUNK_SHAPES = 16384
#: the most entries an index may hold for shapes costly to test at a pixel (``stamps``: an
#: affine map and a bilinear atlas sample; ``strips``: that for every quad of a stroke), where
#: tiles pay however many tiles each shape reaches (64 MB of int32)
MAX_COSTLY_ITEMS = 1 << 24


# --- the index -------------------------------------------------------------------------------


def shape_boxes(coords: np.ndarray, shape: str, widths=None, aa_widths=None,
                colors=None) -> np.ndarray:
    """Each shape's box in the kernel's coordinates, ``(n, 4)`` float64: lo0, hi0, lo1, hi1.

    ``coords`` are in kernel order (first component against the kernel's ``point.x``). The box
    holds every pixel the kernel can change, widened by one more pixel (and a relative margin
    for circles and ellipses) for float32 rounding in the kernel:

    - ``triangles``, ``mesh_triangles``: the kernel's skip box, the corners' box widened by 1;
    - ``lines``: by half the width + 0.5, the antialiased edge and 1;
    - ``rects``: the rectangle (the kernel changes only pixels inside it);
    - ``circles``: the centre ± |radius| + the antialiased edge;
    - ``ellipses``: the centre ± |axis| (+ twice the antialiased edge, which reaches
      ``axis * aa / mean axis`` beyond it).

    A NaN box puts the shape in every tile. That is the case for any non-finite value, and,
    since an antialiased circle or ellipse blends every pixel of the image (by a weight of
    exactly 0 outside its edge), for such a shape with a non-finite colour (which makes that
    blend NaN) and for an antialiased ellipse whose axes are not both positive (whose edge
    weight is then not 0 far away).
    """
    c = np.asarray(coords, dtype=np.float64)
    n = len(c)
    aa = np.zeros(n) if aa_widths is None else np.asarray(aa_widths, np.float64).reshape(n)
    aa_on = np.where(np.isnan(aa), np.nan, np.maximum(aa, 0.0))
    if shape in ("triangles", "mesh_triangles", "lines", "rects"):
        first, second = c[:, 0::2], c[:, 1::2]
        if shape == "lines":
            reach = np.asarray(widths, np.float64) * 0.5 + 0.5 + aa_on + 1.0
        elif shape == "rects":
            reach = np.zeros(n)
        else:
            reach = np.full(n, 1.0)
        reach = (reach + 1.0)[:, None]
        reach0 = reach1 = reach
    elif shape in ("circles", "ellipses"):
        first, second = c[:, 0:1], c[:, 1:2]
        if shape == "circles":
            r0 = r1 = np.abs(c[:, 2])
            edge = aa_on
        else:
            r0, r1 = np.abs(c[:, 2]), np.abs(c[:, 3])
            edge = 2.0 * aa_on
            bad = (aa > 0) & ~((c[:, 2] > 0) & (c[:, 3] > 0))
            edge = np.where(bad, np.nan, edge)
        if colors is not None:
            col = np.asarray(colors, np.float64).reshape(n, -1)
            edge = np.where((aa > 0) & ~np.isfinite(col).all(1), np.nan, edge)
        margin = 2.0 + 1e-5 * (np.abs(first[:, 0]) + np.abs(second[:, 0]) + r0 + r1)
        reach0 = (r0 + edge + margin)[:, None]
        reach1 = (r1 + edge + margin)[:, None]
    else:
        raise ValueError(f"no tiling for {shape}")
    with np.errstate(invalid="ignore"):
        return np.column_stack(
            [first.min(1) - reach0[:, 0], first.max(1) + reach0[:, 0],
             second.min(1) - reach1[:, 0], second.max(1) + reach1[:, 0]])


def tile_index(boxes: np.ndarray, extent: int, tile_size: int = TILE_SIZE,
               max_items: int | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """``(tiles, items)`` for shapes with ``boxes`` (``shape_boxes``) on an image whose longer
    side is ``extent`` pixels, or None when the index would hold more than ``max_items``
    entries (default 8 per shape plus 2 per tile: big shapes gain nothing from tiles)."""
    n = len(boxes)
    count = max(1, -(-int(extent) // tile_size))
    ntiles = count * count
    limit = 8 * n + 2 * ntiles if max_items is None else max_items
    finite = np.isfinite(boxes).all(axis=1)
    b = np.where(finite[:, None], boxes, 0.0)
    lo0 = np.floor(b[:, 0] / tile_size)
    hi0 = np.floor(b[:, 1] / tile_size)
    lo1 = np.floor(b[:, 2] / tile_size)
    hi1 = np.floor(b[:, 3] / tile_size)
    # a non-finite shape goes everywhere; a shape off the image nowhere
    lo0 = np.where(finite, np.clip(lo0, 0, count - 1), 0).astype(np.int64)
    lo1 = np.where(finite, np.clip(lo1, 0, count - 1), 0).astype(np.int64)
    off = finite & ((hi0 < 0) | (hi1 < 0) | (b[:, 0] >= extent) | (b[:, 2] >= extent))
    hi0 = np.where(finite, np.clip(hi0, 0, count - 1), count - 1).astype(np.int64)
    hi1 = np.where(finite, np.clip(hi1, 0, count - 1), count - 1).astype(np.int64)
    span0 = np.where(off, 0, hi0 - lo0 + 1)
    span1 = np.where(off, 0, hi1 - lo1 + 1)
    per = span0 * span1
    total = int(per.sum())
    if total > limit:
        return None
    shape_of = np.repeat(np.arange(n, dtype=np.int64), per)
    # the k-th tile of shape s: k = r * span1 + q
    first = np.cumsum(per) - per
    k = np.arange(total, dtype=np.int64) - np.repeat(first, per)
    s1 = span1[shape_of]
    t0 = lo0[shape_of] + k // np.maximum(s1, 1)
    t1 = lo1[shape_of] + k % np.maximum(s1, 1)
    tile = t0 * count + t1
    order = np.argsort(tile, kind="stable")      # stable: drawing order within a tile
    items = shape_of[order].astype(np.int32)
    starts = np.zeros(ntiles + 1, dtype=np.int64)
    np.cumsum(np.bincount(tile, minlength=ntiles), out=starts[1:])
    tiles = np.concatenate([[tile_size, count], starts]).astype(np.int32)
    return tiles, items


def chunks(n: int, size: int = CHUNK_SHAPES):
    """Slices of ``range(n)`` of at most ``size`` shapes, in order."""
    for start in range(0, n, size):
        yield slice(start, min(n, start + size))


# --- the kernels ---------------------------------------------------------------------------

_NAME = re.compile(r"\bvoid\s+(\w+)\s*\(")
_LOOP = re.compile(r"for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)\s*;\s*\1\s*\+\+\s*\)\s*\{")
_LOAD = re.compile(r"\*(\w+)\+\+")
_METAL_BUFFER = re.compile(r"\[\[\s*buffer\((\d+)\)\s*\]\]")
_METAL_THREAD = re.compile(r"\n(\s*)uint\s+i\s*\[\[\s*thread_position_in_grid\s*\]\]")


def _tile_loop(text: str) -> str:
    """The kernel's shape loop replaced by a loop over its pixel's tile: each item moves the
    shape pointers to the item's shape, and the loop body's loads (``*coords++``, …) read it."""
    loops = list(_LOOP.finditer(text))
    if len(loops) != 1:
        raise ValueError(f"tiling: expected one shape loop, found {len(loops)}")
    loop = loops[0]
    var = loop.group(1)
    body = text[loop.end():]
    if re.search(rf"\b{var}\b", body):
        raise ValueError(f"tiling: the loop body uses its counter {var}")
    if not (re.search(r"\bint\s+x\s*=", text[:loop.start()])
            and re.search(r"\bint\s+y\s*=", text[:loop.start()])):
        raise ValueError("tiling: the kernel names its pixel int x, int y before the loop")
    strides: dict[str, int] = {}
    for m in _LOAD.finditer(body):
        strides[m.group(1)] = strides.get(m.group(1), 0) + 1
    if not strides:
        raise ValueError("tiling: no *pointer++ loads in the loop")
    indent = re.search(r"([ \t]*)$", text[:loop.start()]).group(1)
    inner = indent + "    "
    seek = "".join(
        f"{inner}{p} += {s} * (shape_ - at_);\n" if s > 1 else f"{inner}{p} += shape_ - at_;\n"
        for p, s in strides.items())
    head = (
        "int tile_size_ = tiles[0];\n"
        f"{indent}int tile_count_ = tiles[1];\n"
        f"{indent}int tile_ = (x / tile_size_) * tile_count_ + (y / tile_size_);\n"
        f"{indent}int item_end_ = tiles[3 + tile_];\n"
        f"{indent}int at_ = 0;\n"
        f"{indent}for (int item_ = tiles[2 + tile_]; item_ < item_end_; item_++) {{\n"
        f"{inner}int shape_ = items[item_];\n"
        f"{seek}"
        f"{inner}at_ = shape_ + 1;")
    return text[:loop.start()] + head + text[loop.end():]


def _renamed(text: str) -> str:
    m = _NAME.search(text)
    if not m:
        raise ValueError("tiling: no kernel name")
    return text[:m.start(1)] + m.group(1) + "_tiled" + text[m.end(1):]


def _c_params(text: str) -> str:
    """OpenCL and CUDA: ``tiles`` and ``items`` after the kernel's last parameter."""
    m = _NAME.search(text)
    close = text.index(")", m.end())
    return text[:close] + ", READONLY int *tiles, READONLY int *items" + text[close:]


def _both(text: str, tiled: str) -> str:
    return text + "\n" + tiled


def tiled_ocl(text: str) -> str:
    """Mako block filter: the OpenCL kernel, then its ``_tiled`` twin."""
    return _both(text, _tile_loop(_c_params(_renamed(text))))


def tiled_cuda(text: str) -> str:
    """Mako block filter: the CUDA kernel, then its ``_tiled`` twin."""
    return _both(text, _tile_loop(_c_params(_renamed(text))))


def tiled_metal(text: str) -> str:
    """Mako block filter: the Metal kernel, then its ``_tiled`` twin (``tiles`` and ``items``
    in the two buffers after the kernel's last)."""
    tiled = _renamed(text)
    last = max(int(b) for b in _METAL_BUFFER.findall(tiled))
    m = _METAL_THREAD.search(tiled)
    if not m:
        raise ValueError("tiling: no thread_position_in_grid parameter")
    pad = m.group(1)
    tiled = (tiled[:m.start()]
             + f"\n{pad}const device int *tiles [[ buffer({last + 1}) ]],"
             + f"\n{pad}const device int *items [[ buffer({last + 2}) ]],"
             + tiled[m.start():])
    return _both(text, _tile_loop(tiled))
