#  Copyright Sean D. True and Swapwizard LLC (c) 2011-2026.
"""Stamps: coverage masks from an atlas, each turned, scaled and placed at a sub-pixel centre,
sampled bilinearly and painted in its own colour (``Graphics4.stamps``, the ``stamps`` kernel).

A stamp is a row ``(x, y, dx, dy, size, cell)``:

- ``x, y``: its centre in pixels (x = column, y = row), anywhere, not only at pixel centres;
- ``dx, dy``: the direction the cell's columns run in the picture (any length but 0; a
  direction, not an angle, so no trigonometry is needed and the result ports exactly);
- ``size``: the pixels the cell's width (its columns) spans: the cell is drawn size pixels
  along (dx, dy) and size x rows / cols across, a size x size square when its cells are square;
- ``cell``: which of the atlas's cells.

The atlas is ``(cells, rows, cols)`` float32 coverage, 0..1, row-major: every cell the same
shape, square (``(cells, side, side)``) or not (a long stroke in a cell as wide as it needs).
Texel (r, c) sits at cell coordinates (c, r); the cell's centre is ((cols - 1) / 2,
(rows - 1) / 2), and a texel fades to 0 over one texel beyond the cell's edge. Texels are
square in the picture, size / cols pixels each. In the functions below ``side`` is the cell's
width, cols, and ``rows`` its height where that matters (the same as ``side`` when left out).

The host computes each stamp's affine map from kernel pixel to atlas texel in float64 with
``sqrt``, ``*`` and ``/`` only (correctly rounded everywhere), then rounds it to float32: the
Rust port (yapocis-rs ``lib::stamps``) computes the same bits.
"""

from __future__ import annotations

import numpy as np

#: floats a stamp in the kernel: p0, p1, a00, a01, a10, a11, cell
KERNEL_WIDTH = 7
#: sqrt(2), as float64 (the half-diagonal of a unit square is SQRT2 / 2)
SQRT2 = 1.4142135623730951


def as_stamps(stamps) -> np.ndarray:
    """The stamps as an (n, 6) float64 array."""
    st = np.asarray(stamps, np.float64)
    if st.size == 0:
        return st.reshape(0, 6)
    if st.ndim != 2 or st.shape[1] != 6:
        raise ValueError(f"stamps: rows of x, y, dx, dy, size, cell, not {st.shape}")
    return st


def stamp_transforms(stamps, side: int, xy: bool) -> np.ndarray:
    """Each stamp's kernel row (p0, p1, a00, a01, a10, a11, cell), float32. The kernel's texel
    column is a00 * d0 + a01 * d1 + (side - 1) / 2 and its row a10 * d0 + a11 * d1 +
    (rows - 1) / 2, with d the kernel pixel minus (p0, p1); ``side`` is the cell's width in
    texels (the map does not depend on its height). ``xy``: the kernel's axes are (column, row) (CUDA);
    else (row, column) (OpenCL, Metal, numbax).

    In picture terms, with c, s the unit direction and k = side / size texels a pixel:
    texel column (c (X - x) + s (Y - y)) k, texel row (-s (X - x) + c (Y - y)) k. A stamp with
    no direction (dx = dy = 0), size 0 or a non-finite value gets a non-finite map, which the
    kernel draws nowhere."""
    st = as_stamps(stamps)
    x, y, dx, dy, size, cell = (st[:, j] for j in range(6))
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = np.sqrt(dx * dx + dy * dy)
        c = dx / norm
        s = dy / norm
        k = float(side) / size
        ck = c * k
        sk = s * k
    out = np.empty((len(st), KERNEL_WIDTH), np.float64)
    if xy:
        out[:, 0], out[:, 1] = x, y
        out[:, 2], out[:, 3], out[:, 4], out[:, 5] = ck, sk, -sk, ck
    else:
        out[:, 0], out[:, 1] = y, x
        out[:, 2], out[:, 3], out[:, 4], out[:, 5] = sk, ck, ck, -sk
    out[:, 6] = cell
    return out.astype(np.float32)


def stamp_boxes(stamps, side: int, xy: bool, rows: int | None = None) -> np.ndarray:
    """Each stamp's box in the kernel's axes, [lo0, hi0, lo1, hi1] (``kernel_tiling``'s
    layout): every pixel whose texel lies within the cell and its one-texel ramp, at most
    size (longer + 1) / (2 side) from the centre along each cell axis (longer: the larger of
    the cell's ``side`` columns and ``rows``), so within sqrt(2) times that of it, widened by
    2 pixels and a relative margin for float32 rounding. For a long cell that is a square
    about its length: up to sqrt(2) wider than its turned rectangle needs. A stamp with a
    non-finite value gets a NaN box (every tile)."""
    st = as_stamps(stamps)
    x, y, size = st[:, 0], st[:, 1], st[:, 4]
    p0, p1 = (x, y) if xy else (y, x)
    longer = float(max(side, side if rows is None else rows))
    reach = np.abs(size) * (longer + 1.0) / (2.0 * float(side)) * SQRT2
    reach = reach + 2.0 + 1e-5 * (np.abs(p0) + np.abs(p1) + np.abs(size))
    boxes = np.stack([p0 - reach, p0 + reach, p1 - reach, p1 + reach], axis=1)
    bad = ~np.isfinite(st).all(axis=1)
    boxes[bad] = np.nan
    return boxes
