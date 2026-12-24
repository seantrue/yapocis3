#  Copyright Sean D. True and Swapwizard LLC (c) 2011-2026.
"""Strips: atlas cells bent along paths, each stroke a textured strip of quads, sampled
bilinearly and painted in its own colour (``Graphics4.strips``, the ``strips`` kernel).

The variation of ``yapocis.lib.stamps`` for strokes that follow a curve. A strip is a run of
consecutive rows ``(stroke, x, y, dx, dy, size, cell, u)`` with the same ``stroke``:

- ``x, y``: the point of the stroke's centre line (the cell's middle row) where texel column
  ``u`` lies, in pixels (x = column, y = row);
- ``dx, dy``: the direction the cell's columns run there (any length but 0; the cell's rows
  run along the normal (-dy, dx), as in a stamp);
- ``size``: the pixels the cell's width (its columns) spans there, as a stamp's;
- ``cell``: which of the atlas's cells (the stroke's first row's is used);
- ``u``: the texel column, increasing along the strip; -1 to side covers the whole cell.

The atlas is ``(cells, rows, cols)``, as ``yapocis.lib.stamps`` describes: below ``side`` is
the cell's width, cols, and ``rows`` its height (the same as ``side`` when left out).

A stamp ``(x, y, dx, dy, size, cell)`` is the strip of two rows at u = -1 and u = side,
placed (side + 1) / 2 texels apart along (dx, dy) about (x, y); more rows bend it.

Between two rows the strip is a quad from the cell's first inked row to its last (a texel
beyond each, the bilinear ramp), split along its diagonal into two triangles. The host maps
each pixel to texel coordinates affinely per triangle, in float64 with ``*``, ``+``, ``-``,
``/`` and ``sqrt`` only (correctly rounded everywhere), rounded to float32, so the Rust port
(yapocis-rs ``lib::strips``) computes the same bits. In the kernel a pixel takes the first
triangle's map; past its diagonal, the second's. A stroke's coverage at a pixel is the
largest its quads give (where a bend folds the strip, or two quads meet, nothing is inked
twice), laid "over" the image at the stroke's opacity, stroke after stroke, in order.
"""

from __future__ import annotations

import numpy as np

#: floats a stroke in the kernel: first quad, quads, cell
STROKE_WIDTH = 3
#: floats a quad in the kernel (``quad_records``)
QUAD_WIDTH = 24
#: texels a quad reaches past its ends along u, so neighbouring quads overlap, not gap
U_SLACK = 1e-3
#: the largest quad index a float32 holds exactly
MAX_QUADS = 1 << 24


def as_points(points) -> np.ndarray:
    """The strip rows as an (n, 8) float64 array."""
    pt = np.asarray(points, np.float64)
    if pt.size == 0:
        return pt.reshape(0, 8)
    if pt.ndim != 2 or pt.shape[1] != 8:
        raise ValueError(f"strips: rows of stroke, x, y, dx, dy, size, cell, u, not {pt.shape}")
    return pt


def stroke_runs(points) -> list[tuple[int, int]]:
    """(start, stop) of each stroke's rows: runs of the same ``stroke`` value, in order."""
    pt = as_points(points)
    if len(pt) == 0:
        return []
    s = pt[:, 0]
    cut = np.flatnonzero(s[1:] != s[:-1]) + 1
    starts = np.concatenate([[0], cut])
    stops = np.concatenate([cut, [len(pt)]])
    return list(zip(starts.tolist(), stops.tolist(), strict=True))


def ink_rows(atlas: np.ndarray) -> np.ndarray:
    """Each cell's (lo, hi): its first and last rows holding any ink, a texel further each
    way (where the bilinear ramp ends), within -1 .. rows. A blank cell gets (nan, nan)."""
    at = np.asarray(atlas)
    side = at.shape[1]                                 # the cell's rows
    inked = (at > 0).any(axis=2)                       # (cells, rows)
    out = np.full((len(at), 2), np.nan)
    for c in range(len(at)):
        rows = np.flatnonzero(inked[c])
        if len(rows):
            out[c] = (max(-1.0, rows[0] - 1.0), min(float(side), rows[-1] + 1.0))
    return out


def _corners(rows, v, h, side):
    """The picture points of texel (each row's u, v): the row's point plus (v - h) texels
    along its normal (-dy, dx). ``rows`` (n, 8), ``v`` (n,); ``h`` the cell's middle row,
    ``side`` its width in texels (a texel is size / side pixels)."""
    x, y, dx, dy, size = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5]
    norm = np.sqrt(dx * dx + dy * dy)
    k = size / side
    off = (v - h) * k
    return x + off * (-dy / norm), y + off * (dx / norm)


def _affine(pa, pb, pc, ta, tb, tc, anchor):
    """The map from picture (x, y) to texel (u, v) taking pa, pb, pc to ta, tb, tc: the
    matrix m (u row then v row, x column then y column) and the texel c at ``anchor``. Each
    argument a pair of arrays (or scalars), elementwise."""
    e1x, e1y = pb[0] - pa[0], pb[1] - pa[1]
    e2x, e2y = pc[0] - pa[0], pc[1] - pa[1]
    det = e1x * e2y - e2x * e1y
    # P^-1 = [[e2y, -e2x], [-e1y, e1x]] / det; m = T P^-1, T's columns tb - ta, tc - ta
    i00, i01, i10, i11 = e2y / det, -e2x / det, -e1y / det, e1x / det
    f1u, f1v = tb[0] - ta[0], tb[1] - ta[1]
    f2u, f2v = tc[0] - ta[0], tc[1] - ta[1]
    mu0, mu1 = f1u * i00 + f2u * i10, f1u * i01 + f2u * i11
    mv0, mv1 = f1v * i00 + f2v * i10, f1v * i01 + f2v * i11
    ax, ay = anchor[0] - pa[0], anchor[1] - pa[1]
    cu = ta[0] + (mu0 * ax + mu1 * ay)
    cv = ta[1] + (mv0 * ax + mv1 * ay)
    return (mu0, mu1, mv0, mv1), (cu, cv)


def quad_records(points, atlas_or_rows, side: int, xy: bool, rows: int | None = None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The kernel's arrays: ``strokes`` (one row a stroke: first quad, quads, cell; float32),
    ``quads`` (``QUAD_WIDTH`` floats a quad, float32) and each stroke's box in the kernel's
    axes, [lo0, hi0, lo1, hi1] (``kernel_tiling``'s layout; a stroke with no quads gets a box
    off the image).

    ``atlas_or_rows``: the atlas (cells, rows, side), or ``ink_rows`` of it. ``side``: the
    cell's width in texels; ``rows``: its height (the atlas's when one is given, else
    ``side``). ``xy``: the kernel's axes are (column, row) (CUDA); else (row, column) (OpenCL,
    Metal, numbax).

    A quad: p0, p1 (its first corner, in the kernel's axes); the first triangle's map
    a00, a01, a10, a11, c0, c1 (texel u = a00 d0 + a01 d1 + c0, v = a10 d0 + a11 d1 + c1,
    d the pixel minus p); the second's, the same six; u_lo, u_hi (its texel columns),
    du_inv (1 / its texel width), v_lo, v_hi (the ink rows), dv_inv; its box lo0, hi0, lo1,
    hi1 in the kernel's axes. A pixel uses the first map when
    (u - u_lo) du_inv + (v - v_lo) dv_inv <= 1 by it, else the second's, and is in the quad
    when that map's u is within u_lo - ``U_SLACK`` .. u_hi + ``U_SLACK`` and its v within
    v_lo .. v_hi (and the cell's -1 .. side by -1 .. rows).

    A quad joins rows i and i + 1 of a stroke whose rows are all finite, whose cell is one of
    the atlas's with ink, and that has two rows or more, where u increases from row i to
    i + 1 and both triangles' maps are finite. Every quad is computed at once, elementwise in
    float64 with the operations in the same order as one at a time (the Rust port's order):
    the same bits."""
    pt = as_points(points)
    rows_of = np.asarray(atlas_or_rows, np.float64)
    if rows_of.ndim == 3:
        if rows is None:
            rows = rows_of.shape[1]
        rows_of = ink_rows(rows_of)
    cells = len(rows_of)
    h = ((side if rows is None else rows) - 1) / 2.0
    runs = np.asarray(stroke_runs(pt), np.int64).reshape(-1, 2)
    nstrokes = len(runs)
    starts, stops = runs[:, 0], runs[:, 1]
    cell = pt[starts, 6] if nstrokes else np.zeros(0)
    # each stroke: drawable at all?
    ok = stops - starts >= 2
    if nstrokes:
        ok &= np.logical_and.reduceat(np.isfinite(pt).all(axis=1), starts)
    with np.errstate(invalid="ignore"):
        ok &= (cell >= 0) & (cell < cells)
    ci = np.where(ok, cell, 0).astype(np.int64)
    if cells:
        ok &= np.isfinite(rows_of[np.minimum(ci, cells - 1)]).all(axis=1)
    # quads: row i and i + 1 of a drawable stroke with u increasing
    stroke_of = np.repeat(np.arange(nstrokes), stops - starts)
    i = np.flatnonzero(ok[stroke_of[:-1]] & (stroke_of[:-1] == stroke_of[1:])) \
        if len(pt) > 1 else np.zeros(0, np.int64)
    with np.errstate(invalid="ignore"):
        i = i[pt[i + 1, 7] > pt[i, 7]]
    s = stroke_of[i]
    ra, rb = pt[i], pt[i + 1]
    ua, ub = ra[:, 7], rb[:, 7]
    vlo, vhi = rows_of[ci[s], 0], rows_of[ci[s], 1]
    with np.errstate(all="ignore"):
        pa = _corners(ra, vlo, h, side)
        pb = _corners(rb, vlo, h, side)
        pc = _corners(ra, vhi, h, side)
        pd = _corners(rb, vhi, h, side)
        ta, tb, tc, td = (ua, vlo), (ub, vlo), (ua, vhi), (ub, vhi)
        m1, c1 = _affine(pa, pb, pc, ta, tb, tc, pa)
        m2, c2 = _affine(pb, pd, pc, tb, td, tc, pa)
        keep = np.isfinite(np.column_stack([*m1, *m2])).all(axis=1) if len(i) else \
            np.zeros(0, bool)
        xs = np.column_stack([pa[0], pb[0], pc[0], pd[0]])[keep]
        ys = np.column_stack([pa[1], pb[1], pc[1], pd[1]])[keep]
        margin = 2.0 + 1e-5 * (np.abs(xs).max(axis=1, initial=0.0)
                               + np.abs(ys).max(axis=1, initial=0.0))
        bx = (xs.min(axis=1, initial=np.inf) - margin, xs.max(axis=1, initial=-np.inf) + margin)
        by = (ys.min(axis=1, initial=np.inf) - margin, ys.max(axis=1, initial=-np.inf) + margin)
    s = s[keep]
    pick = lambda t: tuple(np.asarray(a)[keep] for a in t)  # noqa: E731
    m1, c1, m2, c2 = pick(m1), pick(c1), pick(m2), pick(c2)
    pa = pick(pa)
    ua, ub, vlo, vhi = ua[keep], ub[keep], vlo[keep], vhi[keep]
    if xy:
        p = (pa[0], pa[1])
        a1, a2 = m1, m2                                   # (u: x, y), (v: x, y)
        box = (*bx, *by)
    else:
        p = (pa[1], pa[0])
        a1 = (m1[1], m1[0], m1[3], m1[2])                 # d0 is the row (y)
        a2 = (m2[1], m2[0], m2[3], m2[2])
        box = (*by, *bx)
    with np.errstate(divide="ignore"):
        q = np.column_stack([*p, *a1, *c1, *a2, *c2, ua, ub, 1.0 / (ub - ua),
                             vlo, vhi, 1.0 / (vhi - vlo), *box]).reshape(-1, QUAD_WIDTH)
    if len(q) >= MAX_QUADS:
        raise ValueError(f"strips: at most {MAX_QUADS - 1} quads, not {len(q)}")
    count = np.bincount(s, minlength=nstrokes)
    first = np.cumsum(count) - count
    strokes = np.column_stack([first, count, np.where(np.isfinite(cell), cell, -1.0)])
    boxes = np.tile([-10.0, -9.0, -10.0, -9.0], (nstrokes, 1))
    has = count > 0
    if has.any():
        at = first[has]
        boxes[has] = np.column_stack([np.minimum.reduceat(box[0], at),
                                      np.maximum.reduceat(box[1], at),
                                      np.minimum.reduceat(box[2], at),
                                      np.maximum.reduceat(box[3], at)])
    return (strokes.reshape(-1, STROKE_WIDTH).astype(np.float32), q.astype(np.float32),
            boxes.reshape(-1, 4))


def strips_from_stamps(stamps, side: int, samples: int = 2) -> np.ndarray:
    """Each stamp ``(x, y, dx, dy, size, cell)`` as a straight strip of ``samples`` rows
    (at least 2), u from -1 to side, stroke k for stamp k: drawn with ``strips``, the same
    picture as ``stamps`` draws, to float32 rounding."""
    st = np.asarray(stamps, np.float64).reshape(-1, 6)
    samples = max(2, int(samples))
    us = np.linspace(-1.0, float(side), samples)
    h = (side - 1) / 2.0
    out = np.empty((len(st) * samples, 8))
    for k, (x, y, dx, dy, size, cell) in enumerate(st):
        norm = np.sqrt(dx * dx + dy * dy)
        step = size / side
        rows = out[k * samples:(k + 1) * samples]
        rows[:, 0] = k
        rows[:, 1] = x + (us - h) * step * (dx / norm)
        rows[:, 2] = y + (us - h) * step * (dy / norm)
        rows[:, 3], rows[:, 4], rows[:, 5], rows[:, 6] = dx, dy, size, cell
        rows[:, 7] = us
    return out
