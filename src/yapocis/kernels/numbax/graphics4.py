from __future__ import annotations

import numpy as np

try:
    from numba import njit

    HAVE_NUMBA = True
except Exception:  # pragma: no cover - fallback
    HAVE_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore
        def _wrap(f):
            return f

        return _wrap


@njit(cache=True, fastmath=True)
def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    """Smooth Hermite interpolation between 0 and 1."""
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


@njit(cache=True, fastmath=True)
def _blend_rgba(dst: np.ndarray, x: int, y: int, rgba: np.ndarray):
    if 0 <= y < dst.shape[0] and 0 <= x < dst.shape[1]:
        # Porter-Duff "over", as the OCL/Metal kernels compute it
        alpha_src = rgba[3]
        dst[y, x, 0] = rgba[0] * alpha_src + dst[y, x, 0] * (1.0 - alpha_src)
        dst[y, x, 1] = rgba[1] * alpha_src + dst[y, x, 1] * (1.0 - alpha_src)
        dst[y, x, 2] = rgba[2] * alpha_src + dst[y, x, 2] * (1.0 - alpha_src)
        dst[y, x, 3] = alpha_src + dst[y, x, 3] * (1.0 - alpha_src)


@njit(cache=True, fastmath=True)
def _draw_line_rgba(
    img: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    width: float,
    aa_width: float,
    rgba: np.ndarray,
):
    xmin = int(max(0, min(x0, x1) - width - aa_width - 1))
    xmax = int(min(img.shape[1] - 1, max(x0, x1) + width + aa_width + 1))
    ymin = int(max(0, min(y0, y1) - width - aa_width - 1))
    ymax = int(min(img.shape[0] - 1, max(y0, y1) + width + aa_width + 1))
    vx = x1 - x0
    vy = y1 - y0
    seg2 = vx * vx + vy * vy + 1e-20
    # Same rule as the OCL/Metal/CUDA lines kernels: cover width/2 + 0.5 px either side,
    # only alongside the segment (flat ends), strict inequality for hard edges
    threshold = width * 0.5 + 0.5
    thr2 = threshold * threshold
    for y in range(ymin, ymax + 1):
        for x in range(xmin, xmax + 1):
            wx = x - x0
            wy = y - y0
            t = (wx * vx + wy * vy) / seg2
            if t < 0.0 or t > 1.0:
                continue
            dx = x - (x0 + t * vx)
            dy = y - (y0 + t * vy)
            dist2 = dx * dx + dy * dy

            if aa_width > 0.0:
                # Anti-aliased edge
                dist = np.sqrt(dist2)
                edge_outer = threshold + aa_width
                edge_inner = threshold - aa_width
                blend_t = _smoothstep(edge_outer, edge_inner, dist)
                if blend_t > 0.0:
                    # Create anti-aliased color with modulated alpha
                    aa_rgba = rgba.copy()
                    aa_rgba[3] *= blend_t
                    _blend_rgba(img, x, y, aa_rgba)
            else:
                # Hard edge (original behavior)
                if dist2 < thr2:
                    _blend_rgba(img, x, y, rgba)


@njit(cache=True, fastmath=True)
def _draw_rect_rgba(
    img: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    aa_width: float,
    rgba: np.ndarray,
):
    # Float edges, as the OCL/Metal/CUDA rects kernels use them; antialiasing fades
    # inward from them, so only pixels inside are drawn
    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)
    xmin_draw = max(0, int(np.ceil(xmin)))
    xmax_draw = min(img.shape[1] - 1, int(np.floor(xmax)))
    ymin_draw = max(0, int(np.ceil(ymin)))
    ymax_draw = min(img.shape[0] - 1, int(np.floor(ymax)))

    if xmin_draw > xmax_draw or ymin_draw > ymax_draw:
        return

    for y in range(ymin_draw, ymax_draw + 1):
        for x in range(xmin_draw, xmax_draw + 1):
            inside = xmin <= x <= xmax and ymin <= y <= ymax

            if aa_width > 0.0 and inside:
                # Anti-aliased edges using distance to nearest edge
                dist_l = float(x) - xmin
                dist_r = xmax - float(x)
                dist_b = float(y) - ymin
                dist_t = ymax - float(y)
                edge_dist = min(min(dist_l, dist_r), min(dist_b, dist_t))

                blend_t = _smoothstep(0.0, aa_width, edge_dist)
                aa_rgba = rgba.copy()
                aa_rgba[3] *= blend_t
                _blend_rgba(img, x, y, aa_rgba)
            elif inside:
                _blend_rgba(img, x, y, rgba)


@njit(cache=True, fastmath=True)
def _draw_circle_rgba(
    img: np.ndarray, cx: float, cy: float, r: float, aa_width: float, rgba: np.ndarray
):
    xmin = int(max(0, cx - r - aa_width - 1))
    xmax = int(min(img.shape[1] - 1, cx + r + aa_width + 1))
    ymin = int(max(0, cy - r - aa_width - 1))
    ymax = int(min(img.shape[0] - 1, cy + r + aa_width + 1))
    for y in range(ymin, ymax + 1):
        dy = y - cy
        for x in range(xmin, xmax + 1):
            dx = x - cx
            dist = np.sqrt(dx * dx + dy * dy)

            if aa_width > 0.0:
                # Anti-aliased edge
                edge_outer = r + aa_width
                edge_inner = r - aa_width
                blend_t = _smoothstep(edge_outer, edge_inner, dist)
                if blend_t > 0.0:
                    aa_rgba = rgba.copy()
                    aa_rgba[3] *= blend_t
                    _blend_rgba(img, x, y, aa_rgba)
            else:
                # Hard edge (original behavior)
                if dist <= r:
                    _blend_rgba(img, x, y, rgba)


@njit(cache=True, fastmath=True)
def _edge(ax, ay, bx, by, px, py):
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax)


# Triangle fill rule, the same as the OCL/Metal/CUDA tri_inside: a pixel exactly on an
# edge shared by two triangles belongs to only one of them, so translucent fills are not
# blended twice along the seam. _tri_edge is exactly antisymmetric in (a, b): computed
# with the endpoints in a canonical order, so both triangles get opposite values.
@njit(cache=True, fastmath=True)
def _tri_edge(ax, ay, bx, by, px, py):
    swap = (bx < ax) or (bx == ax and by < ay)
    if swap:
        ax, ay, bx, by = bx, by, ax, ay
    v = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    return -v if swap else v


@njit(cache=True, fastmath=True)
def _tri_owns(dx, dy):
    # Same winding: a shared edge runs in opposite directions; exactly one owns it
    return dy > 0.0 or (dy == 0.0 and dx > 0.0)


@njit(cache=True, fastmath=True)
def _tri_inside(px, py, x1, y1, x2, y2, x3, y3):
    area = _tri_edge(x1, y1, x2, y2, x3, y3)
    if area == 0.0:
        return False
    s = 1.0 if area > 0.0 else -1.0  # normalise the winding
    e1 = s * _tri_edge(x1, y1, x2, y2, px, py)
    e2 = s * _tri_edge(x2, y2, x3, y3, px, py)
    e3 = s * _tri_edge(x3, y3, x1, y1, px, py)
    return (
        (e1 > 0.0 or (e1 == 0.0 and _tri_owns(s * (x2 - x1), s * (y2 - y1))))
        and (e2 > 0.0 or (e2 == 0.0 and _tri_owns(s * (x3 - x2), s * (y3 - y2))))
        and (e3 > 0.0 or (e3 == 0.0 and _tri_owns(s * (x1 - x3), s * (y1 - y3))))
    )


@njit(cache=True, fastmath=True)
def _dist_to_segment(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    """Compute distance from point (px, py) to line segment (a, b)."""
    pax = px - ax
    pay = py - ay
    bax = bx - ax
    bay = by - ay
    dot_ba = bax * bax + bay * bay
    if dot_ba == 0.0:
        return np.sqrt(pax * pax + pay * pay)
    h = max(0.0, min(1.0, (pax * bax + pay * bay) / dot_ba))
    dx = pax - h * bax
    dy = pay - h * bay
    return np.sqrt(dx * dx + dy * dy)


@njit(cache=True, fastmath=True)
def _draw_triangle_rgba(
    img: np.ndarray,
    x0,
    y0,
    x1,
    y1,
    x2,
    y2,
    aa_width: float,
    rgba: np.ndarray,
    mesh: bool,
):
    # Expand bounds for anti-aliasing
    if aa_width > 0.0:
        xmin = int(max(0, min(x0, x1, x2) - aa_width - 1))
        xmax = int(min(img.shape[1] - 1, max(x0, x1, x2) + aa_width + 1))
        ymin = int(max(0, min(y0, y1, y2) - aa_width - 1))
        ymax = int(min(img.shape[0] - 1, max(y0, y1, y2) + aa_width + 1))
    else:
        xmin = int(max(0, min(x0, x1, x2)))
        xmax = int(min(img.shape[1] - 1, max(x0, x1, x2)))
        ymin = int(max(0, min(y0, y1, y2)))
        ymax = int(min(img.shape[0] - 1, max(y0, y1, y2)))

    area = _edge(x0, y0, x1, y1, x2, y2)
    if area == 0:
        return
    for y in range(ymin, ymax + 1):
        for x in range(xmin, xmax + 1):
            if mesh:
                # Top-left fill rule, in (row, col) order as the OCL/Metal/CUDA
                # kernels see coordinates, so every backend picks the same owner
                inside = _tri_inside(float(y), float(x), y0, x0, y1, x1, y2, x2)
            else:
                # Inclusive edges: pixels on any edge are inside
                w0 = _edge(x1, y1, x2, y2, x, y)
                w1 = _edge(x2, y2, x0, y0, x, y)
                w2 = _edge(x0, y0, x1, y1, x, y)
                inside = (w0 >= 0 and w1 >= 0 and w2 >= 0) or (
                    w0 <= 0 and w1 <= 0 and w2 <= 0
                )

            if aa_width > 0.0 and inside:
                # Anti-aliased edges using distance to nearest edge
                dist1 = _dist_to_segment(
                    float(x), float(y), float(x0), float(y0), float(x1), float(y1)
                )
                dist2 = _dist_to_segment(
                    float(x), float(y), float(x1), float(y1), float(x2), float(y2)
                )
                dist3 = _dist_to_segment(
                    float(x), float(y), float(x2), float(y2), float(x0), float(y0)
                )
                edge_dist = min(min(dist1, dist2), dist3)

                blend_t = _smoothstep(0.0, aa_width, edge_dist)
                aa_rgba = rgba.copy()
                aa_rgba[3] *= blend_t
                _blend_rgba(img, x, y, aa_rgba)
            elif inside:
                # Hard edge (original behavior)
                _blend_rgba(img, x, y, rgba)


@njit(cache=True, fastmath=True)
def _draw_ellipse_rgba(
    img: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    aa_width: float,
    rgba: np.ndarray,
):
    # Expand bounds for anti-aliasing
    if aa_width > 0.0:
        xmin = int(max(0, cx - rx - aa_width - 1))
        xmax = int(min(img.shape[1] - 1, cx + rx + aa_width + 1))
        ymin = int(max(0, cy - ry - aa_width - 1))
        ymax = int(min(img.shape[0] - 1, cy + ry + aa_width + 1))
    else:
        xmin = int(max(0, cx - rx - 1))
        xmax = int(min(img.shape[1] - 1, cx + rx + 1))
        ymin = int(max(0, cy - ry - 1))
        ymax = int(min(img.shape[0] - 1, cy + ry + 1))

    for y in range(ymin, ymax + 1):
        dy = float(y - cy)
        for x in range(xmin, xmax + 1):
            dx = float(x - cx)
            # Compute normalized distance
            delta_x = dx / rx
            delta_y = dy / ry
            d = np.sqrt(delta_x * delta_x + delta_y * delta_y)

            if aa_width > 0.0:
                # Anti-aliased edge using smoothstep
                # d < 1: inside, d = 1: on boundary, d > 1: outside
                avg_radius = (rx + ry) * 0.5
                dist_to_edge = (d - 1.0) * avg_radius
                edge_outer = aa_width
                edge_inner = -aa_width
                blend_t = _smoothstep(edge_outer, edge_inner, dist_to_edge)
                if blend_t > 0.0:
                    aa_rgba = rgba.copy()
                    aa_rgba[3] *= blend_t
                    _blend_rgba(img, x, y, aa_rgba)
            else:
                # Hard edge (original behavior)
                if d <= 1.0:
                    _blend_rgba(img, x, y, rgba)


def lines(
    width: int,
    height: int,
    a: np.ndarray,
    nelements: int,
    coords: np.ndarray,
    widths: np.ndarray,
    aa_widths: np.ndarray,
    colors: np.ndarray,
):
    for i in range(nelements):
        # Swap coords to match OCL/Metal column-major convention
        # coords are passed as (row1, col1, row2, col2)
        x0 = float(coords[i, 1])  # col1
        y0 = float(coords[i, 0])  # row1
        x1 = float(coords[i, 3])  # col2
        y1 = float(coords[i, 2])  # row2
        w = float(widths[i])
        aa_w = float(aa_widths[i])
        rgba = colors[i]
        _draw_line_rgba(a, x0, y0, x1, y1, w, aa_w, rgba)
    return a


def rects(
    width: int,
    height: int,
    a: np.ndarray,
    nelements: int,
    coords: np.ndarray,
    aa_widths: np.ndarray,
    colors: np.ndarray,
):
    for i in range(nelements):
        # Swap coords to match OCL/Metal column-major convention
        # coords are passed as (row1, col1, row2, col2)
        x0 = float(coords[i, 1])  # col1
        y0 = float(coords[i, 0])  # row1
        x1 = float(coords[i, 3])  # col2
        y1 = float(coords[i, 2])  # row2
        aa_w = float(aa_widths[i])
        rgba = colors[i]
        _draw_rect_rgba(a, x0, y0, x1, y1, aa_w, rgba)
    return a


def circles(
    width: int,
    height: int,
    a: np.ndarray,
    nelements: int,
    coords: np.ndarray,
    aa_widths: np.ndarray,
    colors: np.ndarray,
):
    for i in range(nelements):
        # Swap coords to match OCL/Metal column-major convention
        # coords are passed as (row, col, radius)
        cx = float(coords[i, 1])  # col
        cy = float(coords[i, 0])  # row
        r = float(coords[i, 2])
        aa_w = float(aa_widths[i])
        rgba = colors[i]
        _draw_circle_rgba(a, cx, cy, r, aa_w, rgba)
    return a


def _triangles(
    width: int,
    height: int,
    a: np.ndarray,
    nelements: int,
    coords: np.ndarray,
    aa_widths: np.ndarray,
    colors: np.ndarray,
    mesh: bool,
):
    for i in range(nelements):
        # Swap coords to match OCL/Metal column-major convention
        # coords are passed as (row1, col1, row2, col2, row3, col3)
        x0 = float(coords[i, 1])  # col1
        y0 = float(coords[i, 0])  # row1
        x1 = float(coords[i, 3])  # col2
        y1 = float(coords[i, 2])  # row2
        x2 = float(coords[i, 5])  # col3
        y2 = float(coords[i, 4])  # row3
        aa_w = float(aa_widths[i])
        rgba = colors[i]
        _draw_triangle_rgba(a, x0, y0, x1, y1, x2, y2, aa_w, rgba, mesh)
    return a


def triangles(width, height, a, nelements, coords, aa_widths, colors):
    """Triangles with inclusive edges: pixels on any edge are drawn."""
    return _triangles(width, height, a, nelements, coords, aa_widths, colors, False)


def mesh_triangles(width, height, a, nelements, coords, aa_widths, colors):
    """Triangles of a mesh, with a top-left fill rule: a pixel on an edge shared
    by two triangles belongs to only one, so translucent fills blend it once."""
    return _triangles(width, height, a, nelements, coords, aa_widths, colors, True)


def ellipses(
    width: int,
    height: int,
    a: np.ndarray,
    nelements: int,
    coords: np.ndarray,
    aa_widths: np.ndarray,
    colors: np.ndarray,
):
    for i in range(nelements):
        # Swap coords to match OCL/Metal column-major convention
        # coords are passed as (row, col, width, height)
        cx = float(coords[i, 1])  # col
        cy = float(coords[i, 0])  # row
        # OCL/Metal also swap width/height for ellipses
        rx = float(coords[i, 3])  # height (swapped to match OCL)
        ry = float(coords[i, 2])  # width (swapped to match OCL)
        aa_w = float(aa_widths[i])
        rgba = colors[i]
        _draw_ellipse_rgba(a, cx, cy, rx, ry, aa_w, rgba)
    return a


def composite(
    width: int,
    height: int,
    a: np.ndarray,
    nelements: int,
    coords: np.ndarray,
    pixels: np.ndarray,
    ipixels: np.ndarray,
    npixels: int,
):
    # coords: N x 4 (x,y,w,h), pixels: concatenated RGBA per pixel, ipixels: start index
    # In yapocis column-major convention:
    #   width = shape[0] = number of rows
    #   height = shape[1] = number of cols
    for i in range(nelements):
        # coords are passed as (col, row, block_width, block_height)
        # where block_width = block cols, block_height = block rows
        x = int(coords[i, 0])  # col position in canvas
        y = int(coords[i, 1])  # row position in canvas
        w = int(coords[i, 2])  # block width (cols)
        h = int(coords[i, 3])  # block height (rows)
        # ipixels is provided in units of RGBA pixels; convert to float-index
        start = int(ipixels[i]) * 4
        block = pixels[start : start + (w * h * 4)].reshape(h, w, 4)
        # Clamp row bounds to width (number of rows), col bounds to height (number of cols)
        row0 = max(0, y)
        col0 = max(0, x)
        row1 = min(width, y + h)
        col1 = min(height, x + w)
        for row in range(row0, row1):
            for col in range(col0, col1):
                _blend_rgba(a, col, row, block[row - y, col - x])
    return a


# The tiled kernels (yapocis.lib.kernel_tiling) give a pixel only the shapes that can reach
# its tile. These kernels draw each shape over its own box already, so the index changes
# nothing here: the tiled kernels are the plain ones.
def lines_tiled(width, height, a, nelements, coords, rdist, aa_widths, colors, tiles, items):
    return lines(width, height, a, nelements, coords, rdist, aa_widths, colors)


def triangles_tiled(width, height, a, nelements, coords, aa_widths, colors, tiles, items):
    return triangles(width, height, a, nelements, coords, aa_widths, colors)


def mesh_triangles_tiled(width, height, a, nelements, coords, aa_widths, colors, tiles, items):
    return mesh_triangles(width, height, a, nelements, coords, aa_widths, colors)


def rects_tiled(width, height, a, nelements, coords, aa_widths, colors, tiles, items):
    return rects(width, height, a, nelements, coords, aa_widths, colors)


def circles_tiled(width, height, a, nelements, coords, aa_widths, colors, tiles, items):
    return circles(width, height, a, nelements, coords, aa_widths, colors)


def ellipses_tiled(width, height, a, nelements, coords, aa_widths, colors, tiles, items):
    return ellipses(width, height, a, nelements, coords, aa_widths, colors)


@njit(cache=True)
def _stamps(a, nelements, coords, atlas, cells, arows, acols, colors):
    # the GPU kernels' arithmetic in float32, per stamp over its box (yapocis.lib.stamps)
    # the atlas's cells are arows x acols texels (rows, cols: the image's)
    rows_f = np.float32(arows)
    cols_f = np.float32(acols)
    half_u = (cols_f - np.float32(1.0)) * np.float32(0.5)
    half_v = (rows_f - np.float32(1.0)) * np.float32(0.5)
    longer = max(arows, acols)
    one = np.float32(1.0)
    rows, cols = a.shape[0], a.shape[1]
    for k in range(nelements):
        p0 = coords[k, 0]
        p1 = coords[k, 1]
        a00 = coords[k, 2]
        a01 = coords[k, 3]
        a10 = coords[k, 4]
        a11 = coords[k, 5]
        cell = coords[k, 6]
        if not (cell >= 0.0 and cell < cells):
            continue
        scale = np.sqrt(np.float64(a00) * a00 + np.float64(a01) * a01)
        if not (scale > 0.0) or not np.isfinite(p0) or not np.isfinite(p1):
            continue
        reach = (longer + 1.0) / (2.0 * scale) * 1.4142135623730951 + 2.0
        lo0 = max(0, int(np.floor(p0 - reach)))
        hi0 = min(rows - 1, int(np.ceil(p0 + reach)))
        lo1 = max(0, int(np.floor(p1 - reach)))
        hi1 = min(cols - 1, int(np.ceil(p1 + reach)))
        c = int(cell)
        rgba = colors[k]
        for x in range(lo0, hi0 + 1):
            d0 = np.float32(x) - p0
            for y in range(lo1, hi1 + 1):
                d1 = np.float32(y) - p1
                u = a00 * d0 + a01 * d1 + half_u
                v = a10 * d0 + a11 * d1 + half_v
                if not (u > -1.0 and u < cols_f and v > -1.0 and v < rows_f):
                    continue
                u0 = np.floor(u)
                v0 = np.floor(v)
                fu = u - u0
                fv = v - v0
                iu = int(u0)
                iv = int(v0)
                t00 = atlas[c, iv, iu] if (iv >= 0 and iu >= 0) else np.float32(0.0)
                t01 = atlas[c, iv, iu + 1] if (iv >= 0 and iu + 1 < acols) else np.float32(0.0)
                t10 = atlas[c, iv + 1, iu] if (iv + 1 < arows and iu >= 0) else np.float32(0.0)
                t11 = (atlas[c, iv + 1, iu + 1] if (iv + 1 < arows and iu + 1 < acols)
                       else np.float32(0.0))
                top = t00 * (one - fu) + t01 * fu
                bottom = t10 * (one - fu) + t11 * fu
                alpha = (top * (one - fv) + bottom * fv) * rgba[3]
                for ch in range(3):
                    a[x, y, ch] = rgba[ch] * alpha + a[x, y, ch] * (one - alpha)
                a[x, y, 3] = alpha + a[x, y, 3] * (one - alpha)


def stamps(width, height, a, nelements, coords, atlas, cells, rows, cols, colors):
    """numbax stamps: coords in (row, column) kernel order (yapocis.lib.stamps). numbax
    draws per stamp, over its box, as the GPU kernels' arithmetic in float32 (without their
    exact operation order guaranteed, so its pixels are its own)."""
    img = a.reshape(a.shape[0], a.shape[1], 4) if a.ndim == 3 else a
    _stamps(img, int(nelements), np.asarray(coords, np.float32).reshape(-1, 7),
            np.asarray(atlas, np.float32).reshape(int(cells), int(rows), int(cols)),
            int(cells), int(rows), int(cols),
            np.asarray(colors, np.float32).reshape(-1, 4))
    return a


def stamps_tiled(width, height, a, nelements, coords, atlas, cells, rows, cols, colors, tiles,
                 items):
    return stamps(width, height, a, nelements, coords, atlas, cells, rows, cols, colors)


@njit(cache=True)
def _strips(a, nelements, coords, quads, atlas, cells, arows, acols, colors):
    # the GPU kernels' arithmetic in float32, per stroke over its quads' boxes
    # (yapocis.lib.strips)
    # the atlas's cells are arows x acols texels (rows, cols: the image's)
    rows_f = np.float32(arows)
    cols_f = np.float32(acols)
    one = np.float32(1.0)
    zero = np.float32(0.0)
    slack = np.float32(0.001)
    rows, cols = a.shape[0], a.shape[1]
    for k in range(nelements):
        first = int(coords[k, 0])
        count = int(coords[k, 1])
        cell = coords[k, 2]
        if not (cell >= 0.0 and cell < cells) or count <= 0:
            continue
        c = int(cell)
        lo0 = rows
        hi0 = -1
        lo1 = cols
        hi1 = -1
        for q in range(first, first + count):
            lo0 = min(lo0, max(0, int(np.ceil(quads[q, 20]))))
            hi0 = max(hi0, min(rows - 1, int(np.floor(quads[q, 21]))))
            lo1 = min(lo1, max(0, int(np.ceil(quads[q, 22]))))
            hi1 = max(hi1, min(cols - 1, int(np.floor(quads[q, 23]))))
        if hi0 < lo0 or hi1 < lo1:
            continue
        cov = np.zeros((hi0 - lo0 + 1, hi1 - lo1 + 1), np.float32)
        for q in range(first, first + count):
            r = quads[q]
            b0 = max(lo0, int(np.ceil(r[20])))
            e0 = min(hi0, int(np.floor(r[21])))
            b1 = max(lo1, int(np.ceil(r[22])))
            e1 = min(hi1, int(np.floor(r[23])))
            for x in range(b0, e0 + 1):
                d0 = np.float32(x) - r[0]
                for y in range(b1, e1 + 1):
                    d1 = np.float32(y) - r[1]
                    u = r[2] * d0 + r[3] * d1 + r[6]
                    v = r[4] * d0 + r[5] * d1 + r[7]
                    s = (u - r[14]) * r[16] + (v - r[17]) * r[19]
                    if not (s <= 1.0):
                        u = r[8] * d0 + r[9] * d1 + r[12]
                        v = r[10] * d0 + r[11] * d1 + r[13]
                    if not (u >= r[14] - slack and u <= r[15] + slack
                            and v >= r[17] and v <= r[18]):
                        continue
                    if not (u > -1.0 and u < cols_f and v > -1.0 and v < rows_f):
                        continue
                    u0 = np.floor(u)
                    v0 = np.floor(v)
                    fu = u - u0
                    fv = v - v0
                    iu = int(u0)
                    iv = int(v0)
                    t00 = atlas[c, iv, iu] if (iv >= 0 and iu >= 0) else zero
                    t01 = atlas[c, iv, iu + 1] if (iv >= 0 and iu + 1 < acols) else zero
                    t10 = atlas[c, iv + 1, iu] if (iv + 1 < arows and iu >= 0) else zero
                    t11 = (atlas[c, iv + 1, iu + 1] if (iv + 1 < arows and iu + 1 < acols)
                           else zero)
                    top = t00 * (one - fu) + t01 * fu
                    bottom = t10 * (one - fu) + t11 * fu
                    sample = top * (one - fv) + bottom * fv
                    if sample > cov[x - lo0, y - lo1]:
                        cov[x - lo0, y - lo1] = sample
        rgba = colors[k]
        for x in range(lo0, hi0 + 1):
            for y in range(lo1, hi1 + 1):
                cv = cov[x - lo0, y - lo1]
                if not (cv > 0.0):
                    continue
                alpha = cv * rgba[3]
                for ch in range(3):
                    a[x, y, ch] = rgba[ch] * alpha + a[x, y, ch] * (one - alpha)
                a[x, y, 3] = alpha + a[x, y, 3] * (one - alpha)


def strips(width, height, a, nelements, coords, quads, atlas, cells, rows, cols, colors):
    """numbax strips: coords and quads in (row, column) kernel order (yapocis.lib.strips),
    drawn per stroke over its quads' boxes, as the GPU kernels' arithmetic in float32
    (without their exact operation order guaranteed, so its pixels are its own)."""
    img = a.reshape(a.shape[0], a.shape[1], 4) if a.ndim == 3 else a
    _strips(img, int(nelements), np.asarray(coords, np.float32).reshape(-1, 3),
            np.asarray(quads, np.float32).reshape(-1, 24),
            np.asarray(atlas, np.float32).reshape(int(cells), int(rows), int(cols)),
            int(cells), int(rows), int(cols),
            np.asarray(colors, np.float32).reshape(-1, 4))
    return a


def strips_tiled(width, height, a, nelements, coords, quads, atlas, cells, rows, cols, colors,
                 tiles, items):
    return strips(width, height, a, nelements, coords, quads, atlas, cells, rows, cols, colors)
