"""Numba kernels for the colorspace interface: HLS, CIE L*a*b*, CIE L*u*v*, YCrCb and the
sRGB transfer curve, to and from sRGB-encoded RGB.

The formulas and constants are those of kernels/ocl/colorspace_math.mako. The arithmetic
here is double precision, rounded to float32 when stored, so results can differ from the
GPU kernels in the last bits.
"""

from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit

    HAVE_NUMBA = True
except Exception:  # pragma: no cover - fallback without numba
    HAVE_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore
        def _wrap(f):
            return f

        return _wrap


# Conversion numbers for _convert.
RGB2HLS, HLS2RGB, RGB2LAB, LAB2RGB, RGB2LUV, LUV2RGB, RGB2YCRCB, YCRCB2RGB = range(8)

# CIE XYZ (D65): colormath's srgb_d65.rgb2xyz, its row sums and its inverse.
XN, YN, ZN = 0.95047, 1.0000001, 1.08883
LAB_EPS = 216.0 / 24389.0
LAB_KAPPA = 24389.0 / 27.0
LAB_DELTA = 6.0 / 29.0
UN, VN = 0.197839809, 0.468336313


@njit(cache=True)
def _srgb_decode(v):
    if not v > 0.0:
        return 0.0
    if v <= 0.04045:
        return v / 12.92
    return math.pow((v + 0.055) / 1.055, 2.4)


@njit(cache=True)
def _srgb_encode(v):
    if not v > 0.0:
        return 0.0
    if v <= 0.0031308:
        return v * 12.92
    return 1.055 * math.pow(v, 1.0 / 2.4) - 0.055


@njit(cache=True)
def _rgb2hls(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    total = mx + mn
    d = mx - mn
    h = 0.0
    s = 0.0
    if d > 0.0:
        s = d / (total if total <= 1.0 else 2.0 - total)
        if mx == r:
            h = (g - b) / d
        elif mx == g:
            h = 2.0 + (b - r) / d
        else:
            h = 4.0 + (r - g) / d
        h = h / 6.0
        if h < 0.0:
            h = h + 1.0
        # A hue just below a whole turn rounds to 1 when stored as float32: that is 0.
        if np.float32(h) >= 1.0:
            h = 0.0
    return h, 0.5 * total, s


@njit(cache=True)
def _hue_ramp(h):
    t = h - math.floor(h)
    return min(max(abs(t * 6.0 - 3.0) - 1.0, 0.0), 1.0)


@njit(cache=True)
def _hls2rgb(h, lum, s):
    c = (1.0 - abs(2.0 * lum - 1.0)) * s
    return (
        lum + c * (_hue_ramp(h) - 0.5),
        lum + c * (_hue_ramp(h + 2.0 / 3.0) - 0.5),
        lum + c * (_hue_ramp(h + 1.0 / 3.0) - 0.5),
    )


@njit(cache=True)
def _rgb2xyz(r, g, b):
    r = _srgb_decode(r)
    g = _srgb_decode(g)
    b = _srgb_decode(b)
    return (
        0.4124564 * r + 0.3575761 * g + 0.1804375 * b,
        0.2126729 * r + 0.7151522 * g + 0.0721750 * b,
        0.0193339 * r + 0.1191920 * g + 0.9503041 * b,
    )


@njit(cache=True)
def _xyz2rgb(x, y, z):
    return (
        _srgb_encode(3.24045484 * x - 1.53713885 * y - 0.498531547 * z),
        _srgb_encode(-0.96926639 * x + 1.87601093 * y + 0.0415560823 * z),
        _srgb_encode(0.0556434196 * x - 0.204025854 * y + 1.05722516 * z),
    )


@njit(cache=True)
def _lab_f(t):
    if t > LAB_EPS:
        return np.cbrt(t)
    return (LAB_KAPPA * t + 16.0) / 116.0


@njit(cache=True)
def _lab_l(t, f):
    if t > LAB_EPS:
        return 116.0 * f - 16.0
    return LAB_KAPPA * t


@njit(cache=True)
def _lab_finv(f, linear):
    if f > LAB_DELTA:
        return f * f * f
    return linear / LAB_KAPPA


@njit(cache=True)
def _rgb2lab(r, g, b):
    x, y, z = _rgb2xyz(r, g, b)
    yr = y / YN
    fx = _lab_f(x / XN)
    fy = _lab_f(yr)
    fz = _lab_f(z / ZN)
    return _lab_l(yr, fy), 500.0 * (fx - fy), 200.0 * (fy - fz)


@njit(cache=True)
def _lab2rgb(lum, a, b):
    fy = (lum + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    return _xyz2rgb(
        _lab_finv(fx, lum + 0.232 * a) * XN,
        _lab_finv(fy, lum) * YN,
        _lab_finv(fz, lum - 0.58 * b) * ZN,
    )


@njit(cache=True)
def _rgb2luv(r, g, b):
    x, y, z = _rgb2xyz(r, g, b)
    yr = y / YN
    lum = _lab_l(yr, _lab_f(yr))
    d = x + 15.0 * y + 3.0 * z
    u = 0.0
    v = 0.0
    if d > 0.0:
        u = 13.0 * lum * (4.0 * x / d - UN)
        v = 13.0 * lum * (9.0 * y / d - VN)
    return lum, u, v


@njit(cache=True)
def _luv2rgb(lum, u, v):
    x = 0.0
    y = 0.0
    z = 0.0
    if lum > 0.0:
        up = u / (13.0 * lum) + UN
        vp = v / (13.0 * lum) + VN
        y = _lab_finv((lum + 16.0) / 116.0, lum) * YN
        if vp != 0.0:
            x = y * 9.0 * up / (4.0 * vp)
            z = y * (12.0 - 3.0 * up - 20.0 * vp) / (4.0 * vp)
    return _xyz2rgb(x, y, z)


@njit(cache=True)
def _rgb2ycrcb(r, g, b):
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y, (r - y) / 1.402 + 0.5, (b - y) / 1.772 + 0.5


@njit(cache=True)
def _ycrcb2rgb(y, cr, cb):
    cr = cr - 0.5
    cb = cb - 0.5
    return (
        y + 1.402 * cr,
        y - (0.299 * 1.402 / 0.587) * cr - (0.114 * 1.772 / 0.587) * cb,
        y + 1.772 * cb,
    )


@njit(cache=True)
def _convert(op, a, b, c):
    if op == RGB2HLS:
        return _rgb2hls(a, b, c)
    if op == HLS2RGB:
        return _hls2rgb(a, b, c)
    if op == RGB2LAB:
        return _rgb2lab(a, b, c)
    if op == LAB2RGB:
        return _lab2rgb(a, b, c)
    if op == RGB2LUV:
        return _rgb2luv(a, b, c)
    if op == LUV2RGB:
        return _luv2rgb(a, b, c)
    if op == RGB2YCRCB:
        return _rgb2ycrcb(a, b, c)
    return _ycrcb2rgb(a, b, c)


@njit(cache=True)
def _planes(op, a0, a1, a2, o0, o1, o2):
    for i in range(a0.shape[0]):
        p, q, r = _convert(op, np.float64(a0[i]), np.float64(a1[i]), np.float64(a2[i]))
        o0[i] = p
        o1[i] = q
        o2[i] = r


@njit(cache=True)
def _pixels(op, vin, vout):
    for i in range(vin.shape[0]):
        p, q, r = _convert(
            op, np.float64(vin[i, 0]), np.float64(vin[i, 1]), np.float64(vin[i, 2])
        )
        vout[i, 0] = p
        vout[i, 1] = q
        vout[i, 2] = r
        if vin.shape[1] > 3:
            vout[i, 3] = vin[i, 3]


@njit(cache=True)
def _curve(encode, vin, vout):
    for i in range(vin.shape[0]):
        v = np.float64(vin[i])
        vout[i] = _srgb_encode(v) if encode else _srgb_decode(v)


def _flat(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32).reshape(-1)


def _planar(op: int, a0, a1, a2, o0, o1, o2):
    tmp = [np.empty(a0.size, dtype=np.float32) for _ in range(3)]
    _planes(op, _flat(a0), _flat(a1), _flat(a2), *tmp)
    for out, t in zip((o0, o1, o2), tmp, strict=True):
        out[...] = t.reshape(out.shape)
    return o0, o1, o2


def _interleaved(op: int, depth: int, input: np.ndarray, output: np.ndarray):
    depth = int(depth)
    vin = np.ascontiguousarray(input, dtype=np.float32).reshape(-1, depth)
    vout = np.ascontiguousarray(output, dtype=np.float32).reshape(-1, depth)
    _pixels(op, vin, vout)
    output[...] = vout.reshape(output.shape)
    return output


def rgb2hls(r, g, b, ho, lo, so):
    return _planar(RGB2HLS, r, g, b, ho, lo, so)


def hls2rgb(h, lum, s, ro, go, bo):
    return _planar(HLS2RGB, h, lum, s, ro, go, bo)


def rgb2lab(r, g, b, lo, ao, bo):
    return _planar(RGB2LAB, r, g, b, lo, ao, bo)


def lab2rgb(lum, a, b, ro, go, bo):
    return _planar(LAB2RGB, lum, a, b, ro, go, bo)


def rgb2luv(r, g, b, lo, uo, vo):
    return _planar(RGB2LUV, r, g, b, lo, uo, vo)


def luv2rgb(lum, u, v, ro, go, bo):
    return _planar(LUV2RGB, lum, u, v, ro, go, bo)


def rgb2ycrcb(r, g, b, yo, cro, cbo):
    return _planar(RGB2YCRCB, r, g, b, yo, cro, cbo)


def ycrcb2rgb(y, cr, cb, ro, go, bo):
    return _planar(YCRCB2RGB, y, cr, cb, ro, go, bo)


def rgb2hls3(depth, input, output):
    return _interleaved(RGB2HLS, depth, input, output)


def hls2rgb3(depth, input, output):
    return _interleaved(HLS2RGB, depth, input, output)


def rgb2lab3(depth, input, output):
    return _interleaved(RGB2LAB, depth, input, output)


def lab2rgb3(depth, input, output):
    return _interleaved(LAB2RGB, depth, input, output)


def rgb2luv3(depth, input, output):
    return _interleaved(RGB2LUV, depth, input, output)


def luv2rgb3(depth, input, output):
    return _interleaved(LUV2RGB, depth, input, output)


def rgb2ycrcb3(depth, input, output):
    return _interleaved(RGB2YCRCB, depth, input, output)


def ycrcb2rgb3(depth, input, output):
    return _interleaved(YCRCB2RGB, depth, input, output)


def srgb_decode(input, output):
    tmp = np.empty(input.size, dtype=np.float32)
    _curve(False, _flat(input), tmp)
    output[...] = tmp.reshape(output.shape)
    return output


def srgb_encode(input, output):
    tmp = np.empty(input.size, dtype=np.float32)
    _curve(True, _flat(input), tmp)
    output[...] = tmp.reshape(output.shape)
    return output
