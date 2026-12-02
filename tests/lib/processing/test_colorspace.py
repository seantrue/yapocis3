#  Copyright Sean D. True and Swapwizard LLC (c) 2011-2026.
"""The colorspace kernels against the definitions, worked in float64 NumPy (and colorsys).

The references here are written from the published formulas, not from the kernels, and use
colormath's srgb_d65 matrix. Tolerances are a few float32 steps at each space's scale.
"""

import colorsys
import os

import numpy as np
import pytest

from yapocis.core import get_test_backends
from yapocis.kernels.numbax import colormath as numba_colormath
from yapocis.lib.colormath import names as transform_ids
from yapocis.lib.colorspace import CONVERSIONS, ColorSpace
from yapocis.utils.internals import get_yapocis_dir

SPACES = ("hls", "lab", "luv", "ycrcb")
# Forward (against the reference), inverse of the reference's output, and round trip.
TOLERANCE = {
    "hls": (2e-6, 4e-6, 4e-6),
    "lab": (2e-4, 2e-5, 2e-5),
    "luv": (4e-4, 2e-5, 4e-5),
    "ycrcb": (1e-6, 2e-6, 2e-6),
}


def srgb_matrix() -> np.ndarray:
    """colormath's srgb_d65.rgb2xyz as rows giving X, Y, Z (the table has 7 decimals)."""
    table = np.asarray(numba_colormath._TRANSFORMS, np.float64).reshape(-1, 3, 3)
    return np.round(table[transform_ids["srgb_d65.rgb2xyz"]].T, 7)


def decode(v):
    v = np.clip(np.asarray(v, np.float64), 0, None)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def encode(v):
    v = np.clip(np.asarray(v, np.float64), 0, None)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


EPS, KAPPA = 216 / 24389, 24389 / 27


def lab_f(t):
    return np.where(t > EPS, np.cbrt(t), (KAPPA * t + 16) / 116)


def lab_finv(f):
    return np.where(f > 6 / 29, f**3, (116 * f - 16) / KAPPA)


def ref_rgb2lab(rgb):
    m = srgb_matrix()
    f = lab_f(decode(rgb) @ m.T / m.sum(axis=1))
    return np.stack(
        [
            116 * f[..., 1] - 16,
            500 * (f[..., 0] - f[..., 1]),
            200 * (f[..., 1] - f[..., 2]),
        ],
        -1,
    )


def ref_lab2rgb(lab):
    m = srgb_matrix()
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    return encode(lab_finv(f) * m.sum(axis=1) @ np.linalg.inv(m).T)


def white_uv():
    xn, yn, zn = srgb_matrix().sum(axis=1)
    d = xn + 15 * yn + 3 * zn
    return 4 * xn / d, 9 * yn / d


def ref_rgb2luv(rgb):
    m = srgb_matrix()
    xyz = decode(rgb) @ m.T
    lum = 116 * lab_f(xyz[..., 1] / m.sum(axis=1)[1]) - 16
    d = xyz[..., 0] + 15 * xyz[..., 1] + 3 * xyz[..., 2]
    safe = np.where(d > 0, d, 1)
    un, vn = white_uv()
    u = np.where(d > 0, 13 * lum * (4 * xyz[..., 0] / safe - un), 0)
    v = np.where(d > 0, 13 * lum * (9 * xyz[..., 1] / safe - vn), 0)
    return np.stack([lum, u, v], -1)


def ref_luv2rgb(luv):
    m = srgb_matrix()
    lum, u, v = (luv[..., i] for i in range(3))
    un, vn = white_uv()
    safe = np.where(lum > 0, lum, 1)
    up, vp = u / (13 * safe) + un, v / (13 * safe) + vn
    y = lab_finv((lum + 16) / 116) * m.sum(axis=1)[1]
    x = y * 9 * up / (4 * vp)
    z = y * (12 - 3 * up - 20 * vp) / (4 * vp)
    xyz = np.where((lum > 0)[..., None], np.stack([x, y, z], -1), 0)
    return encode(xyz @ np.linalg.inv(m).T)


def ref_rgb2ycrcb(rgb):
    r, g, b = (np.asarray(rgb[..., i], np.float64) for i in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return np.stack([y, (r - y) / 1.402 + 0.5, (b - y) / 1.772 + 0.5], -1)


def ref_ycrcb2rgb(ycc):
    y, cr, cb = ycc[..., 0], ycc[..., 1] - 0.5, ycc[..., 2] - 0.5
    r, b = y + 1.402 * cr, y + 1.772 * cb
    return np.stack([r, (y - 0.299 * r - 0.114 * b) / 0.587, b], -1)


def ref_rgb2hls(rgb):
    flat = np.asarray(rgb, np.float64).reshape(-1, 3)
    out = np.array([colorsys.rgb_to_hls(*p) for p in flat]).reshape(rgb.shape)
    out[..., 0] %= 1.0
    return out


def ref_hls2rgb(hls):
    flat = np.asarray(hls, np.float64).reshape(-1, 3)
    return np.array([colorsys.hls_to_rgb(*p) for p in flat]).reshape(hls.shape)


REFERENCE = {
    "rgb2hls": ref_rgb2hls,
    "hls2rgb": ref_hls2rgb,
    "rgb2lab": ref_rgb2lab,
    "lab2rgb": ref_lab2rgb,
    "rgb2luv": ref_rgb2luv,
    "luv2rgb": ref_luv2rgb,
    "rgb2ycrcb": ref_rgb2ycrcb,
    "ycrcb2rgb": ref_ycrcb2rgb,
}

BLACK, WHITE, RED, GREEN, BLUE, GREY = range(6)


def colours() -> np.ndarray:
    """A (W, H, 3) image: the named colours first, then a lattice and random colours."""
    rng = np.random.default_rng(20261130)
    named = [(0, 0, 0), (1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0.5)]
    steps = np.linspace(0, 1, 9)
    lattice = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), -1).reshape(
        -1, 3
    )
    dark = rng.uniform(0, 0.02, (256, 3))  # below the knees of the sRGB and Lab curves
    count = 64 * 48 - len(named) - len(lattice) - len(dark)
    rgb = np.concatenate([named, lattice, dark, rng.uniform(0, 1, (count, 3))])
    return np.ascontiguousarray(rgb.reshape(64, 48, 3), dtype=np.float32)


def hue_distance(a, b):
    d = np.abs(a - b) % 1.0
    return np.minimum(d, 1.0 - d)


def difference(space: str, got, want) -> float:
    d = np.abs(np.asarray(got, np.float64) - want)
    if space == "hls":
        # Hue wraps, and means nothing where there is no chroma.
        chroma = want[..., 2] > 1e-6
        d[..., 0] = np.where(chroma, hue_distance(got[..., 0], want[..., 0]), 0)
    return float(d.max())


def planes(image):
    return [np.ascontiguousarray(image[..., i]) for i in range(image.shape[-1])]


@pytest.fixture(params=get_test_backends())
def colorspace(request, monkeypatch):
    monkeypatch.setenv("YAPOCIS_BACKEND", request.param)
    return ColorSpace()


@pytest.mark.smoke
@pytest.mark.parametrize("space", SPACES)
def test_matches_the_definition(colorspace, space):
    rgb = colours()
    forward_tol, inverse_tol, round_trip_tol = TOLERANCE[space]
    want = REFERENCE[f"rgb2{space}"](rgb)
    got = getattr(colorspace, f"rgb2{space}3")(rgb)
    assert got.dtype == np.float32 and got.shape == rgb.shape
    assert difference(space, got, want) <= forward_tol

    back = getattr(colorspace, f"{space}2rgb3")(want.astype(np.float32))
    assert np.abs(back - REFERENCE[f"{space}2rgb"](want)).max() <= inverse_tol
    assert (
        np.abs(getattr(colorspace, f"{space}2rgb3")(got) - rgb).max() <= round_trip_tol
    )


@pytest.mark.parametrize("name", CONVERSIONS)
def test_planes_match_interleaved(colorspace, name):
    """The two forms of a conversion are separate kernels: a compiler may round them
    differently (NVIDIA's OpenCL does for luv2rgb), so they agree to the space's tolerance.
    """
    rgb = colours()
    forward = name.startswith("rgb2")
    space = name[4:] if forward else name[:-4]
    source = rgb if forward else REFERENCE[f"rgb2{space}"](rgb)
    source = np.ascontiguousarray(source, dtype=np.float32)
    image = getattr(colorspace, f"{name}3")(source)
    separate = getattr(colorspace, name)(*planes(source))
    assert len(separate) == 3
    tolerance = TOLERANCE[space][0 if forward else 1]
    for i, plane in enumerate(separate):
        assert plane.shape == source.shape[:2]
        np.testing.assert_allclose(plane, image[..., i], rtol=0, atol=tolerance)


@pytest.mark.parametrize("name", CONVERSIONS)
def test_fourth_channel_is_copied(colorspace, name):
    rgb = colours()
    source = rgb if name.startswith("rgb2") else REFERENCE[f"rgb2{name[:-4]}"](rgb)
    source = np.ascontiguousarray(source, dtype=np.float32)
    alpha = np.linspace(0, 1, rgb.shape[0] * rgb.shape[1], dtype=np.float32)
    with_alpha = np.ascontiguousarray(np.dstack([source, alpha.reshape(rgb.shape[:2])]))
    out = getattr(colorspace, f"{name}3")(with_alpha)
    np.testing.assert_array_equal(out[..., 3], with_alpha[..., 3])
    np.testing.assert_array_equal(out[..., :3], getattr(colorspace, f"{name}3")(source))


def test_named_colours(colorspace):
    flat = colours().reshape(-1, 3)
    named = np.ascontiguousarray(flat[:6].reshape(6, 1, 3))
    hls = colorspace.rgb2hls3(named).reshape(-1, 3)
    np.testing.assert_array_equal(
        hls[[BLACK, WHITE, GREY]], [[0, 0, 0], [0, 1, 0], [0, 0.5, 0]]
    )
    np.testing.assert_allclose(hls[[RED, GREEN, BLUE], 0], [0, 1 / 3, 2 / 3], atol=1e-7)
    np.testing.assert_allclose(hls[[RED, GREEN, BLUE], 1:], [[0.5, 1]] * 3, atol=1e-7)

    lab = colorspace.rgb2lab3(named).reshape(-1, 3)
    luv = colorspace.rgb2luv3(named).reshape(-1, 3)
    for cie in (lab, luv):
        np.testing.assert_array_equal(cie[BLACK], [0, 0, 0])
        np.testing.assert_allclose(cie[WHITE], [100, 0, 0], atol=2e-4)
        np.testing.assert_allclose(cie[GREY, 1:], [0, 0], atol=2e-4)
    np.testing.assert_array_equal(
        colorspace.lab2rgb3(lab[:1].reshape(1, 1, 3)), [[[0, 0, 0]]]
    )
    np.testing.assert_array_equal(
        colorspace.luv2rgb3(luv[:1].reshape(1, 1, 3)), [[[0, 0, 0]]]
    )

    ycc = colorspace.rgb2ycrcb3(named).reshape(-1, 3)
    np.testing.assert_allclose(
        ycc[[BLACK, WHITE, GREY]],
        [[0, 0.5, 0.5], [1, 0.5, 0.5], [0.5, 0.5, 0.5]],
        atol=1e-7,
    )
    np.testing.assert_allclose(ycc[RED], [0.299, 1.0, 0.5 - 0.299 / 1.772], atol=1e-7)


def test_hue_is_below_one(colorspace):
    # Reds with a trace of blue: the hue is just under a whole turn.
    blue = np.float32(10.0) ** -np.arange(1, 13, dtype=np.float32)
    rgb = np.zeros((len(blue), 1, 3), dtype=np.float32)
    rgb[..., 0], rgb[:, 0, 2] = 1.0, blue
    hue = colorspace.rgb2hls3(rgb)[..., 0]
    assert hue.min() >= 0.0 and hue.max() < 1.0


@pytest.mark.parametrize("shape", [(4096,), (64, 48), (64, 48, 3)])
def test_srgb_curve(colorspace, shape):
    rng = np.random.default_rng(3)
    values = rng.uniform(-0.1, 1.2, shape).astype(np.float32)
    values.reshape(-1)[:4] = [0.0, 1.0, 0.04045, 0.0031308]
    linear = colorspace.srgb_decode(values)
    assert linear.shape == shape and linear.dtype == np.float32
    np.testing.assert_allclose(linear, decode(values), rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(
        colorspace.srgb_encode(values), encode(values), rtol=2e-6, atol=1e-7
    )
    assert (linear[values < 0] == 0).all()
    np.testing.assert_allclose(
        colorspace.srgb_encode(linear), np.clip(values, 0, None), atol=4e-7
    )


def test_the_three_maths_files_are_one():
    kernels = os.path.join(get_yapocis_dir(), "kernels")
    texts = []
    for backend in ("ocl", "metal", "cuda"):
        with open(os.path.join(kernels, backend, "colorspace_math.mako")) as f:
            texts.append(f.read())
    assert texts[0] == texts[1] == texts[2]
