"""float2 and float4 interface parameters (B24): (..., 2) and (..., 4) float32 arrays in Python,
one vector per element in the kernel, on every backend.

Sizes (`sizeof`), `out_like` shapes and the dispatch count vectors, not floats. A project interface
written here exercises them: `lane_sum` reads float4s into floats (an `out_like` of another type
drops the lane axis), `scale2` maps float2s to float2s (an `out_like` of the same type keeps it).
"""

from __future__ import annotations

import numpy as np
import pytest

import yapocis.interfaces
import yapocis.kernels.cuda
import yapocis.kernels.ocl
from yapocis.core import get_test_backends, load_program
from yapocis.core.interface import (
    as_vectors,
    from_vectors,
    get_interface,
    nptype_to_ctype,
    vector_dtype,
)

NAME = "vectest_b24"

INTERFACE = f"""interface {NAME} {{
    kernel lane_sum(in float4 v, out_like float v, sizeof v);
    kernel scale2(in float2 v, out_like v, float s, sizeof v);
}};
"""

OCL = """
__kernel void lane_sum(__global float4 *v, __global float *out, int n)
{
    int i = get_global_id(0);
    if (i >= n) return;
    out[i] = v[i].x + 10.0f * v[i].y + 100.0f * v[i].z + 1000.0f * v[i].w;
}

__kernel void scale2(__global float2 *v, __global float2 *out, float s, int n)
{
    int i = get_global_id(0);
    if (i >= n) return;
    out[i] = (float2)(v[i].x * s, v[i].y * s);
}
"""

METAL = """
#include <metal_stdlib>
using namespace metal;

kernel void lane_sum(device float4 *v [[ buffer(0) ]],
                     device float *out [[ buffer(1) ]],
                     constant int &n [[ buffer(2) ]],
                     uint i [[ thread_position_in_grid ]])
{
    if ((int)i >= n) return;
    out[i] = v[i].x + 10.0f * v[i].y + 100.0f * v[i].z + 1000.0f * v[i].w;
}

kernel void scale2(device float2 *v [[ buffer(0) ]],
                   device float2 *out [[ buffer(1) ]],
                   constant float &s [[ buffer(2) ]],
                   constant int &n [[ buffer(3) ]],
                   uint i [[ thread_position_in_grid ]])
{
    if ((int)i >= n) return;
    out[i] = float2(v[i].x * s, v[i].y * s);
}
"""

CUDA = """<%include file="constants.mako"/>
<%include file="helpers.mako"/>

extern "C" __global__ void lane_sum(float4 *v, float *out, int n GLOBAL_SIZE_PARAM)
{
    RETURN_IF_OUTSIDE(get_global_id(0))
    int i = get_global_id(0);
    if (i >= n) return;
    out[i] = v[i].x + 10.0f * v[i].y + 100.0f * v[i].z + 1000.0f * v[i].w;
}

extern "C" __global__ void scale2(float2 *v, float2 *out, float s, int n GLOBAL_SIZE_PARAM)
{
    RETURN_IF_OUTSIDE(get_global_id(0))
    int i = get_global_id(0);
    if (i >= n) return;
    out[i] = make_float2(v[i].x * s, v[i].y * s);
}
"""

NUMBAX = """
import numpy as np


def lane_sum(v, out, n):
    assert v.shape == (n, 4) and out.shape == (n,)
    out[:] = v[:, 0] + 10.0 * v[:, 1] + 100.0 * v[:, 2] + 1000.0 * v[:, 3]
    return out


def scale2(v, out, s, n):
    assert v.shape == (n, 2) and out.shape == (n, 2)
    out[:] = v * np.float32(s)
    return out
"""

# rustcpu runs float2/float4 (the bundle's `lanes`), but its kernels are Rust ports compiled into
# yapocis-rs and a test interface has none; yapocis-rs's crates/yapocis-rt/tests/vectors.rs registers
# ports for this interface (its bundle exported from here) and runs it on every yapocis-rs backend.
BACKENDS = [b for b in get_test_backends() if b != "rustcpu"]


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "interfaces").mkdir()
    (tmp_path / "interfaces" / f"{NAME}.interface").write_text(INTERFACE)
    for backend, text, suffix in (
        ("ocl", OCL, "mako"),
        ("metal", METAL, "mako"),
        ("cuda", CUDA, "mako"),
        ("numbax", NUMBAX, "py"),
    ):
        folder = tmp_path / "kernels" / backend
        folder.mkdir(parents=True)
        (folder / f"{NAME}.{suffix}").write_text(text)
    monkeypatch.setenv("YAPOCIS_PROJECT", str(tmp_path))
    # The registries keep the folders they first saw for the process: let them see this project,
    # and give the next test back what it had (as test_bundle_export.py does)
    for registry in (yapocis.interfaces, yapocis.kernels.ocl, yapocis.kernels.cuda):
        monkeypatch.setattr(registry.am, "cached_asset_dirs", None)
        monkeypatch.setattr(registry.am, "cached_assets", None)
    return tmp_path


def _vectors(n, lanes):
    rng = np.random.default_rng(24)
    return rng.integers(0, 9, size=(n, lanes)).astype(np.float32)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n", [1, 37, 1000])
def test_float4_in_counts_vectors(project, backend, n):
    prog = load_program(NAME, backend=backend)
    v = _vectors(n, 4)
    out = prog.lane_sum(v)
    assert out.shape == (n,) and out.dtype == np.float32
    np.testing.assert_array_equal(out, v @ np.float32([1, 10, 100, 1000]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_float2_out_like_keeps_the_lanes(project, backend):
    prog = load_program(NAME, backend=backend)
    v = _vectors(53, 2)
    out = prog.scale2(v, 2.5)
    assert out.shape == (53, 2) and out.dtype == np.float32
    np.testing.assert_array_equal(out, v * np.float32(2.5))


@pytest.mark.parametrize("backend", BACKENDS)
def test_float64_input_is_converted(project, backend):
    prog = load_program(NAME, backend=backend)
    v = _vectors(9, 4).astype(np.float64)
    np.testing.assert_array_equal(
        prog.lane_sum(v), (v @ [1, 10, 100, 1000]).astype(np.float32)
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_wrong_lane_count_says_so(project, backend):
    prog = load_program(NAME, backend=backend)
    with pytest.raises(
        ValueError, match=r"float4 argument is a \(\.\.\., 4\) float32 array"
    ):
        prog.lane_sum(np.zeros((8, 3), np.float32))


def test_vector_types_parse():
    spec = get_interface(INTERFACE)
    lane_sum, scale2 = spec.kernels
    assert [(p.data_type, p.lanes) for p in lane_sum.parameters] == [
        ("float4", 4),
        ("float", 1),
        ("int", 1),
    ]
    assert [(p.data_type, p.lanes) for p in scale2.parameters[:2]] == [
        ("float2", 2),
        ("float2", 2),
    ]


def test_a_scalar_vector_is_refused():
    with pytest.raises(ValueError, match="scalar float2 or float4 is not supported"):
        get_interface("interface u { kernel k(in float a, float4 c); };")


def test_float3_is_not_a_type():
    with pytest.raises(RuntimeError, match="Can't parse"):
        get_interface("interface u { kernel k(in float3 a, out_like a); };")


def test_the_reverse_map_is_unchanged():
    assert nptype_to_ctype["float32"] == "float"


def test_vector_views_share_memory():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    v = as_vectors(a, 4, "a")
    assert v.shape == (3,) and v.dtype == vector_dtype(4) and v.dtype.itemsize == 16
    assert np.shares_memory(a, v)
    back = from_vectors(v)
    assert back.shape == (3, 4) and np.shares_memory(a, back)
    np.testing.assert_array_equal(back, a)
