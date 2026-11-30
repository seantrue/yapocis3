"""The default backend, and PoCL (the maintainer, 2026-11-30: "Do not bother with PoCL -- revert
to rustcpu if PoCL is the only OpenCL available"; without yapocis_rs, "fall back to the Numba
backend"). No device is opened: the devices here are stand-ins."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import yapocis.core as core


def _device(name, version, platform="NVIDIA CUDA"):
    return SimpleNamespace(name=name, version=version, platform=SimpleNamespace(name=platform))


# What the drivers report: PoCL 7.2, an older PoCL beside NVIDIA's driver, and three that are not
POCL_NEW = _device("cpu", "OpenCL 3.0 PoCL 7.2  Linux, Release, RELOC, LLVM 22.1.8", "Portable Computing Language")
POCL_OLD = _device(
    "pthread-Intel(R) Xeon(R) CPU E5-2698 v4 @ 2.20GHz",
    "OpenCL 1.2 pocl HSTR: pthread-x86_64-pc-linux-gnu-broadwell",
    "Portable Computing Language",
)
NVIDIA = _device("NVIDIA GeForce RTX 3080", "OpenCL 3.0 CUDA")
INTEL_CPU = _device(
    "Intel(R) Xeon(R) CPU E5-2698 v4 @ 2.20GHz",
    "OpenCL 2.1 (Build 0)",
    "Intel(R) CPU Runtime for OpenCL(TM) Applications",
)
APPLE = _device("Apple M4 Max", "OpenCL 1.2 ", "Apple")


@pytest.mark.parametrize(
    "backends, only_pocl, want",
    [
        (["ocl", "numbax", "rustcpu"], False, "ocl"),  # a real OpenCL device: as always
        (["ocl", "numbax", "rustcpu"], True, "rustcpu"),
        (["ocl", "numbax"], True, "numbax"),  # no yapocis_rs: the Numba backend
        (["ocl"], True, "ocl"),  # nothing to fall back to: PoCL after all
        (["numbax", "rustcpu"], True, "ocl"),  # no pyopencl: reported as unavailable, as before
        (["ocl", "metal", "numbax", "rustcpu"], False, "ocl"),
    ],
)
def test_default_backend_choice(backends, only_pocl, want):
    assert core._pick_default_backend(backends, lambda: only_pocl) == want


def test_a_driver_that_fails_to_list_devices_leaves_opencl_the_default():
    def boom():
        raise RuntimeError("clGetPlatformIDs failed: PLATFORM_NOT_FOUND_KHR")

    assert core._pick_default_backend(["ocl", "numbax", "rustcpu"], boom) == "ocl"


def test_get_backend_falls_back_only_without_a_named_backend_or_device(monkeypatch):
    monkeypatch.setattr(core, "_backends", ["ocl", "numbax", "rustcpu"])
    monkeypatch.setattr(core, "_default_backend", None)
    monkeypatch.setattr(core, "_only_pocl", lambda: True)
    monkeypatch.delenv("YAPOCIS_BACKEND", raising=False)
    monkeypatch.delenv("YAPOCIS_DEVICE", raising=False)
    assert core.get_backend() == "rustcpu"
    # asking for OpenCL, or for the device by name, still gets PoCL
    monkeypatch.setenv("YAPOCIS_BACKEND", "ocl")
    assert core.get_backend() == "ocl"
    monkeypatch.delenv("YAPOCIS_BACKEND")
    monkeypatch.setenv("YAPOCIS_DEVICE", "cpu")
    assert core.get_backend() == "ocl"


def test_the_devices_are_looked_at_once(monkeypatch):
    calls = []
    monkeypatch.setattr(core, "_backends", ["ocl", "numbax"])
    monkeypatch.setattr(core, "_default_backend", None)
    monkeypatch.setattr(core, "_only_pocl", lambda: calls.append(1) or True)
    monkeypatch.delenv("YAPOCIS_BACKEND", raising=False)
    monkeypatch.delenv("YAPOCIS_DEVICE", raising=False)
    assert [core.get_backend() for _ in range(3)] == ["numbax"] * 3
    assert len(calls) == 1


def test_pocl_is_known_by_its_version_or_platform():
    device = pytest.importorskip("yapocis.ocl.device")
    assert device.is_pocl(POCL_NEW)
    assert device.is_pocl(POCL_OLD)
    # the platform's name alone is enough
    assert device.is_pocl(_device("cpu", "OpenCL 3.0", "Portable Computing Language"))
    for other in (NVIDIA, INTEL_CPU, APPLE):
        assert not device.is_pocl(other)
    assert not device.is_pocl(object())  # nothing to read: not PoCL


@pytest.mark.parametrize(
    "devices, only",
    [([POCL_NEW], True), ([POCL_OLD, NVIDIA], False), ([APPLE], False), ([], False)],
)
def test_only_pocl(devices, only, monkeypatch):
    device = pytest.importorskip("yapocis.ocl.device")
    monkeypatch.setattr(device, "get_available_devices", lambda aliases=True: {d.name: d for d in devices})
    assert device.only_pocl() is only


@pytest.mark.parametrize(
    "devices, want",
    [
        ([POCL_OLD, INTEL_CPU], INTEL_CPU),  # both are CPU devices with "intel" in the name
        ([POCL_OLD, NVIDIA], NVIDIA),
        ([POCL_NEW], POCL_NEW),  # alone, it is still what OpenCL opens
    ],
)
def test_pocl_is_not_the_default_device_beside_another(devices, want, monkeypatch, capsys):
    device = pytest.importorskip("yapocis.ocl.device")

    def available(aliases=True):
        out = {d.name: d for d in devices}
        if aliases:
            out.update(enumerate(devices))
        return out

    monkeypatch.setattr(device, "get_available_devices", available)
    monkeypatch.delenv("YAPOCIS_DEVICE", raising=False)
    _name, picked = device.get_device()
    assert picked is want
    capsys.readouterr()
