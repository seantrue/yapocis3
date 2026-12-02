"""get_backends() and get_test_backends() list a GPU backend only when it has a device (B25, #119).

A backend whose Python package imports but which has no device (pyopencl without an OpenCL
platform, as on a GitHub-hosted runner) is not available: its tests would fail on
PLATFORM_NOT_FOUND_KHR rather than skip.
"""

from __future__ import annotations

import importlib

import pytest

import yapocis.core as core

# backend -> the module whose get_available_device_names() lists its devices
_DEVICE_MODULES = {
    "ocl": "yapocis.ocl.device",
    "metal": "yapocis.metallic.device",
    "cuda": "yapocis.cu.device",
}


@pytest.fixture
def fresh_backends(monkeypatch):
    """get_backends() caches its answer per process: start each test without it, and restore."""
    monkeypatch.setattr(core, "_backends", None)
    monkeypatch.delenv("YAPOCIS_TEST_BACKENDS", raising=False)
    yield
    core._backends = None


def _importable(module: str) -> bool:
    try:
        importlib.import_module(module)
    except Exception:
        return False
    return True


@pytest.mark.parametrize("backend", sorted(_DEVICE_MODULES))
@pytest.mark.parametrize("no_device", ["empty", "raises"])
def test_a_backend_without_a_device_is_not_listed(backend, no_device, fresh_backends, monkeypatch):
    module = _DEVICE_MODULES[backend]
    if not _importable(module):
        pytest.skip(f"{backend}'s package is not installed")
    devices = importlib.import_module(module)

    def no_devices():
        if no_device == "raises":
            raise RuntimeError("clGetPlatformIDs failed: PLATFORM_NOT_FOUND_KHR")
        return []

    monkeypatch.setattr(devices, "get_available_device_names", no_devices)
    assert backend not in core.get_backends()
    assert backend not in core.get_test_backends()


@pytest.mark.parametrize("backend", sorted(_DEVICE_MODULES))
def test_a_backend_with_a_device_is_listed(backend, fresh_backends, monkeypatch):
    module = _DEVICE_MODULES[backend]
    if not _importable(module):
        pytest.skip(f"{backend}'s package is not installed")
    devices = importlib.import_module(module)
    monkeypatch.setattr(devices, "get_available_device_names", lambda: ["a device"])
    assert backend in core.get_backends()


def test_a_named_test_backend_without_a_device_is_not_returned(fresh_backends, monkeypatch):
    """YAPOCIS_TEST_BACKENDS narrows the available backends; it does not add one."""
    if not _importable("yapocis.ocl.device"):
        pytest.skip("pyopencl is not installed")
    devices = importlib.import_module("yapocis.ocl.device")
    monkeypatch.setattr(devices, "get_available_device_names", lambda: [])
    monkeypatch.setenv("YAPOCIS_TEST_BACKENDS", "ocl")
    assert core.get_test_backends() == []


def test_choosing_a_backend_without_a_device_says_so(fresh_backends, monkeypatch):
    if not _importable("yapocis.ocl.device"):
        pytest.skip("pyopencl is not installed")
    devices = importlib.import_module("yapocis.ocl.device")
    monkeypatch.setattr(devices, "get_available_device_names", lambda: [])
    monkeypatch.setenv("YAPOCIS_BACKEND", "ocl")
    with pytest.raises(RuntimeError, match="not one of available"):
        core.get_backend()
