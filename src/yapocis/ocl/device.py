#  Copyright Sean D. True and Swapwizard LLC (c) 2011-2026.

import os

from pyopencl._cl import get_platforms


def get_available_device_names():
    platforms = get_platforms()
    device_names = []
    for platform in platforms:
        for device in platform.get_devices():
            if device.name not in device_names:
                device_names.append(device.name)
            else:
                device_names.append(f"{platform.name}:{device.name}")
    return device_names


def get_available_devices(aliases: bool = True) -> dict[str, "Device"]:
    """
    Get the names of the available OpenCL platforms and devices. Name is device name,
    with an alias of platform:device name.

    Returns: a dictionary mapping names to devices, suitable for use with get_yapocis_device

    """
    platforms = get_platforms()
    devices = {}
    i = 0
    for platform in platforms:
        for device in platform.get_devices():
            if device.name not in devices:
                devices[device.name] = device
            else:
                devices[f"{platform.name}:{device.name}"] = device
            if aliases:
                devices[i] = device
            i += 1
    return devices


def is_pocl(device) -> bool:
    """Whether an OpenCL device is PoCL's (Portable Computing Language: OpenCL on the CPU).

    Its device names vary ("cpu", "pthread-<the CPU's name>"), so it is known by the driver's
    version string ("OpenCL 3.0 PoCL 7.2 ...", "OpenCL 1.2 pocl HSTR: ...") or its platform's
    name. PoCL is not a target (the maintainer, 2026-11-30: "Do not bother with PoCL -- revert
    to rustcpu if PoCL is the only OpenCL available"): it is never the default device while
    another exists, and `yapocis.core.get_backend` leaves OpenCL when it is the only one.
    """
    try:
        if "pocl" in str(device.version).lower():
            return True
        return "portable computing language" in str(device.platform.name).lower()
    except Exception:
        return False


def only_pocl() -> bool:
    """Whether OpenCL has devices here and every one of them is PoCL's."""
    devices = list(get_available_devices(aliases=False).values())
    return bool(devices) and all(is_pocl(d) for d in devices)


def pick_default_device(device_names: list[str]) -> str:
    dns = {dn.lower(): dn for dn in device_names if isinstance(dn, str)}
    preferences = ("nvidia", "amd", "intel")
    for preference in preferences:
        for dn in dns.keys():
            if preference in dn and "cpu" not in dn:
                return dns[dn]
    for preference in preferences:
        for dn in dns.keys():
            if preference in dn and "cpu" in dn:
                return dns[dn]
    return device_names[-1]


def get_device(device_name: str | None = None) -> "Device":
    """
    Get a device that is an exact or approximate match for device name, which can also be an numeric index,
    and if None, will be the first device found.

    Args:
        device_name: if present, either a name or string/int that can be index into the device dictionary

    Returns: an OpenCL device as wrapped by PyOpenCL

    """
    device_name = (
        os.environ.get("YAPOCIS_DEVICE", None) if device_name is None else device_name
    )
    devices = get_available_devices()
    if not devices:
        raise RuntimeError("No OpenCL devices found")
    device_names = list(devices.keys())
    if not device_name:
        # PoCL is not a default while another device exists (see is_pocl)
        hardware = [n for n in device_names if isinstance(n, str) and not is_pocl(devices[n])]
        device_name = pick_default_device(hardware or device_names)
        print(f"Defaulting to {device_name}")
    if device_name not in devices:
        try:
            engine_index = int(device_name)
        except ValueError:
            raise RuntimeError(
                f"{device_name} not an available device or device index  {device_names}"
            )
        except TypeError:
            raise RuntimeError(f"{device_name} not a string or integer")
        return get_device(device_names[engine_index])
    return device_name, devices[device_name]
