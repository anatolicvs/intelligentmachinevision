"""Map an nvidia-smi GPU index to the EGL device index that MUJOCO_EGL_DEVICE_ID expects.

MUJOCO_EGL_DEVICE_ID indexes the list of eglQueryDevicesEXT, not the GPU list of nvidia-smi. The two lists can
differ: on a node with one V100, EGL lists 3 devices (two for the same DRM card, one without a card). So the GPU
index is not always a valid EGL index. This module matches both lists by the PCI address: nvidia-smi gives
pci.bus_id; EGL gives the DRM device file (EGL_DRM_DEVICE_FILE_EXT), and /sys/class/drm/cardN/device gives its
PCI address.

Usage (repository root, mujofil venv, MUJOCO_GL=egl):
  python -m integrations.mujofil.egl_devices            # the table of all EGL devices
  python -m integrations.mujofil.egl_devices --gpu 2    # prints the EGL index for GPU 2 (fallback: 2)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess

EGL_DRM_DEVICE_FILE_EXT = 0x3233


def egl_devices() -> list[dict]:
    """One row per EGL device: index, DRM device file, PCI address (lower case, domain 0000:...)."""
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    from mujoco.egl import egl_ext

    devs = egl_ext.eglQueryDevicesEXT()
    lib = ctypes.CDLL("libEGL.so.1")
    lib.eglGetProcAddress.restype = ctypes.c_void_p
    lib.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    query = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(
        lib.eglGetProcAddress(b"eglQueryDeviceStringEXT"))
    rows = []
    for i, d in enumerate(devs):
        s = query(ctypes.cast(d, ctypes.c_void_p).value, EGL_DRM_DEVICE_FILE_EXT)
        drm = s.decode() if s else None
        pci = None
        if drm:
            pci = os.path.basename(os.path.realpath(f"/sys/class/drm/{os.path.basename(drm)}/device")).lower()
        rows.append({"egl_index": i, "drm": drm, "pci": pci})
    return rows


def gpu_pci() -> list[str]:
    """PCI address of each nvidia-smi GPU, in the form of sysfs (0000:86:00.0)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"], capture_output=True,
                             text=True).stdout.split()
    except FileNotFoundError:  # no NVIDIA driver
        return []
    return [p.lower()[-12:] for p in out]


def egl_index(gpu: int) -> int:
    """First EGL device on the PCI address of nvidia-smi GPU `gpu`; the GPU index itself if none matches."""
    pcis = gpu_pci()
    if gpu < len(pcis):
        for r in egl_devices():
            if r["pci"] and r["pci"][-12:] == pcis[gpu]:
                return r["egl_index"]
    return gpu


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int)
    a = ap.parse_args()
    if a.gpu is not None:
        print(egl_index(a.gpu))
    else:
        print(json.dumps({"gpus": gpu_pci(), "egl": egl_devices()}, indent=1))


if __name__ == "__main__":
    main()
