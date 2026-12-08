"""
qie — Python wrapper for the _qie Metal inference engine extension.

The extension module (_qie) is imported from the build directory.
Set PYTHONPATH=build before importing, or install the package.

Usage
-----
    import qie
    dev = qie.Device()                      # auto-locates build/qie.metallib
    dev = qie.Device(metallib_path="/path/to/qie.metallib")
    gpu_ms = dev.dispatch("smoke_axpy_bf16",
                          buffers=[x_arr, y_arr, a_arr],
                          grid=(n, 1, 1),
                          threadgroup=(256, 1, 1),
                          constants={0: False},
                          outputs=[1])      # only write back y

The bf16 helpers are in qie.bf16.
"""

from __future__ import annotations

import _qie

# Re-export the C++ classes directly.
Device      = _qie.Device
SafeTensors = _qie.SafeTensors
Model       = _qie.Model

from . import bf16

__all__ = ["Device", "SafeTensors", "Model", "bf16"]
