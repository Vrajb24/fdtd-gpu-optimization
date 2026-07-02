"""
Array-backend abstraction: CuPy on a CUDA GPU, NumPy everywhere else.

Every module gets its array namespace from here (`xp`) so the same code
runs on a GPU server and on a CPU-only laptop. GPU-only features (raw
kernels) live behind `HAVE_GPU` checks in the solvers.
"""

import numpy as np

HAVE_GPU = False
cp = None

try:
    import cupy as _cp

    try:
        if _cp.cuda.runtime.getDeviceCount() > 0:
            cp = _cp
            HAVE_GPU = True
    except Exception:
        # CuPy installed but no usable device/driver — fall back silently.
        pass
except ImportError:
    pass

xp = cp if HAVE_GPU else np

DTYPE = np.float32


def asarray(a, dtype=DTYPE):
    """Move a host array to the active backend (device on GPU)."""
    return xp.asarray(a, dtype=dtype)


def to_host(a):
    """Return a NumPy copy of `a`, whatever backend it lives on.

    Checks the array's actual type rather than the HAVE_GPU flag so it
    stays correct even if callers monkeypatch HAVE_GPU (tests do)."""
    if cp is not None and isinstance(a, cp.ndarray):
        return cp.asnumpy(a)
    return np.asarray(a)


def synchronize():
    """Block until all queued GPU work has finished (no-op on CPU)."""
    if HAVE_GPU:
        cp.cuda.Device().synchronize()


def device_info():
    """Human-readable backend description for logs and the UI."""
    if HAVE_GPU:
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        return {"backend": "cupy", "device": props["name"].decode()}
    return {"backend": "numpy", "device": "CPU"}
