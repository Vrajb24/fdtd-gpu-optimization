"""
CUDA kernel loader.

Kernels live as .cu files next to this module so they get real syntax
highlighting and can be inspected/compiled outside Python. RawModule
compilation is lazy (first launch) and cached by CuPy on disk; we also
memoize the module objects per source file here.
"""

import functools
from pathlib import Path

KERNEL_DIR = Path(__file__).parent


@functools.lru_cache(maxsize=None)
def load_module(name: str):
    """Compile (lazily) and cache the RawModule for kernels/<name>.cu."""
    from ..backend import HAVE_GPU, cp

    if not HAVE_GPU:
        raise RuntimeError("CUDA kernels requested but no GPU backend.")
    source = (KERNEL_DIR / f"{name}.cu").read_text()
    return cp.RawModule(code=source, options=("-use_fast_math",))


def get_kernel(module_name: str, kernel_name: str):
    return load_module(module_name).get_function(kernel_name)
