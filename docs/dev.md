# QIE Dev Guide

## Configure & Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Produces `build/qie.metallib` and `build/_qie.cpython-312-darwin.so`.

## Run Tests

```bash
PYTHONPATH=build .venv/bin/pytest tests/test_scaffold.py -q
```

Model-dependent tests skip automatically if the download is unfinished.

## Adding a Kernel

1. Drop `src/kernels/<name>.metal` — include `"common.h"` for bf16 helpers.
2. Drop `tests/kernels/test_<name>.py` for the kernel test.
3. Rebuild: `cmake --build build -j` — no CMake or binding edits needed.

The CMake glob (`CONFIGURE_DEPENDS`) re-runs cmake automatically when
`.metal` files are added or removed.

## dispatch() Signature

```python
dev.dispatch(
    kernel: str,
    buffers: list[np.ndarray],       # contiguous; bound to [[buffer(i)]]
    grid: tuple[int, int, int],      # total threads (or threadgroup count)
    threadgroup: tuple[int, int, int],
    constants: dict[int, int|float|bool] = {},   # Metal function constants
    threadgroup_memory: list[int] = [],           # threadgroup mem sizes (bytes)
    outputs: list[int] | None = None,             # indices to copy back (None=all)
    dispatch_threadgroups: bool = False,          # True → dispatchThreadgroups
) -> float  # GPU time in ms
```

## BF16 Convention

NumPy has no bfloat16 dtype.  QIE kernels exchange BF16 as `uint16`
raw bit-patterns.  Use `python/qie/bf16.py`:

```python
from python.qie.bf16 import f32_to_bf16, bf16_to_f32
x_u16 = f32_to_bf16(x_f32)   # float32 → uint16 (RNE)
x_f32 = bf16_to_f32(x_u16)   # uint16 → float32
```

## Example Kernel Test

```python
# tests/kernels/test_my_kernel.py
import numpy as np
import pytest
import _qie
from python.qie.bf16 import f32_to_bf16, bf16_to_f32

@pytest.fixture(scope="module")
def dev():
    return _qie.Device()

def test_my_kernel(dev):
    n = 256
    x = f32_to_bf16(np.ones(n, dtype=np.float32))
    out = x.copy()
    dev.dispatch("my_kernel", [x, out], grid=(n,1,1), threadgroup=(64,1,1), outputs=[1])
    expected = f32_to_bf16(np.full(n, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(out, expected)
```

## MSL Version & Math Mode

Kernels compile with `-std=metal3.1 -fno-fast-math` (correctness reference;
enables bfloat, disables fast-math reassociation).
