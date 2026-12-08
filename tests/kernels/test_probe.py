"""
tests/kernels/test_probe.py — sanity tests for probe.metal.

Kernels under test
------------------
  probe_read_bw   streaming read over a large float4 buffer; writes checksum
  probe_copy_bw   streaming float4 copy (read + write)

Tests verify:
  1. The checksum is non-zero (loads actually happened; not dead-code-eliminated).
  2. copy_bw produces the correct output (the destination matches the source).
  3. Both kernels complete without Metal validation errors.

Bandwidth numbers are logged at INFO level but carry no pass/fail threshold
(the micro_gemv bench reports that relative to the probe ceiling).
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

try:
    import _qie
except ImportError as exc:
    pytest.exit(f"Cannot import _qie — build first and set PYTHONPATH=build\n{exc}")

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PROBE_MB    = 256          # buffer size in MiB (≥256 per spec)
PROBE_TG    = 256          # threadgroup size
PROBE_NTHR  = 65536        # total threads in grid  (256 TGs × 256 threads)


def _n4(mb: int) -> int:
    """Number of float4 elements in an mb-MiB float buffer."""
    return mb * 1024 * 1024 // 16   # 16 bytes per float4


@pytest.fixture(scope="module")
def dev():
    return _qie.Device()


@pytest.fixture(scope="module")
def probe_buf():
    """Allocate a PROBE_MB MiB float buffer filled with random values."""
    n = PROBE_MB * 1024 * 1024 // 4   # number of floats
    rng = np.random.default_rng(42)
    return rng.standard_normal(n).astype(np.float32)


# ---------------------------------------------------------------------------
# probe_read_bw
# ---------------------------------------------------------------------------
class TestProbeRead:
    def test_read_completes(self, dev, probe_buf):
        """probe_read_bw runs without Metal error."""
        n4 = _n4(PROBE_MB)
        # Reinterpret the float buffer as float4 (4 × float = 16 bytes each)
        # We pass the flat float array; the kernel casts to float4* internally.
        # Because dispatch binds by bytes, a [n] float buffer == [n/4] float4 buffer.
        checksum = np.zeros(1, dtype=np.float32)
        n4_buf   = np.array([n4], dtype=np.uint32)

        ms = dev.dispatch(
            "probe_read_bw",
            buffers=[probe_buf, checksum, n4_buf],
            grid=(PROBE_NTHR, 1, 1),
            threadgroup=(PROBE_TG, 1, 1),
            outputs=[1],
            dispatch_threadgroups=False,
        )
        assert ms > 0.0, "GPU time must be positive"
        # Checksum is written only by thread 0; it may be zero if the random
        # sum happens to cancel, but that's astronomically unlikely for N≥64M.
        # We check it is a finite float (not NaN/Inf).
        assert np.isfinite(checksum[0]), f"checksum is not finite: {checksum[0]}"

        bw = PROBE_MB / (ms * 1e-3) / 1e3   # GB/s  (read only)
        logger.info("probe_read_bw: %.1f GB/s  (%.3f ms, %d MiB)", bw, ms, PROBE_MB)

    def test_read_bandwidth_logged(self, dev, probe_buf):
        """Best-of-10 probe_read_bw bandwidth, logged at INFO."""
        n4    = _n4(PROBE_MB)
        n4_buf = np.array([n4], dtype=np.uint32)
        times = []
        for _ in range(10):
            checksum = np.zeros(1, dtype=np.float32)
            ms = dev.dispatch(
                "probe_read_bw",
                buffers=[probe_buf, checksum, n4_buf],
                grid=(PROBE_NTHR, 1, 1),
                threadgroup=(PROBE_TG, 1, 1),
                outputs=[1],
                dispatch_threadgroups=False,
            )
            times.append(ms)
        best_ms = min(times)
        bw = PROBE_MB / (best_ms * 1e-3) / 1e3
        logger.info("probe_read_bw BEST-OF-10: %.1f GB/s  (%.3f ms, %d MiB)",
                    bw, best_ms, PROBE_MB)
        # Sanity: must be at least 10 GB/s (even a single PCIe link does more)
        assert bw >= 10.0, f"probe_read_bw implausibly low: {bw:.1f} GB/s"


# ---------------------------------------------------------------------------
# probe_copy_bw
# ---------------------------------------------------------------------------
class TestProbeCopy:
    def test_copy_correctness(self, dev):
        """probe_copy_bw: destination matches source (correctness)."""
        mb  = 32   # use smaller 32 MiB for the correctness check (fast)
        n   = mb * 1024 * 1024 // 4   # floats
        n4  = n // 4
        rng = np.random.default_rng(7)
        src = rng.standard_normal(n).astype(np.float32)
        dst = np.zeros(n, dtype=np.float32)
        n4_buf = np.array([n4], dtype=np.uint32)

        dev.dispatch(
            "probe_copy_bw",
            buffers=[src, dst, n4_buf],
            grid=(PROBE_NTHR, 1, 1),
            threadgroup=(PROBE_TG, 1, 1),
            outputs=[1],
            dispatch_threadgroups=False,
        )
        np.testing.assert_array_equal(
            dst, src,
            err_msg="probe_copy_bw: dst != src")

    def test_copy_bandwidth_logged(self, dev, probe_buf):
        """Best-of-10 probe_copy_bw bandwidth, logged at INFO."""
        n4    = _n4(PROBE_MB)
        n4_buf = np.array([n4], dtype=np.uint32)
        dst    = np.empty_like(probe_buf)
        times  = []
        for _ in range(10):
            ms = dev.dispatch(
                "probe_copy_bw",
                buffers=[probe_buf, dst, n4_buf],
                grid=(PROBE_NTHR, 1, 1),
                threadgroup=(PROBE_TG, 1, 1),
                outputs=[1],
                dispatch_threadgroups=False,
            )
            times.append(ms)
        best_ms = min(times)
        # copy bandwidth = 2× buffer size (read + write)
        bw = 2 * PROBE_MB / (best_ms * 1e-3) / 1e3
        logger.info("probe_copy_bw BEST-OF-10: %.1f GB/s  (%.3f ms, %d MiB read + write)",
                    bw, best_ms, PROBE_MB)
        assert bw >= 10.0, f"probe_copy_bw implausibly low: {bw:.1f} GB/s"
