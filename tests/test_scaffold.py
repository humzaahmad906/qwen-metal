"""
test_scaffold.py — Build-independent scaffold tests for the QIE engine.

Run with:
    PYTHONPATH=build .venv/bin/pytest tests/test_scaffold.py -q

Tests
-----
(a) smoke_axpy_bf16 dispatch vs numpy reference
(b) Pipeline cache: hit on second call, distinct pipeline with different constant
(c) Unknown kernel → Python exception, no crash
(d) bf16 helpers: round-trip and RNE edge cases
(e) JSON/descriptor fields from config.json (skip if model absent)
(f) SafeTensors: tensor count, shapes/dtypes, bit-exact data (skip if model absent)
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.path.join(_REPO, "models", "Qwen3.5-0.8B")
_ST_FILE = os.path.join(
    _MODEL_DIR, "model.safetensors-00001-of-00001.safetensors"
)
_CFG_FILE = os.path.join(_MODEL_DIR, "config.json")

_model_available = os.path.isfile(_ST_FILE) and os.path.isfile(_CFG_FILE)

# Check whether a download process is still running.
def _download_in_progress() -> bool:
    try:
        result = subprocess.run(
            ["pgrep", "-f", "hf download"], capture_output=True
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False

_skip_model = pytest.mark.skipif(
    not _model_available or _download_in_progress(),
    reason="Model not yet downloaded",
)

# ---------------------------------------------------------------------------
# Import _qie (requires PYTHONPATH=build)
# ---------------------------------------------------------------------------
try:
    import _qie
    from python.qie import bf16 as qie_bf16  # noqa: E402
except ImportError as _exc:
    pytest.exit(f"Cannot import _qie — build first and set PYTHONPATH=build\n{_exc}")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dev():
    """Create a _qie.Device once per test module."""
    return _qie.Device()  # auto-locates build/qie.metallib


# ---------------------------------------------------------------------------
# (a) smoke_axpy_bf16 vs numpy
# ---------------------------------------------------------------------------

def _axpy_numpy(a: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Reference BF16 AXPY in numpy: rounds via float32 math."""
    x_f = qie_bf16.bf16_to_f32(x)
    y_f = qie_bf16.bf16_to_f32(y)
    result_f = a * x_f + y_f
    return qie_bf16.f32_to_bf16(result_f)


def test_axpy_bf16_correctness(dev):
    rng = np.random.default_rng(42)
    n   = 1024
    x_f = rng.uniform(-2.0, 2.0, n).astype(np.float32)
    y_f = rng.uniform(-2.0, 2.0, n).astype(np.float32)
    a   = np.float32(1.5)

    x_u16 = qie_bf16.f32_to_bf16(x_f)
    y_u16 = qie_bf16.f32_to_bf16(y_f)
    a_buf = np.array([a], dtype=np.float32)

    # Metal writes into y; make a writable copy
    y_metal = y_u16.copy()

    gpu_ms = dev.dispatch(
        "smoke_axpy_bf16",
        buffers=[x_u16, y_metal, a_buf],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        constants={0: False},  # USE_FMA = False
        outputs=[1],           # only y is output
    )
    assert gpu_ms >= 0.0, "GPU time should be non-negative"

    expected = _axpy_numpy(float(a), x_u16, y_u16)
    # Allow ±1 ULP in bf16 space (rounding may differ by 1)
    diff = np.abs(y_metal.astype(np.int32) - expected.astype(np.int32))
    assert diff.max() <= 1, (
        f"Max BF16 ULP difference = {diff.max()}, mean = {diff.mean():.2f}"
    )


def test_axpy_bf16_use_fma(dev):
    """Same test but with USE_FMA=True (exercises function-constant True path)."""
    n   = 256
    x_u16 = qie_bf16.f32_to_bf16(np.ones(n, dtype=np.float32))
    y_u16 = qie_bf16.f32_to_bf16(np.ones(n, dtype=np.float32))
    a_buf = np.array([2.0], dtype=np.float32)
    y_metal = y_u16.copy()

    dev.dispatch(
        "smoke_axpy_bf16",
        buffers=[x_u16, y_metal, a_buf],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        constants={0: True},   # USE_FMA = True
        outputs=[1],
    )
    # 2*1 + 1 = 3 → bf16(3.0) = 0x4040
    expected_bf16 = qie_bf16.f32_to_bf16(np.full(n, 3.0, dtype=np.float32))
    assert np.array_equal(y_metal, expected_bf16), "FMA path produced wrong results"


# ---------------------------------------------------------------------------
# (b) Pipeline cache
# ---------------------------------------------------------------------------

def test_pipeline_cache_hit(dev):
    """Second dispatch with same constants reuses cached pipeline (no error)."""
    n   = 64
    x   = qie_bf16.f32_to_bf16(np.ones(n, np.float32))
    y   = qie_bf16.f32_to_bf16(np.ones(n, np.float32))
    a   = np.array([1.0], dtype=np.float32)

    t1 = dev.dispatch("smoke_axpy_bf16",
                      [x, y.copy(), a], (n, 1, 1), (64, 1, 1),
                      constants={0: False}, outputs=[1])
    t2 = dev.dispatch("smoke_axpy_bf16",
                      [x, y.copy(), a], (n, 1, 1), (64, 1, 1),
                      constants={0: False}, outputs=[1])
    # Both should succeed; second should not be dramatically slower (cache hit)
    assert t1 >= 0 and t2 >= 0


def test_distinct_pipeline_different_constant(dev):
    """Different function-constant value → distinct pipeline (both work correctly)."""
    n   = 64
    x   = qie_bf16.f32_to_bf16(np.ones(n, np.float32))
    y   = qie_bf16.f32_to_bf16(np.ones(n, np.float32))
    a   = np.array([2.0], dtype=np.float32)

    y_false = y.copy()
    y_true  = y.copy()

    dev.dispatch("smoke_axpy_bf16", [x, y_false, a], (n, 1, 1), (64, 1, 1),
                 constants={0: False}, outputs=[1])
    dev.dispatch("smoke_axpy_bf16", [x, y_true,  a], (n, 1, 1), (64, 1, 1),
                 constants={0: True},  outputs=[1])

    # Both should produce 2*1+1 = 3
    expected = qie_bf16.f32_to_bf16(np.full(n, 3.0, np.float32))
    assert np.array_equal(y_false, expected)
    assert np.array_equal(y_true,  expected)


# ---------------------------------------------------------------------------
# (c) Unknown kernel → Python exception, no crash
# ---------------------------------------------------------------------------

def test_unknown_kernel_raises(dev):
    x = np.zeros(4, dtype=np.uint16)
    with pytest.raises((RuntimeError, Exception)):
        dev.dispatch("this_kernel_does_not_exist_xyz",
                     buffers=[x], grid=(4, 1, 1), threadgroup=(4, 1, 1))


# ---------------------------------------------------------------------------
# (d) BF16 helpers — round-trip and RNE correctness
# ---------------------------------------------------------------------------

def test_bf16_roundtrip():
    """f32 → bf16 → f32 round-trip: representable bf16 values recover exactly."""
    # Create values that are exactly representable in bf16
    # (integer-multiple of bf16 step near 1.0)
    exact = np.array([0.0, 1.0, -1.0, 2.0, 0.5, 0.25, 128.0], dtype=np.float32)
    u16    = qie_bf16.f32_to_bf16(exact)
    back   = qie_bf16.bf16_to_f32(u16)
    np.testing.assert_array_equal(exact, back)


def test_bf16_nan_safe():
    """NaN inputs produce a NaN bf16 bit-pattern (not Inf)."""
    nan_f32 = np.array([float("nan"), float("-nan")], dtype=np.float32)
    u16     = qie_bf16.f32_to_bf16(nan_f32)
    # Must have exponent all-ones (0x7F80 masked) and non-zero mantissa
    exponent_mask = np.uint16(0x7F80)
    mantissa_mask = np.uint16(0x007F)
    assert np.all((u16 & exponent_mask) == exponent_mask), "NaN bf16 must have exp=0xFF"
    assert np.all((u16 & mantissa_mask) != 0),             "NaN bf16 must have non-zero mantissa"


def test_bf16_rne_midpoint_even():
    """Round-to-nearest-even: at exact midpoint, choose the even result."""
    # Float32 value whose bottom 16 bits are exactly 0x8000 (midpoint)
    # and whose top 16 bits (the bf16 candidate) have LSB = 1 (odd).
    # RNE should round UP (make it even).
    # Construct: take 1.0f (0x3F800000), add one bf16 ULP (0x0001_0000),
    # then set bottom 16 bits to 0x8000.
    # 0x3F810000 + 0x00008000 = 0x3F818000
    bits_odd = np.uint32(0x3F818000)
    # top16 = 0x3F81 (odd), so RNE rounds up → 0x3F82
    f_val = bits_odd.view(np.float32)
    u16   = qie_bf16.f32_to_bf16(np.array([f_val]))
    assert int(u16[0]) == 0x3F82, f"Expected 0x3F82 (round up to even), got {hex(u16[0])}"


def test_bf16_rne_midpoint_even_down():
    """At exact midpoint with even top, choose the even (keep) result."""
    # 0x3F808000: top16 = 0x3F80 (even), bot = 0x8000 → keep 0x3F80
    bits_even = np.uint32(0x3F808000)
    f_val = bits_even.view(np.float32)
    u16   = qie_bf16.f32_to_bf16(np.array([f_val]))
    assert int(u16[0]) == 0x3F80, f"Expected 0x3F80 (keep even), got {hex(u16[0])}"


def test_bf16_inf_preserved():
    """Positive and negative infinity pass through correctly."""
    infs = np.array([float("inf"), float("-inf")], dtype=np.float32)
    u16  = qie_bf16.f32_to_bf16(infs)
    back = qie_bf16.bf16_to_f32(u16)
    assert np.isposinf(back[0])
    assert np.isneginf(back[1])


# ---------------------------------------------------------------------------
# (e) JSON / ModelDescriptor via config.json
# ---------------------------------------------------------------------------

@_skip_model
def test_model_descriptor_fields():
    """Load config.json via _qie.Model and check key fields."""
    model = _qie.Model(_MODEL_DIR)
    info  = model.info()

    assert info["num_layers"] == 24,       f"Expected 24 layers, got {info['num_layers']}"
    assert info["hidden_size"] == 1024,    f"Expected hidden_size=1024"
    assert info["vocab_size"]  == 248320,  f"Expected vocab_size=248320"
    assert info["tensor_count"] == 488,    f"Expected 488 tensors, got {info['tensor_count']}"

    # Cross-check: open config directly and verify rope/layer details
    import json
    with open(_CFG_FILE) as f:
        cfg = json.load(f)
    tc = cfg["text_config"]

    # Layer 3 (0-indexed) should be full_attention
    layer_types = tc["layer_types"]
    assert layer_types[3] == "full_attention", (
        f"Layer 3 should be full_attention, got {layer_types[3]}"
    )

    # head_dim
    assert tc["head_dim"] == 256, f"head_dim expected 256, got {tc['head_dim']}"

    # rope_parameters
    rope = tc["rope_parameters"]
    assert rope["partial_rotary_factor"] == 0.25
    assert rope["mrope_section"] == [11, 11, 10]


# ---------------------------------------------------------------------------
# (f) SafeTensors — tensor count, shapes/dtypes, bit-exact data
# ---------------------------------------------------------------------------

@_skip_model
def test_safetensors_tensor_count():
    st = _qie.SafeTensors(_ST_FILE)
    names = st.names()
    assert len(names) == 488, f"Expected 488 tensors, got {len(names)}"


@_skip_model
def test_safetensors_dtype_shape():
    """Check dtype and shape of key tensors match reference parsed from raw header."""
    import json as _json
    with open(_ST_FILE, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr     = _json.loads(f.read(hdr_len).decode("utf-8"))

    ref = {k: v for k, v in hdr.items() if k != "__metadata__"}
    st  = _qie.SafeTensors(_ST_FILE)

    for name in st.names():
        dtype_got, shape_got, _ = st.info(name)
        entry   = ref[name]
        dtype_ref = entry["dtype"]
        shape_ref = entry["shape"]
        assert dtype_got == dtype_ref, (
            f"{name}: dtype {dtype_got!r} != {dtype_ref!r}"
        )
        assert list(shape_got) == shape_ref, (
            f"{name}: shape {list(shape_got)} != {shape_ref}"
        )


@_skip_model
def test_safetensors_data_embed_tokens():
    """embed_tokens.weight row 0 matches raw file bytes."""
    key = "model.language_model.embed_tokens.weight"

    # Reference: read raw bytes from file
    import json as _json
    with open(_ST_FILE, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr     = _json.loads(f.read(hdr_len).decode("utf-8"))
        ei      = hdr[key]
        data_start = 8 + hdr_len
        offset     = ei["data_offsets"][0]
        f.seek(data_start + offset)
        # First row: shape = [248320, 1024], BF16 → 1024 * 2 bytes
        raw = f.read(1024 * 2)
    ref_u16 = np.frombuffer(raw, dtype=np.uint16)

    # From _qie
    st      = _qie.SafeTensors(_ST_FILE)
    got     = st.numpy(key)   # uint16 bit patterns
    row0    = got[0]          # first row

    np.testing.assert_array_equal(
        row0, ref_u16,
        err_msg=f"{key} row 0 does not match reference bytes"
    )


@_skip_model
def test_safetensors_data_a_log():
    """A_log tensor (F32) matches reference float values bit-for-bit."""
    key = "model.language_model.layers.0.linear_attn.A_log"
    ref = np.array(
        [0.2578125, -2.03125, -2.125, -0.56640625, -2.609375, -2.25,
         -1.8046875, -2.984375, -6.59375, -0.66015625, -1.78125, -0.9140625,
         -1.6484375, -1.453125, -1.8984375, -2.609375],
        dtype=np.float32,
    )

    st  = _qie.SafeTensors(_ST_FILE)
    got = st.numpy(key).ravel()
    np.testing.assert_array_equal(
        got, ref,
        err_msg=f"{key} values do not match reference"
    )
