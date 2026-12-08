"""
bf16.py — NumPy helpers for the BF16 (bfloat16) data type.

NumPy has no native bfloat16 dtype, so QIE kernels exchange BF16 data
as uint16 arrays containing the raw bit patterns.

Functions
---------
f32_to_bf16(a)   : float32 ndarray  ->  uint16 ndarray (bit patterns, RNE)
bf16_to_f32(u16) : uint16  ndarray  ->  float32 ndarray
"""

from __future__ import annotations

import numpy as np


def f32_to_bf16(a: np.ndarray) -> np.ndarray:
    """Convert float32 array to BF16 bit-patterns in uint16 (round-to-nearest-even).

    NaN inputs produce a quiet NaN bit-pattern (0x7FC0).
    Infinities and finite values round correctly.

    Parameters
    ----------
    a : array_like, dtype float32 (or convertible)

    Returns
    -------
    uint16 ndarray with the same shape, holding BF16 bit patterns.
    """
    a = np.asarray(a, dtype=np.float32)
    bits = a.view(np.uint32)

    nan_mask = np.isnan(a)

    # Top 16 bits form the BF16 candidate; bottom 16 bits are the rounding bits.
    top = (bits >> np.uint32(16)).astype(np.uint32)
    bot = (bits & np.uint32(0xFFFF)).astype(np.uint32)

    # Round-to-nearest-even:
    #   round up  if bot > 0x8000  (above midpoint)
    #   round up  if bot == 0x8000 and top LSB == 1  (at midpoint, round to even)
    round_up = (bot > np.uint32(0x8000)) | (
        (bot == np.uint32(0x8000)) & ((top & np.uint32(1)) != np.uint32(0))
    )
    top = top + round_up.astype(np.uint32)

    # Fix NaN: ensure a NaN float32 becomes a quiet NaN BF16 (non-zero mantissa).
    top = np.where(nan_mask, np.uint32(0x7FC0), top)

    return top.astype(np.uint16)


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert BF16 bit-patterns (uint16) to float32.

    BF16 occupies the top 16 bits of a float32, so conversion is a
    zero-extension shift.

    Parameters
    ----------
    u16 : array_like, dtype uint16

    Returns
    -------
    float32 ndarray with the same shape.
    """
    u16 = np.asarray(u16, dtype=np.uint16)
    bits32 = u16.astype(np.uint32) << np.uint32(16)
    return bits32.view(np.float32)
