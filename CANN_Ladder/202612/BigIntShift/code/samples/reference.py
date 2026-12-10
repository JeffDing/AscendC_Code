"""CPU reference for fixed-width logical shifts of little-endian words."""

import numpy as np


def impl(x, shift, direction="left"):
    if x.dtype != np.uint32 or x.ndim != 2:
        raise ValueError("x must be a uint32 matrix")
    batch, words = x.shape
    if not 1 <= batch <= 1048576 or not 1 <= words <= 128 or x.size > 8388608:
        raise ValueError("unsupported input shape")
    if direction not in ("left", "right") or not 0 <= shift <= 2147483647:
        raise ValueError("invalid shift attributes")

    width = 32 * words
    result = np.zeros_like(x)
    if shift >= width:
        return result
    mask = (1 << width) - 1
    for i, row in enumerate(x.astype("<u4", copy=False)):
        value = int.from_bytes(row.tobytes(), "little")
        if direction == "left":
            value = (value << int(shift)) & mask
        else:
            value >>= int(shift)
        result[i] = np.frombuffer(value.to_bytes(4 * words, "little"), dtype="<u4")
    return result
