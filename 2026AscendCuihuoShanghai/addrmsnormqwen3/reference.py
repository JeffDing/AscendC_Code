import numpy as np
from ml_dtypes import bfloat16
_BF16_DTYPE = np.dtype(bfloat16)


def impl(x1, x2, gamma, epsilon=1e-06):
    a1 = np.asarray(x1)
    a2 = np.asarray(x2)
    gm = np.asarray(gamma)
    if a1.dtype != _BF16_DTYPE or a2.dtype != _BF16_DTYPE or gm.dtype != _BF16_DTYPE:
        raise TypeError(f'Expected bfloat16 inputs, got x1={a1.dtype}, x2={a2.dtype}, gamma={gm.dtype}')
    if a1.ndim < 2 or a1.shape != a2.shape:
        raise ValueError(f'x1 and x2 must share rank>=2 shape, got x1={a1.shape}, x2={a2.shape}')
    if gm.shape != (a1.shape[-1],):
        raise ValueError(f'gamma shape must be ({a1.shape[-1]},), got {gm.shape}')
    eps = float(epsilon)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f'epsilon must be finite and > 0, got {epsilon}')
    x_fp32 = a1.astype(np.float32) + a2.astype(np.float32)
    mean_sq = np.mean(x_fp32 * x_fp32, axis=-1, dtype=np.float32)
    rstd = (1.0 / np.sqrt(mean_sq + np.float32(eps))).astype(np.float32)
    y_fp32 = x_fp32 * rstd[..., np.newaxis] * gm.astype(np.float32)
    return (y_fp32.astype(_BF16_DTYPE), rstd, x_fp32.astype(_BF16_DTYPE))
