import numpy as np
from ml_dtypes import bfloat16


def impl(x, dim=-1):
    orig_dtype = x.dtype
    xf = np.asarray(x, dtype=np.float32)
    axis = -1 if dim is None else int(dim)
    x_max = np.max(xf, axis=axis, keepdims=True)
    shifted = xf - x_max
    exp_x = np.exp(shifted)
    sum_exp = np.sum(exp_x, axis=axis, keepdims=True)
    y = exp_x / sum_exp
    return y.astype(orig_dtype)
