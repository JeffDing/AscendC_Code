import numpy as np
import torch


def _is_bf16(dtype):
    name = str(dtype).lower()
    return "bfloat16" in name or "bf16" in name


def impl(x1, x2):
    """Dot 参考实现（直接调用对标 torch 接口，高精度累加）。

    输入为两个等长 1-D numpy ndarray，内部转 torch 后调用 torch.dot：
      - 整型：升 int64 累加，避免 int32 中间乘积/累加溢出；
      - 浮点：升 float64 累加（取真值口径），再转回原 dtype。
    输出统一为 shape [1]（torch.dot 返回 0-D，这里补成 [1]）。
    """
    orig_dtype = x1.dtype
    is_bf16 = _is_bf16(orig_dtype)

    if np.issubdtype(np.dtype(orig_dtype), np.integer):
        a = torch.from_numpy(np.ascontiguousarray(x1.astype(np.int64)))
        b = torch.from_numpy(np.ascontiguousarray(x2.astype(np.int64)))
        return np.array([int(torch.dot(a, b).item())], dtype=orig_dtype)

    a = torch.from_numpy(np.ascontiguousarray(x1.astype(np.float64)))
    b = torch.from_numpy(np.ascontiguousarray(x2.astype(np.float64)))
    yn = torch.dot(a, b).numpy()

    if is_bf16:
        from ml_dtypes import bfloat16
        return np.array([yn], dtype=bfloat16)
    return np.array([yn], dtype=orig_dtype)
