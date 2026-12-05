import numpy as np
import torch


def _is_bf16(dtype):
    name = str(dtype).lower()
    return "bfloat16" in name or "bf16" in name


def impl(x):
    """BesselI0e 参考实现。

    y = exp(-|x|) * I0(x)，其中 I0 为第一类零阶修正贝塞尔函数。
    采用 torch.special.i0e 作为权威参考（与 scipy.special.i0e 一致，误差 < 1e-7），
    该实现内部对 I0 做了指数缩放，数值稳定、不会溢出。
    """
    orig_dtype = x.dtype
    is_bf16 = _is_bf16(orig_dtype)

    # bf16/fp16 统一升到 fp32 计算，最后转回原 dtype
    if is_bf16 or orig_dtype == np.float16:
        xf = x.astype(np.float32)
    else:
        xf = np.asarray(x, dtype=np.float32)

    y = torch.special.i0e(torch.from_numpy(np.ascontiguousarray(xf))).detach().numpy()

    # np.asarray 保证 0-D 输入也返回 ndarray，而不是 numpy 标量
    if is_bf16:
        from ml_dtypes import bfloat16
        return np.asarray(y, dtype=bfloat16)
    return np.asarray(y, dtype=orig_dtype)
