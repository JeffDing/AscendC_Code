import numpy as np
import torch


def _is_bf16(dtype):
    name = str(dtype).lower()
    return "bfloat16" in name or "bf16" in name


def impl(x, axes, keep_dims=False):
    """ReduceLogSumExp 参考实现（直接调用对标 torch 接口，高精度）。

    输入/输出均为 numpy ndarray；内部统一升到 float64 后调用 torch.logsumexp
    （其内部为 max-shift 数值稳定实现），再转回原 dtype。
    语义与 torch.logsumexp(x, dim=axes, keepdim=keep_dims) 一致。
    """
    orig_dtype = x.dtype
    is_bf16 = _is_bf16(orig_dtype)

    dim = tuple(int(a) for a in np.asarray(axes).flatten().tolist())

    # 0-D 输入只有一个元素，logsumexp 等于该元素本身。
    # 部分 torch 版本对 dim=() 会直接报错，这里显式返回，顺便保证返回 ndarray。
    if x.ndim == 0:
        if dim:
            raise ValueError("axes must be empty for a 0-D input")
        if is_bf16:
            from ml_dtypes import bfloat16
            return np.asarray(x, dtype=bfloat16)
        return np.asarray(x, dtype=orig_dtype)

    # 升 float64 计算（取真值口径），避免长轴归约的 fp32 累加误差
    xf = np.ascontiguousarray(x.astype(np.float64))
    yn = torch.logsumexp(torch.from_numpy(xf), dim=dim, keepdim=bool(keep_dims)).detach().numpy()

    if is_bf16:
        from ml_dtypes import bfloat16
        return np.asarray(yn, dtype=bfloat16)
    return np.asarray(yn, dtype=orig_dtype)
