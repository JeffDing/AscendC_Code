import numpy as np
import torch
import torch.nn.functional as F


def _is_bf16(dtype):
    name = str(dtype).lower()
    return "bfloat16" in name or "bf16" in name


def impl(input_x, target, log_input=True, full=False, eps=1e-8, reduction="mean"):
    """PoissonNLLLoss 参考实现（直接调用对标 torch 接口，高精度）。

    语义与 torch.nn.functional.poisson_nll_loss(input, target, log_input, full, eps, reduction) 一致：
      - log_input=True : loss = exp(input) - target * input
      - log_input=False: loss = input - target * log(input + eps)
      - full=True      : 对 target > 1 的元素再加 Stirling 项
                         target*log(target) - target + 0.5*log(2*pi*target)
      - reduction      : none / sum / mean
    输入/输出均为 numpy ndarray；内部升 float32 调用 torch，再转回原 dtype。
    reduction 非 none 时输出 shape 统一为 [1]。
    """
    orig_dtype = input_x.dtype
    is_bf16 = _is_bf16(orig_dtype)

    if reduction not in ("none", "sum", "mean"):
        raise ValueError(f"unsupported reduction: {reduction!r}")

    # 注意不能用 np.ascontiguousarray：它会把 0-D 数组提升成 [1]。
    x = torch.from_numpy(np.asarray(input_x, dtype=np.float32))
    t = torch.from_numpy(np.asarray(target, dtype=np.float32))
    y = F.poisson_nll_loss(
        x, t, log_input=bool(log_input), full=bool(full), eps=float(eps), reduction=str(reduction)
    )
    yn = y.detach().numpy()
    if reduction != "none":
        yn = np.reshape(yn, (1,))
    else:
        # 0-D 输入时 torch 返回 0-D tensor；转成 0-D ndarray，保证 impl 返回 ndarray
        yn = np.asarray(yn)

    if is_bf16:
        from ml_dtypes import bfloat16
        return np.asarray(yn, dtype=bfloat16)
    return np.asarray(yn, dtype=orig_dtype)
