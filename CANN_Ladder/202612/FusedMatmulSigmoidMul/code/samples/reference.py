#!/usr/bin/python3
# -*- coding:utf-8 -*-
"""FusedMatmulSigmoidMul算子golden实现
以 torch 组合实现的结果为 golden

Y[m, n, d] = attention[m, n, d] * sigmoid(sum_k x[m, k] * weight[n, k])

  x        : (M, K), bfloat16
  weight   : (N, K), bfloat16
  attention: (M, N, D), bfloat16
  y        : (M, N, D), bfloat16

计算流水线（中间结果全部为 FLOAT32）：
  1. G = x @ weight^T，FLOAT32 乘加、FLOAT32 累加；
  2. S = sigmoid(G)，FLOAT32 计算（正、负分支分别求值，避免 exp 溢出）；
  3. Y = round_to_bf16(attention * S)，attention 先转 FLOAT32 再相乘，
     只在输出处舍入一次。
"""

import numpy as np
import torch

_NP_NAME_TO_TORCH = {"bfloat16": torch.bfloat16}


def _is_numpy_bfloat16(x):
    """numpy 无原生 bf16，判题侧用 ml_dtypes.bfloat16 表示。"""
    return hasattr(x, "dtype") and getattr(x.dtype, "name", "") == "bfloat16"


def _dtype_of(x):
    """返回输入张量的目标输出 dtype（numpy 的 bf16 需经 ml_dtypes 识别）。"""
    if isinstance(x, torch.Tensor):
        return x.dtype
    name = getattr(np.asarray(x).dtype, "name", "")
    if name not in _NP_NAME_TO_TORCH:
        raise TypeError("only bfloat16 is supported")
    return _NP_NAME_TO_TORCH[name]


def _as_tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    arr = np.asarray(x)
    if _is_numpy_bfloat16(arr):
        return torch.from_numpy(arr.astype(np.float32))
    return torch.as_tensor(arr)


def _stable_sigmoid(z):
    """FLOAT32 稳定 sigmoid：正、负分支分别计算，避免 exp 溢出。"""
    pos = 1.0 / (1.0 + torch.exp(-z))
    exp_z = torch.exp(z)
    neg = exp_z / (1.0 + exp_z)
    return torch.where(z >= 0.0, pos, neg)


def impl(x, weight, attention):
    """FusedMatmulSigmoidMul算子golden实现

    参数名与顺序与 JSON 的 input_desc 一致：
        x:         (M, K) 张量，dtype 为 bfloat16；
        weight:    (N, K) 张量，dtype 为 bfloat16；
        attention: (M, N, D) 张量，dtype 为 bfloat16。

    返回与输入同为 numpy 或同为 torch 的 (M, N, D) bfloat16 输出。
    """
    return_numpy = not isinstance(x, torch.Tensor)
    x_t = _as_tensor(x)
    w_t = _as_tensor(weight)
    att_t = _as_tensor(attention)
    out_dtype = _dtype_of(x)

    if out_dtype is not torch.bfloat16:
        raise TypeError("only bfloat16 is supported")
    if x_t.dim() != 2 or w_t.dim() != 2 or att_t.dim() != 3:
        raise ValueError("x and weight must be 2-D, attention must be 3-D")
    if not (x_t.dtype == w_t.dtype == att_t.dtype):
        raise ValueError("x, weight and attention must have the same dtype")

    m, k = int(x_t.shape[0]), int(x_t.shape[1])
    n, k_w = int(w_t.shape[0]), int(w_t.shape[1])
    if k_w != k:
        raise ValueError(f"weight must be (N, {k}), got {tuple(w_t.shape)}")
    d = int(att_t.shape[-1])
    if tuple(att_t.shape) != (m, n, d):
        raise ValueError(f"attention must be ({m}, {n}, D), got {tuple(att_t.shape)}")
    if not (1 <= m <= 16384 and 1 <= n <= 16384 and 1 <= k <= 16384 and 1 <= d <= 16384):
        raise ValueError("M, N, K and D must each be in [1, 16384]")

    x32 = x_t.to(torch.float32)
    w32 = w_t.to(torch.float32)
    att32 = att_t.to(torch.float32)

    # G = x @ weight^T，点积沿 K 轴；FLOAT32 乘加、FLOAT32 累加。
    gate32 = torch.matmul(x32, w32.transpose(-1, -2))
    sig = _stable_sigmoid(gate32)

    # attention 已转 FLOAT32；与 FLOAT32 的 Gate 值相乘后只在输出处舍入一次。
    out = (att32 * sig.unsqueeze(-1)).to(out_dtype)

    if return_numpy:
        from ml_dtypes import bfloat16

        return out.float().numpy().astype(bfloat16)

    return out


if __name__ == "__main__":
    # 仅 1 个快速自检 case（小规模、不在 JSON 的用例中；numpy 传入，模拟判题调用）
    from ml_dtypes import bfloat16

    x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=bfloat16)
    weight = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=bfloat16)
    attention = np.array([[[1.0], [2.0]], [[3.0], [4.0]]], dtype=bfloat16)

    # G = x @ weight^T = [[1, 2], [3, 4]]；sigmoid 后乘 attention，结果舍入到 BF16。
    expected = np.array(
        [[[0.73046875], [1.7578125]], [[2.859375], [3.921875]]], dtype=bfloat16
    )
    y = impl(x, weight, attention)
    np.testing.assert_array_equal(y, expected)
    print(f"self-check: y.shape={y.shape}, y.dtype={y.dtype}")

    # torch 输入路径的一致性断言
    ty = impl(
        torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16),
        torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.bfloat16),
        torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]], dtype=torch.bfloat16),
    )
    assert isinstance(ty, torch.Tensor) and ty.dtype == torch.bfloat16
    np.testing.assert_array_equal(ty.float().numpy().astype(bfloat16), expected)

    print("All tests passed!")
