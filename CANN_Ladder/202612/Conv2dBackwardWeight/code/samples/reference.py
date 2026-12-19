#!/usr/bin/python3
# -*- coding:utf-8 -*-
"""
Conv2dBackwardWeight算子golden实现
以 torch.nn.grad.conv2d_weight 计算卷积核权重梯度（wgrad）的结果为 golden

接口顺序与 JSON 的 input_desc + attr_desc 完全一致：
    impl(x, grad_output, kernel_h, kernel_w, stride=1, padding=0, dilation=1)

本题约定：
    - groups = 1，输入均为 4 维 (N, C, H, W) 的连续 ND 张量；
    - x / grad_output 支持 float16 / float32 且必须一致；
    - grad_output 的 shape 与 x 做前向卷积（相同 kernel/stride/padding/dilation）得到的输出一致；
    - 输出为权重梯度，shape = (C_out, C_in, kernel_h, kernel_w)；
    - 全部中间计算在 FLOAT32 中完成后单次 cast 回输入 dtype。
"""
import numpy as np
import torch
import torch.nn.grad


def _pair(value):
    """int / (int, int) 统一成 (h, w) 二元组"""
    if isinstance(value, (list, tuple)):
        return int(value[0]), int(value[1])
    return int(value), int(value)


def impl(x, grad_output, kernel_h, kernel_w, stride=1, padding=0, dilation=1):
    """Conv2dBackwardWeight算子golden实现（groups = 1）

    参数名与顺序与 JSON 的 input_desc + attr_desc 一致：
        x: (N, C_in, H_in, W_in) numpy 数组或 torch.Tensor，前向卷积的输入
        grad_output: (N, C_out, H_out, W_out) numpy 数组或 torch.Tensor，输出梯度
        kernel_h: int，卷积核高度
        kernel_w: int，卷积核宽度
        stride: int，卷积步长（H、W 方向相同），默认 1
        padding: int，卷积填充量（H、W 方向相同），默认 0
        dilation: int，卷积核膨胀率（H、W 方向相同），默认 1

    返回与输入同为 numpy 或同为 torch 的输出:
        grad_weight: (C_out, C_in, kernel_h, kernel_w)，dtype 与 x 一致
    """
    return_numpy = not isinstance(x, torch.Tensor)
    x_t = torch.as_tensor(x)
    orig_dtype = x_t.dtype
    go_t = torch.as_tensor(grad_output)

    x32 = x_t.float()
    go32 = go_t.float()

    kh, kw = int(kernel_h), int(kernel_w)
    weight_size = (go32.shape[1], x32.shape[1], kh, kw)

    grad_weight = torch.nn.grad.conv2d_weight(
        x32, weight_size, go32,
        stride=int(stride), padding=int(padding),
        dilation=int(dilation), groups=1,
    )

    grad_weight = grad_weight.to(orig_dtype)

    if return_numpy:
        return grad_weight.numpy()
    return grad_weight


if __name__ == "__main__":
    # 仅 1 个快速自检 case（小规模、不在 JSON 的 15 个用例中）：3×3 输入、2×2 全 1 输出梯度手算核对
    x = np.array([[[[1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                    [7.0, 8.0, 9.0]]]], dtype=np.float32)   # (1, 1, 3, 3)
    grad_output = np.ones((1, 1, 2, 2), dtype=np.float32)   # (1, 1, 2, 2)

    gw = impl(x, grad_output, kernel_h=2, kernel_w=2, stride=1, padding=0, dilation=1)
    expected = np.array([[[[12.0, 16.0],
                           [24.0, 28.0]]]], dtype=np.float32)  # (1, 1, 2, 2)
    assert gw.shape == (1, 1, 2, 2) and gw.dtype == np.float32
    np.testing.assert_allclose(gw, expected, rtol=0, atol=1e-6)

    gw_t = impl(torch.from_numpy(x), torch.from_numpy(grad_output), 2, 2, 1, 0, 1)
    assert isinstance(gw_t, torch.Tensor) and torch.allclose(gw_t, torch.from_numpy(gw))

    print(f"Self-check case: x=(1,1,3,3), grad_output=(1,1,2,2), k=(2,2), s=1, p=0, d=1, "
          f"grad_weight={tuple(gw.shape)}/{gw.dtype}")
    print("All tests passed!")
