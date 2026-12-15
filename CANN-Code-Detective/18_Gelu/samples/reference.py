import numpy as np

GELU_K = 0.7978845608028654  # sqrt(2/pi)
GELU_B = 0.044715            # 三次项系数

def impl(x):
    # 验算函数：逐元素 gelu（tanh 近似公式）
    # y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # float64 中间计算，最后一次性转回输入 dtype
    dtype = x.dtype
    x64 = x.astype(np.float64)
    inner = GELU_K * (x64 + GELU_B * x64 * x64 * x64)
    y = 0.5 * x64 * (1.0 + np.tanh(inner))
    return y.astype(dtype)

if __name__ == "__main__":
    for dtype in (np.float16, np.float32):
        x = np.random.uniform(-10, 10, (8, 2)).astype(dtype)
        y = impl(x)
        x64 = x.astype(np.float64)
        inner = GELU_K * (x64 + GELU_B * x64 * x64 * x64)
        ref = (0.5 * x64 * (1.0 + np.tanh(inner))).astype(dtype)
        ok = np.array_equal(y, ref)
        print("dtype={}, shape={}, output dtype={}, match={}".format(
            np.dtype(dtype).name, x.shape, y.dtype, ok))
