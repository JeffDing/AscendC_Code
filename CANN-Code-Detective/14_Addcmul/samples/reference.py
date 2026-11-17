import numpy as np

def impl(input, x1, x2, value=1.0):
    # 验算函数：逐元素 addcmul，y = input + value * x1 * x2
    # float64 中间计算，最后一次性转回输入 dtype
    dtype = input.dtype
    y = input.astype(np.float64) + np.float64(value) * x1.astype(np.float64) * x2.astype(np.float64)
    return y.astype(dtype)

if __name__ == "__main__":
    for dtype in (np.float16, np.float32):
        input = np.random.uniform(-10, 10, (8, 2)).astype(dtype)
        x1 = np.random.uniform(-5, 5, (8, 2)).astype(dtype)
        x2 = np.random.uniform(-5, 5, (8, 2)).astype(dtype)
        y = impl(input, x1, x2, 0.5)
        ref = (input.astype(np.float64) + 0.5 * x1.astype(np.float64) * x2.astype(np.float64)).astype(dtype)
        ok = np.array_equal(y, ref)
        print("dtype={}, shape={}, output dtype={}, match={}".format(
            np.dtype(dtype).name, input.shape, y.dtype, ok))
