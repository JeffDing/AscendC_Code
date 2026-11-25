import numpy as np

def impl(x1, x2):
    # 验算函数：逐元素比较 y = (x1 <= x2)，输出 bool
    # float64 中间计算，避免 fp16 精度差异影响比较结果
    return np.less_equal(x1.astype(np.float64), x2.astype(np.float64))

if __name__ == "__main__":
    for dtype in (np.float16, np.float32):
        x1 = np.random.uniform(-10, 10, (8, 2)).astype(dtype)
        x2 = np.random.uniform(-10, 10, (8, 2)).astype(dtype)
        y = impl(x1, x2)
        ref = np.less_equal(x1.astype(np.float64), x2.astype(np.float64))
        ok = np.array_equal(y, ref)
        print("dtype={}, shape={}, output dtype={}, match={}".format(
            np.dtype(dtype).name, x1.shape, y.dtype, ok))
