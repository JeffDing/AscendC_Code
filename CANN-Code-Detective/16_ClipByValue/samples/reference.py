import numpy as np

def impl(x, clip_value_min, clip_value_max):
    # 验算函数：逐元素裁剪，y = max(min(x, clip_value_max), clip_value_min)
    # float64 中间计算，最后一次性转回输入 dtype
    dtype = x.dtype
    x64 = x.astype(np.float64)
    y = np.maximum(np.minimum(x64, clip_value_max.astype(np.float64)), clip_value_min.astype(np.float64))
    return y.astype(dtype)

if __name__ == "__main__":
    for dtype in (np.float16, np.float32):
        x = np.random.uniform(-10, 10, (8, 2)).astype(dtype)
        mn = np.random.uniform(-5, 0, (8, 2)).astype(dtype)
        mx = np.random.uniform(0, 5, (8, 2)).astype(dtype)
        y = impl(x, mn, mx)
        x64 = x.astype(np.float64)
        ref = np.maximum(np.minimum(x64, mx.astype(np.float64)), mn.astype(np.float64)).astype(dtype)
        ok = np.array_equal(y, ref)
        print("dtype={}, shape={}, output dtype={}, match={}".format(
            np.dtype(dtype).name, x.shape, y.dtype, ok))
