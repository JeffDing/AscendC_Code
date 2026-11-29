import numpy as np


def impl(
    x1,
    x2,
    scale,
    pertoken_scale,
    transpose_x1=False,
    transpose_x2=False
):
    a = np.asarray(x1, dtype=np.int64)
    b = np.asarray(x2, dtype=np.int64)
    if transpose_x1:
        a = np.swapaxes(a, -1, -2)
    if transpose_x2:
        b = np.swapaxes(b, -1, -2)
    acc = np.matmul(a, b).astype(np.float32)
    s_ch = np.asarray(scale, dtype=np.float32)[..., np.newaxis, :]
    s_tok = np.asarray(pertoken_scale, dtype=np.float32)[..., :, np.newaxis]
    out = acc * s_ch * s_tok
    return out.astype(np.float16)
