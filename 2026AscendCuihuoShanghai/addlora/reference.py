import numpy as np


def impl(
    y,
    x,
    weightB,
    indices,
    weightA=None,
    layer_idx=0,
    scale=0.001,
    y_offset=0,
    y_slice_size=-1
):
    y_out = np.array(y, dtype=np.float16, copy=True)
    y_f32 = np.asarray(y, dtype=np.float32)
    x_f32 = np.asarray(x, dtype=np.float32)
    wb_f32 = np.asarray(weightB, dtype=np.float32)
    if weightA is None or np.asarray(weightA).size == 0:
        wa_f32 = None
    else:
        wa_f32 = np.asarray(weightA, dtype=np.float32)
    idx_arr = np.asarray(indices, dtype=np.int32).reshape(-1)
    (W, L, H2, R) = wb_f32.shape
    lidx = 0 if layer_idx is None else int(layer_idx)
    sc = np.float32(0.001 if scale is None else scale)
    yoff = 0 if y_offset is None else int(y_offset)
    eff_slice = H2 if y_slice_size is None or int(y_slice_size) == -1 else int(y_slice_size)
    assert eff_slice == H2, f'Expected y_slice_size in {{-1, {H2}}}, got {y_slice_size}'
    assert 0 <= yoff and yoff + H2 <= y_out.shape[1], f'Slice [{yoff}, {yoff + H2}) exceeds H3={y_out.shape[1]}'
    if float(sc) == 0.0:
        return y_out
    for w in range(W):
        rows = np.nonzero(idx_arr == w)[0]
        if rows.size == 0:
            continue
        x_grp = x_f32[rows]
        if wa_f32 is not None:
            h = x_grp @ wa_f32[w, lidx].T
        else:
            h = x_grp
        delta = h @ wb_f32[w, lidx].T * sc
        updated = (y_f32[rows, yoff:yoff + H2] + delta).astype(np.float16)
        y_out[rows, yoff:yoff + H2] = updated
    return y_out
