/*!
 * \file conv2d_backward_weight_tiling_data.h
 * \brief tiling data struct
 *
 * Conv2dBackwardWeight：计算卷积核权重梯度（wgrad）。
 *   输出 grad_weight 形状 (C_out, C_in, kernel_h, kernel_w)，
 *   每个元素 = Σ_n Σ_{h_out,w_out} x[n,C_in,h_in,w_in] * grad_output[n,C_out,h_out,w_out]，
 *   其中 h_in = h_out*stride - padding + kh*dilation（w_in 对称）。
 *   中间累加用 FLOAT32，最后 cast 回输入 dtype。
 */
#ifndef _CONV2DBACKWARDWEIGHT_TILING_DATA_H_
#define _CONV2DBACKWARDWEIGHT_TILING_DATA_H_

#include <cstdint>

struct Conv2dBackwardWeightTilingData {
    int64_t totalNum = 0;      // 总输出元素数 C_out * C_in * kh * kw
    int64_t blockFactor = 1;   // 每核处理的 (co,ci) 块数（块号 32B cache line 对齐）
    int64_t ubFactor = 0;      // 保留字段（兼容模板）
    int64_t N = 0;             // batch
    int64_t C_in = 0;          // 输入通道
    int64_t H_in = 0;          // 输入高
    int64_t W_in = 0;          // 输入宽
    int64_t C_out = 0;         // 输出通道（grad_output 的 C 维）
    int64_t H_out = 0;         // 输出高（grad_output 的 H 维）
    int64_t W_out = 0;         // 输出宽（grad_output 的 W 维）
    int64_t kernel_h = 0;      // 卷积核高
    int64_t kernel_w = 0;      // 卷积核宽
    int64_t stride = 1;        // 步长
    int64_t padding = 0;       // 填充
    int64_t dilation = 1;      // 膨胀率
    int64_t totalBlocks = 0;   // 块总数 C_out * C_in
    int64_t ciTile = 0;        // C_in 的 UB 切分大小（16 对齐，或 C_in < 16 时取 C_in）
    int64_t wTile = 0;         // w_out 方向分块大小
    int64_t winW = 0;          // x 平面列窗口宽（覆盖 wTile 个 w_out 所需的全部 w_in 列）
    int64_t redRowGroup = 0;   // 分块 fp32 累加：每 G 个 (n,h_out) 归约行 flush 一次（0→不分块/exact）
};
#endif // _CONV2DBACKWARDWEIGHT_TILING_DATA_H_
