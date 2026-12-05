/*!
 * \file reduce_log_sum_exp_tiling_data.h
 * \brief tiling data struct
 *
 * 段结构：把 x 的 rank 个维按"是否归约"把连续同性质维合并成段
 * [K1, R1, K2, R2, ..., K_m, R_m]（K=非归约段，R=归约段，交替）。
 * R_m 为最后一个归约段，K_m 为紧邻的 K 段（布局 A 在 R_m 右侧、布局 B 在左侧）。
 * 通用地址公式（连续路径，BlockAddr 按段 stride 解码，支持任意段序列）：
 *   addr = Σ_{K 段} k_i*stride_i + Σ_{R 段, s≠R_m} r_j*stride_j + off(R_m 内)
 * 行路径（仅单归约段且布局 A、inner>1）：addr = base(q) + r*inner + rem
 * 其中 q 为外层 K 段坐标组合，r 为外层 R 段组合×lenRm+c 的线性 reduce 索引，
 * rem 为 K_m 内坐标。inner = prod(K_m)，lenRm = len(R_m)。
 */

#ifndef _REDUCELOGSUMEXP_TILING_DATA_H_
#define _REDUCELOGSUMEXP_TILING_DATA_H_

struct ReduceLogSumExpTilingData {
    int64_t totalNum = 0;       // 总元素数量 N = prod(shape)
    int64_t blockFactor = 1;    // 模式1: 每核输出元素数; 模式2: 每核 reduce 元素数
    int64_t ubFactor = 0;       // UB 分块元素数（fp32 域）
    int64_t outerTotal = 0;     // 输出元素数 prod(K)
    int64_t reduceTotal = 0;    // 每输出元素归约元素数 prod(R)
    int64_t coreNum = 1;        // AIV 核数
    int64_t multiCoreMode = 0;  // 0=单核 1=按输出分核 2=reduce 分片槽合并
    int64_t inner = 1;          // 最内 K 段长度
    int64_t lenRm = 1;          // 最内 R 段长度
    int64_t qTotal = 1;         // 外层 K 段组合数
    int64_t rOuterTotal = 1;    // 外层 R 段组合数
    int64_t layoutB = 1;        // 1=布局B（R_m 为最后段）0=布局A
    int64_t segCount = 0;       // 段数（0=0 维输入）
    int64_t segReduceMask = 0;  // bit i = 段 i 是否归约段
    int64_t segLen[8] = {0};    // 各段长度（stride 由后缀积推导）
};
#endif
