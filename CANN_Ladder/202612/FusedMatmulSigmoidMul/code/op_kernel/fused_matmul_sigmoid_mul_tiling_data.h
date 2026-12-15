/*!
 * \file fused_matmul_sigmoid_mul_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _FUSEDMATMULSIGMOIDMUL_TILING_DATA_H_
#define _FUSEDMATMULSIGMOIDMUL_TILING_DATA_H_

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

struct FusedMatmulSigmoidMulTilingData {
    /* ---------- 公共 shape ---------- */
    int64_t m = 0;         // x 行数
    int64_t n = 0;         // weight 行数（Gate 通道数）
    int64_t k = 0;         // 归约维长度
    int64_t d = 0;         // attention 最后一维长度
    int64_t implMode = 0;  // 0: AIV 纯向量实现；1: cube + vector 融合实现
    int64_t tileD = 0;     // UB 上 D 方向分块

    /* ---------- AIV 路径 ---------- */
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    int64_t totalRows = 0;    // m * n，Gate 输出元素个数
    int64_t rowsPerCore = 0;  // 每个核处理的 Gate 行数
    int64_t tileK = 0;        // UB 上 K 方向分块

    /* ---------- cube 路径 ---------- */
    TCubeTiling mmTiling;  // Gate matmul tiling
    int64_t segRows = 0;   // 每个段包含的 m 行数
    int64_t numSegs = 0;   // 段数
    int64_t mCores = 0;    // M 方向核数
    int64_t nCores = 0;    // N 方向核数
    int64_t singleM = 0;   // 每核负责的 m 行数
    int64_t singleN = 0;   // 每核负责的 n 列数
    int64_t nSegs = 0;     // N 方向段数（核数不足一次覆盖 N 时，每核循环处理多段）
    int64_t tileElems = 0; // AIV 单 tile 元素个数
    int64_t vecWidth = 0;  // AIV tile 列宽（8 的幂，bf16 行按 32B 对齐后一致）
    int64_t gTile = 0;     // 一次 sigmoid 的 Gate 元素个数
};
#endif
