/*!
 * \file dot_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _DOT_TILING_DATA_H_
#define _DOT_TILING_DATA_H_

// workspace 每核槽位字节数：DataCopyPad/DataCopy 的 GM 地址须 32B 对齐（align 指令要求）
constexpr int64_t WS_SLOT_BYTES = 32;
constexpr int64_t WS_ALIGN = 512;

struct DotTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    int64_t coreNum = 1;      // 参与计算的核数（SetBlockDim 的值）
};
#endif
