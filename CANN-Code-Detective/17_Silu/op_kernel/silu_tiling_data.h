/*!
 * \file silu_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SILU_TILING_DATA_H_
#define _SILU_TILING_DATA_H_

struct SiluTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};
#endif
