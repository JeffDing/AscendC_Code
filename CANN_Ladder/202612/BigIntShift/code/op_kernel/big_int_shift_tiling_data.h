/*!
 * \file big_int_shift_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _BIGINTSHIFT_TILING_DATA_H_
#define _BIGINTSHIFT_TILING_DATA_H_

#include <cstdint>

struct BigIntShiftTilingData {
    int64_t totalNum = 0;      // 总元素数量 B*L
    int64_t blockFactor = 1;   // 每个核处理的元素数量
    int64_t ubFactor = 0;      // 每次 UB 循环处理的元素数量
    int64_t shift = 0;         // 移位量
    int64_t direction = 0;     // 0=left, 1=right
    int64_t wordLen = 0;       // 每行机器字数 L
    int64_t width = 0;         // 总位宽 32*L
    int64_t s32 = 0;           // shift / 32
    int64_t sb = 0;            // shift % 32
    int64_t zeroRow = 0;       // shift >= width 时整行清零
};
#endif
