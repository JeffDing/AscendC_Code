/*!
 * \file big_int_add_sub_tiling_data.h
 * \brief tiling data struct
 *
 * BigIntAddSub：每行是一个 32*L 位有符号整数（低字在前，补码），
 * 输出比输入多一个字（L+1），容纳有符号和/差的符号扩展与进位。
 */

#ifndef _BIGINTADDSUB_TILING_DATA_H_
#define _BIGINTADDSUB_TILING_DATA_H_

#include <cstdint>

struct BigIntAddSubTilingData {
    int64_t totalNum = 0;     // 总输入元素数量 B*L
    int64_t blockFactor = 1;  // 每个核处理的输入元素数量（L 的倍数）
    int64_t ubFactor = 0;     // 每次 UB 循环处理的输入元素数量（L 的倍数）
    int64_t mode = 0;         // 0=add, 1=sub
    int64_t wordLen = 0;      // 每行机器字数 L
};

#endif // _BIGINTADDSUB_TILING_DATA_H_