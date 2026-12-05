/*!
 * \file reduce_log_sum_exp_tiling.h
 * \brief ReduceLogSumExp tiling 数据定义
 */

#ifndef _I_REDUCELOGSUMEXP_TILING_H_
#define _I_REDUCELOGSUMEXP_TILING_H_

#include <cstdint>
#include <cstring>
#include "../../../op_kernel/reduce_log_sum_exp_tiling_data.h"
#include "tikicpulib.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "graph/c_types.h"
#include "ascendc/host_api/tiling/template_argument.h"

#ifndef __aicore__
#define __aicore__
#endif

#ifndef __gm__
#define __gm__
#endif

#ifndef __ubuf__
#define __ubuf__
#endif

inline void InitTilingData(uint8_t *tiling, ReduceLogSumExpTilingData *constData)
{
    memcpy(constData, tiling, sizeof(ReduceLogSumExpTilingData));
}

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData;                                             \
    InitTilingData(tilingArg, &tilingData)

#define GET_TILING_DATA(tilingData, tilingArg) \
    ReduceLogSumExpTilingData tilingData;          \
    InitTilingData(tilingArg, &tilingData)

#endif
