/*!
 * \file conv2d_backward_weight_tiling.h
 * \brief Conv2dBackwardWeight tiling 数据定义
 */

#ifndef _I_CONV2DBACKWARDWEIGHT_TILING_H_
#define _I_CONV2DBACKWARDWEIGHT_TILING_H_

#include <cstdint>
#include <cstring>
#include "../../../op_kernel/conv2d_backward_weight_tiling_data.h"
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

inline void InitTilingData(uint8_t *tiling, Conv2dBackwardWeightTilingData *constData)
{
    memcpy(constData, tiling, sizeof(Conv2dBackwardWeightTilingData));
}

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData;                                             \
    InitTilingData(tilingArg, &tilingData)

#define GET_TILING_DATA(tilingData, tilingArg) \
    Conv2dBackwardWeightTilingData tilingData;          \
    InitTilingData(tilingArg, &tilingData)

#endif
