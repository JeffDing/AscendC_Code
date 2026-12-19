/*!
 * \file conv2d_backward_weight.cpp
 * \brief Conv2dBackwardWeight 算子 kernel 入口
 */

#include "conv2d_backward_weight.h"

enum class Conv2dBackwardWeightTilingKey : uint32_t
{
    TILING_KEY_CONV2DBACKWARDWEIGHT_MODE_0 = 0,
    TILING_KEY_CONV2DBACKWARDWEIGHT_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void conv2d_backward_weight(GM_ADDR x, GM_ADDR grad_output, GM_ADDR grad_weight, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Conv2dBackwardWeightTilingData);
    GET_TILING_DATA_WITH_STRUCT(Conv2dBackwardWeightTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(Conv2dBackwardWeightTilingKey::TILING_KEY_CONV2DBACKWARDWEIGHT_MODE_0)) {
        NsConv2dBackwardWeight::Conv2dBackwardWeight<half> op;
        op.Init(x, grad_output, grad_weight, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(Conv2dBackwardWeightTilingKey::TILING_KEY_CONV2DBACKWARDWEIGHT_MODE_1)) {
        NsConv2dBackwardWeight::Conv2dBackwardWeight<float> op;
        op.Init(x, grad_output, grad_weight, &tilingData);
        op.Process();
    }
}
