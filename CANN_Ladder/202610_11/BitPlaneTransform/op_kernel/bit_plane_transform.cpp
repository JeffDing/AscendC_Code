/*!
 * \file bit_plane_transform.cpp
 * \brief BitPlaneTransform 算子 kernel 入口
 */

#include "bit_plane_transform.h"

enum class BitPlaneTransformTilingKey : uint32_t
{
    TILING_KEY_BITPLANETRANSFORM_MODE_0 = 0,
    TILING_KEY_BITPLANETRANSFORM_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void bit_plane_transform(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(BitPlaneTransformTilingData);
    GET_TILING_DATA_WITH_STRUCT(BitPlaneTransformTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(BitPlaneTransformTilingKey::TILING_KEY_BITPLANETRANSFORM_MODE_0)) {
        NsBitPlaneTransform::BitPlaneTransform<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(BitPlaneTransformTilingKey::TILING_KEY_BITPLANETRANSFORM_MODE_1)) {
        NsBitPlaneTransform::BitPlaneTransform<uint8_t> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
