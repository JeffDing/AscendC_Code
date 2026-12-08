/*!
 * \file silu.cpp
 * \brief Silu 算子 kernel 入口
 */

#include "silu.h"

enum class SiluTilingKey : uint32_t
{
    TILING_KEY_SILU_MODE_0 = 0,
    TILING_KEY_SILU_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void silu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SiluTilingData);
    GET_TILING_DATA_WITH_STRUCT(SiluTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(SiluTilingKey::TILING_KEY_SILU_MODE_0)) {
        NsSilu::Silu<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(SiluTilingKey::TILING_KEY_SILU_MODE_1)) {
        NsSilu::Silu<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
