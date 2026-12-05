/*!
 * \file gf2_poly.cpp
 * \brief Gf2Poly 算子 kernel 入口
 */

#include "gf2_poly.h"

enum class Gf2PolyTilingKey : uint32_t
{
    TILING_KEY_GF2POLY_MODE_0 = 0,
    TILING_KEY_GF2POLY_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void gf2_poly(GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR mod_poly, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Gf2PolyTilingData);
    GET_TILING_DATA_WITH_STRUCT(Gf2PolyTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(Gf2PolyTilingKey::TILING_KEY_GF2POLY_MODE_0)) {
        NsGf2Poly::Gf2Poly<half> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(Gf2PolyTilingKey::TILING_KEY_GF2POLY_MODE_1)) {
        NsGf2Poly::Gf2Poly<uint8_t> op;
        op.Init(a, b, t, mod_poly, y, &tilingData);
        op.Process();
    }
}
