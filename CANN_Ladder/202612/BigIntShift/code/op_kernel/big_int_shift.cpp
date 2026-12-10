/*!
 * \file big_int_shift.cpp
 * \brief BigIntShift 算子 kernel 入口
 */

#include "big_int_shift.h"

enum class BigIntShiftTilingKey : uint32_t
{
    TILING_KEY_BIGINTSHIFT_MODE_0 = 0,
    TILING_KEY_BIGINTSHIFT_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void big_int_shift(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(BigIntShiftTilingData);
    GET_TILING_DATA_WITH_STRUCT(BigIntShiftTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(BigIntShiftTilingKey::TILING_KEY_BIGINTSHIFT_MODE_1)) {
        NsBigIntShift::BigIntShift<uint32_t> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
