/*!
 * \file fused_matmul_sigmoid_mul.cpp
 * \brief FusedMatmulSigmoidMul 算子 kernel 入口
 *
 * tilingKey 与 tiling 中的 implMode 一致：
 *   0：AIV 纯向量实现（小规模 shape）
 *   1：cube + vector 融合实现（AIV 通过 KFC 驱动 AIC 完成 Gate 矩阵乘）
 */

#include "fused_matmul_sigmoid_mul.h"

enum class FusedMatmulSigmoidMulTilingKey : uint32_t
{
    TILING_KEY_FUSEDMATMULSIGMOIDMUL_MODE_0 = 0,
    TILING_KEY_FUSEDMATMULSIGMOIDMUL_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void fused_matmul_sigmoid_mul(GM_ADDR x, GM_ADDR weight, GM_ADDR attention, GM_ADDR y,
                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(FusedMatmulSigmoidMulTilingData);
    GET_TILING_DATA_WITH_STRUCT(FusedMatmulSigmoidMulTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(FusedMatmulSigmoidMulTilingKey::TILING_KEY_FUSEDMATMULSIGMOIDMUL_MODE_0)) {
        KERNEL_TASK_TYPE(0, KERNEL_TYPE_AIV_ONLY);
        NsFusedMatmulSigmoidMul::FusedMatmulSigmoidMul<bfloat16_t> op;
        op.Init(x, weight, attention, y, &tilingData);
        op.Process();
    }

    if constexpr (schMode == static_cast<uint32_t>(FusedMatmulSigmoidMulTilingKey::TILING_KEY_FUSEDMATMULSIGMOIDMUL_MODE_1)) {
        KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_1);
        AscendC::TPipe tPipe;
        using CubeOp = NsFusedMatmulSigmoidMul::FusedMatmulSigmoidMulCube<bfloat16_t>;
        typename CubeOp::MMType mm;
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), mm, &tilingData.mmTiling);
        CubeOp op;
        op.Init(x, weight, attention, y, workspace, &tilingData, &tPipe, &mm);
        op.Process();
    }
}
