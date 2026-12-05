/*!
 * \file bessel_i0e_tiling.cpp
 * \brief BesselI0e 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/bessel_i0e_tiling_data.h"
#include "../op_kernel/bessel_i0e_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
// 每元素 UB 预算（字节）：VECIN 双缓冲 2*sizeof(T) + VECOUT 双缓冲 2*sizeof(T)
//   + 7 个 fp32 VECCALC 缓冲（xOrig/a/w1/w2/w3/常量3.75/常量1e30）28B + uint8 mask 1B
// 最坏情况（float32）：2*4 + 2*4 + 28 + 1 = 45，取 46
constexpr int64_t BYTES_PER_ELE = 46;
constexpr int64_t UB_FACTOR_ALIGN = 256;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus BesselI0eTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    BesselI0eTilingData* tiling = context->GetTilingData<BesselI0eTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 元素总数（0-8 维任意 ND shape，标量按 1 维处理）
    gert::Shape curShape = EnsureNotScalar(inputShape->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < curShape.GetDimNum(); i++) {
        totalNum *= curShape.GetDim(i);
    }

    // 多核切分：每核处理 blockFactor 个元素，不足的核空转返回
    tiling->totalNum = totalNum;
    tiling->blockFactor = CeilDiv(totalNum, coreNum);

    // 每次 UB 循环处理的元素数量（256 对齐，预留 10% 余量）
    int64_t ubFactor = FloorDiv(static_cast<int64_t>(ubSize) * 9 / 10, BYTES_PER_ELE);
    ubFactor = FloorAlign(ubFactor, UB_FACTOR_ALIGN);
    if (ubFactor < UB_FACTOR_ALIGN) {
        ubFactor = UB_FACTOR_ALIGN;
    }
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(coreNum));

    // 根据输入 dtype 选择 tilingKey：fp16->MODE_0, bf16->MODE_2, fp32->MODE_1
    uint64_t tilingKey;
    ge::DataType dtype = inputDesc->GetDataType();
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(BESSELI0E_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(BESSELI0E_TPL_SCH_MODE_2);
    } else {
        tilingKey = GET_TPL_TILING_KEY(BESSELI0E_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForBesselI0e([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct BesselI0eCompileInfo {};

IMPL_OP_OPTILING(BesselI0e).Tiling(BesselI0eTilingFunc).TilingParse<BesselI0eCompileInfo>(TilingParseForBesselI0e);

} // namespace optiling
