/*!
 * \file poisson_nll_loss_tiling.cpp
 * \brief PoissonNllLoss 算子 Tiling 实现
 */

#include <cstring>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/poisson_nll_loss_tiling_data.h"
#include "../op_kernel/poisson_nll_loss_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;

constexpr int64_t UB_FACTOR_ALIGN = 256;
// VECIN 双缓冲 x/t 各 2*BUFFER_NUM*sizeof(T) + fp32 升位 x2 + 临时 x2 + mask 1B +
// VECOUT 双缓冲（最坏 fp16），统一按 32B/元素
constexpr int64_t BYTES_PER_ELE = 32;
constexpr int64_t WS_SLOT_BYTES = 32; // 部分和槽 32B 对齐（DataCopyPad GM 地址要求）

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
    currentWorkspace[0] = 0; // 跨核通信走 x 输入缓冲（本环境 workspace 区 MTE 不可写，见 kernel 注释）
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus PoissonNllLossTilingFunc(gert::TilingContext* context)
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

    // ---- 属性解析（OPTIONAL，缺省用默认值）----
    bool logInput = true;
    bool full = false;
    float eps = 1e-8f;
    int64_t reductionMode = 2; // 0=none 1=sum 2=mean
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const bool* pLogInput = attrs->GetBool(0);
        if (pLogInput != nullptr) {
            logInput = *pLogInput;
        }
        const bool* pFull = attrs->GetBool(1);
        if (pFull != nullptr) {
            full = *pFull;
        }
        const float* pEps = attrs->GetFloat(2);
        if (pEps != nullptr) {
            eps = *pEps;
        }
        const char* pReduction = attrs->GetStr(3);
        if (pReduction != nullptr) {
            if (std::strcmp(pReduction, "none") == 0) {
                reductionMode = 0;
            } else if (std::strcmp(pReduction, "sum") == 0) {
                reductionMode = 1;
            } else {
                reductionMode = 2;
            }
        }
    }

    // ---- 元素总数（x/t 同形，0-8 维，标量按 [1]）----
    gert::Shape curShape = EnsureNotScalar(inputShape->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < curShape.GetDimNum(); i++) {
        totalNum *= curShape.GetDim(i);
    }

    // ---- 多核切分 ----
    // sum/mean 多核阈值 N >= coreNum^2*(WS_SLOT_BYTES/esz)（esz=输入元素字节数；
    // fp32=4 -> 8 元素/32B，fp16=2 -> 16 元素/32B）。槽区已改走 workspace（不占
    // 输入缓冲），该阈值现仅用于控制单核/多核边界：小 N 单核直写 y，免跨核
    // 同步开销；多核时保证 blockFactor 足够大。
    // reduction=none 无跨核通信，恒按多核切分（空核直接返回）。
    int64_t esz = (inputDesc->GetDataType() == ge::DT_FLOAT16) ? 2 : 4;
    int64_t stride = WS_SLOT_BYTES / esz;
    bool multiCore = (reductionMode == 0) || (totalNum >= coreNum * coreNum * stride);

    PoissonNllLossTilingData* tiling = context->GetTilingData<PoissonNllLossTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = multiCore ? CeilDiv(totalNum, coreNum) : totalNum;
    tiling->coreNum = coreNum;
    tiling->reductionMode = reductionMode;
    tiling->logInput = logInput ? 1 : 0;
    tiling->full = full ? 1 : 0;
    tiling->eps = eps;
    tiling->meanScale = (reductionMode == 2 && totalNum > 0) ? 1.0f / static_cast<float>(totalNum) : 1.0f;

    // ---- ubFactor（256 对齐，预留 10% 余量）----
    int64_t ubFactor = FloorDiv(static_cast<int64_t>(ubSize) * 9 / 10, BYTES_PER_ELE);
    ubFactor = FloorAlign(ubFactor, UB_FACTOR_ALIGN);
    if (ubFactor < UB_FACTOR_ALIGN) {
        ubFactor = UB_FACTOR_ALIGN;
    }
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(coreNum));

    // 根据输入 dtype 选择 tilingKey：fp16->MODE_0, fp32->MODE_1
    uint64_t tilingKey;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(POISSONNLLLOSS_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(POISSONNLLLOSS_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForPoissonNllLoss([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct PoissonNllLossCompileInfo {};

IMPL_OP_OPTILING(PoissonNllLoss).Tiling(PoissonNllLossTilingFunc).TilingParse<PoissonNllLossCompileInfo>(TilingParseForPoissonNllLoss);

} // namespace optiling
