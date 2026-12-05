/*!
 * \file dot_tiling.cpp
 * \brief Dot 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/dot_tiling_data.h"
#include "../op_kernel/dot_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;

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

static ge::graphStatus DotTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    DotTilingData* tiling = context->GetTilingData<DotTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 元素总数（x1/x2 同形 [N]）
    gert::Shape curShape = EnsureNotScalar(inputShape->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < curShape.GetDimNum(); i++) {
        totalNum *= curShape.GetDim(i);
    }

    // 多核切分：每核 blockFactor 个元素。多核阈值 N >= coreNum^2 * (WS_SLOT_BYTES/esz)
    // （esz=元素字节数；fp32/int32=4 -> 8 元素/32B，fp16/bf16=2 -> 16 元素/32B），保证：
    // 1) blockFactor >= coreNum*WS_SLOT_BYTES/esz，各核(j>=1)数据段起点
    //    j*blockFactor*esz >= 槽区末端 coreNum*WS_SLOT_BYTES（32B 对齐槽），
    //    kernel 写 x1 槽位不覆盖其他核未读数据；
    // 2) 无空核（(coreNum-1)*CeilDiv(N,coreNum) < N）。
    // 小 N 走单核（blockFactor = totalNum），免跨核同步，且槽区不越界。
    auto dtype = inputDesc->GetDataType();
    int64_t esz = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) ? 2 : 4;
    int64_t stride = WS_SLOT_BYTES / esz; // 32B 槽间隔对应的元素数
    bool multiCore = totalNum >= coreNum * coreNum * stride;
    tiling->totalNum = totalNum;
    tiling->blockFactor = multiCore ? CeilDiv(totalNum, coreNum) : totalNum;
    tiling->coreNum = coreNum;

    // 每次 UB 循环处理的元素数量（256 对齐，预留 10% 余量）
    // VECIN 双缓冲 2*BUFFER_NUM*sizeof(T) + 浮点 VECCALC 2*sizeof(ACC)，统一 16B/元素
    int64_t bytesPerEle = 16;
    int64_t ubFactor = FloorDiv(static_cast<int64_t>(ubSize) * 9 / 10, bytesPerEle);
    ubFactor = FloorAlign(ubFactor, UB_FACTOR_ALIGN);
    if (ubFactor < UB_FACTOR_ALIGN) {
        ubFactor = UB_FACTOR_ALIGN;
    }
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(coreNum));

    // workspace：0（kernel 不使用 workspace——跨核通信走 x1 输入缓冲，ReduceSum
    // 的 sharedTmpBuffer 用 UB。本环境写用户 workspace 会破坏同一 executor 的
    // 第 2 次 kernel 执行，故完全不申请）
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;

    // 根据输入 dtype 选择 tilingKey：fp16->MODE_0, fp32->MODE_1, bf16->MODE_2, int32->MODE_3
    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(DOT_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(DOT_TPL_SCH_MODE_2);
    } else if (dtype == ge::DT_INT32) {
        tilingKey = GET_TPL_TILING_KEY(DOT_TPL_SCH_MODE_3);
    } else {
        tilingKey = GET_TPL_TILING_KEY(DOT_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForDot([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct DotCompileInfo {};

IMPL_OP_OPTILING(Dot).Tiling(DotTilingFunc).TilingParse<DotCompileInfo>(TilingParseForDot);

} // namespace optiling
