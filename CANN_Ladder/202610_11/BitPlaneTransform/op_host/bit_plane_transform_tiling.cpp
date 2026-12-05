/*!
 * \file bit_plane_transform_tiling.cpp
 * \brief BitPlaneTransform 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/bit_plane_transform_tiling_data.h"
#include "../op_kernel/bit_plane_transform_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

// 算子规模上限与结构常量（与 samples/reference.py 对齐）
static constexpr int64_t BIT_PLANE_MAX_N = 1LL << 20; // N 与 n 的上限 2^20
static constexpr int64_t BIT_PLANE_GROUP = 32;        // 每组固定 32 行
static constexpr int64_t BIT_PLANE_UB_GROUPS = 4;     // 每轮 UB 循环处理的组数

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

// 从属性表读取 direction 与 n；属性未实例化时按算子定义默认值处理。
static const char* GetDirectionAttr(gert::TilingContext* context)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() < 1) {
        return nullptr;
    }
    return attrs->GetStr(0);
}

static const int64_t* GetNAttr(gert::TilingContext* context)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() < 2) {
        return nullptr;
    }
    return attrs->GetInt(1);
}

static bool IsValidChannel(int64_t c)
{
    return c == 1 || c == 4 || c == 8 || c == 16 || c == 32;
}

static ge::graphStatus BitPlaneTransformTilingFunc(gert::TilingContext* context)
{
    // TODO: 实现 Tiling 逻辑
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

    BitPlaneTransformTilingData* tiling = context->GetTilingData<BitPlaneTransformTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& inShape = EnsureNotScalar(inputShape->GetOriginShape());
    OP_CHECK_IF(inShape.GetDimNum() != 2 && inShape.GetDimNum() != 3,
        OP_LOGE(context, "input rank must be 2 or 3"), return ge::GRAPH_FAILED);

    const char* direction = GetDirectionAttr(context);
    if (direction == nullptr) {
        direction = "transpose";
    }
    const int64_t* nPtr = GetNAttr(context);
    const int64_t n = (nPtr == nullptr) ? -1 : *nPtr;

    // 计算「有效元素数」T 与通道数 C。两个方向都满足：
    //   组数 G = ceil(T / (32 * C))
    //   transpose: T = N*C，C 为输入第二维
    //   inverse  : T = n*C，C = (8*C)/8 为输入第二维除以 8
    // TilingData 的 totalNum 用符号承载方向：transpose 记 +T，inverse 记 -T。
    // 这样 kernel 无需额外字段即可区分两个方向的 GM 布局。
    int64_t validNum = 0;
    int64_t channel = 0;
    if (inShape.GetDimNum() == 2 && strcmp(direction, "transpose") == 0) {
        const int64_t N = inShape.GetDim(0);
        const int64_t C = inShape.GetDim(1);
        OP_CHECK_IF(n != -1, OP_LOGE(context, "transpose requires n == -1"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(N < 1 || N > BIT_PLANE_MAX_N, OP_LOGE(context, "N out of range"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(!IsValidChannel(C), OP_LOGE(context, "C must be one of 1/4/8/16/32"), return ge::GRAPH_FAILED);
        validNum = N * C;
        channel = C;
    } else if (inShape.GetDimNum() == 3 && strcmp(direction, "inverse") == 0) {
        const int64_t G = inShape.GetDim(0);
        const int64_t Q = inShape.GetDim(1);
        const int64_t four = inShape.GetDim(2);
        OP_CHECK_IF(four != 4 || (Q % 8) != 0, OP_LOGE(context, "require [G, 8*C, 4]"), return ge::GRAPH_FAILED);
        const int64_t C = Q / 8;
        OP_CHECK_IF(!IsValidChannel(C), OP_LOGE(context, "C must be one of 1/4/8/16/32"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(n < 1 || n > BIT_PLANE_MAX_N, OP_LOGE(context, "n out of range"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(G != CeilDiv(n, BIT_PLANE_GROUP),
            OP_LOGE(context, "inverse requires G == ceil(n/32)"), return ge::GRAPH_FAILED);
        validNum = -(n * C);
        channel = C;
    } else {
        OP_LOGE(context, "invalid direction or input rank");
        return ge::GRAPH_FAILED;
    }

    // TilingData 语义约定（结构不可改，3 个 int64 字段）：
    //   totalNum    = 带符号的有效元素数：transpose 记 +N*C，inverse 记 -n*C
    //                 （符号用于 kernel 区分两个方向的 GM 布局）
    //   blockFactor = 每核分到的组数
    //   ubFactor    = 通道数 C
    // 由 kernel 侧推导：G = ceil(|totalNum| / (32 * ubFactor))
    // TODO: 设置 tiling 数据
    tiling->totalNum = validNum;
    tiling->ubFactor = channel;

    const int64_t absValidNum = (validNum < 0) ? -validNum : validNum;
    const int64_t groupNum = CeilDiv(absValidNum, BIT_PLANE_GROUP * channel);

    // 多核切分：按组数均分，核数上限为 min(coreNum, groupNum)，并回修消除空转核。
    int64_t usedCoreNum = (groupNum < coreNum) ? groupNum : coreNum;
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }
    int64_t blockFactor = CeilDiv(groupNum, usedCoreNum);
    // 回修：若 ceil 导致最后一核无数据，则收缩核数。
    while (usedCoreNum > 1 && (usedCoreNum - 1) * blockFactor >= groupNum) {
        usedCoreNum--;
    }
    tiling->blockFactor = blockFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(BITPLANETRANSFORM_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(BITPLANETRANSFORM_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForBitPlaneTransform([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct BitPlaneTransformCompileInfo {};

IMPL_OP_OPTILING(BitPlaneTransform).Tiling(BitPlaneTransformTilingFunc).TilingParse<BitPlaneTransformCompileInfo>(TilingParseForBitPlaneTransform);

} // namespace optiling
