/*!
 * \file gf2k_mul_square_tiling.cpp
 * \brief Gf2kMulSquare 算子 Tiling 实现
 */

#include <string>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gf2k_mul_square_tiling_data.h"
#include "../op_kernel/gf2k_mul_square_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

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

static ge::graphStatus Gf2kMulSquareTilingFunc(gert::TilingContext* context)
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

    Gf2kMulSquareTilingData* tiling = context->GetTilingData<Gf2kMulSquareTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // TODO: 设置 tiling 数据
    // 从输入 shape 推导 N 与 k：输入为 [N, k/8]，k=8 或 128
    const gert::StorageShape* inShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShapePtr);
    const gert::Shape& inShape = inShapePtr->GetShape();
    int64_t dimNum = inShape.GetDimNum();
    int64_t N = (dimNum >= 1) ? inShape.GetDim(0) : 1;
    int64_t w = (dimNum >= 2) ? inShape.GetDim(1) : 1;
    int64_t k = w * 8;
    int64_t k128 = (k == 128) ? 1 : 0;

    // 从属性读取 operation（"mul" / "square"）
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const char* operation = attrs->GetStr(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, operation);
    int64_t square = (std::string(operation) == "square") ? 1 : 0;

    tiling->totalNum = N;
    tiling->blockFactor = CeilDiv(N, coreNum);

    // 计算每次 UB 循环处理的 chunk 行数。
    // kernel 每行需 3 份 32B 对齐的 UB 槽（a 输入、b 输入、输出），故每行固定占 96B；
    // 取 ubSize/96 以在不超出 UB 池的前提下最大化单轮行数、摊薄轮次开销。
    // k=128 额外收紧到 256 行：该路径每行计算量约 128 轮移位，单轮 256 行已足够摊薄，
    // 同时把 UB 占用控制在 24KB 量级，避免在 UB 较小的平台上有风险。
    int64_t chunk = static_cast<int64_t>(ubSize / 96);
    if (k128 != 0) {
        if (chunk > 256) { chunk = 256; }
    } else {
        if (chunk > 4096) { chunk = 4096; }
    }
    if (chunk < 1) { chunk = 1; }

    // ubFactor 编码：低 62 位 = chunk，bit62 = k128 标志，bit63 = square 标志
    int64_t ubFactor = chunk;
    if (k128 != 0) { ubFactor |= (1LL << 62); }
    if (square != 0) { ubFactor |= (1LL << 63); }
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(coreNum);

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(GF2KMULSQUARE_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(GF2KMULSQUARE_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGf2kMulSquare([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct Gf2kMulSquareCompileInfo {};

IMPL_OP_OPTILING(Gf2kMulSquare).Tiling(Gf2kMulSquareTilingFunc).TilingParse<Gf2kMulSquareCompileInfo>(TilingParseForGf2kMulSquare);

} // namespace optiling
