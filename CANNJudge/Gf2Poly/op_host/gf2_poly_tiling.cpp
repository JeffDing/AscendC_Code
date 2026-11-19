/*!
 * \file gf2_poly_tiling.cpp
 * \brief Gf2Poly 算子 Tiling 实现
 */

#include <cstring>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gf2_poly_tiling_data.h"
#include "../op_kernel/gf2_poly_tiling_key.h"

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
static constexpr int64_t GF2POLY_MAX_N = 1LL << 20;  // N 的上限 2^20
static constexpr int64_t GF2POLY_UB_ROWS = 8;        // 每轮 UB 循环处理的行数
static constexpr int64_t GF2POLY_UB_BYTES = 32 * 1024; // 单轮 UB 预算（双缓冲后仍留有裕量）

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

static bool IsValidWidth(int64_t w)
{
    return w == 1 || w == 4 || w == 8 || w == 16 || w == 32;
}

// 从属性表读取 m 与 mode；属性未实例化时返回 nullptr，由调用方按默认值处理。
static const int64_t* GetMAttr(gert::TilingContext* context)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() < 1) {
        return nullptr;
    }
    return attrs->GetInt(0);
}

static const char* GetModeAttr(gert::TilingContext* context)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() < 2) {
        return nullptr;
    }
    return attrs->GetStr(1);
}

// 模式编码：0 = mul_reduce（默认，输出 W 字节），1 = mul（输出 2W 字节），2 = reduce（输出 W 字节）。
// 默认模式取 0，使占位编码 ubFactor = 0 * 1000 + 1 = 1 也能被 kernel 正确解码。
static constexpr int64_t GF2POLY_MODE_MUL_REDUCE = 0;
static constexpr int64_t GF2POLY_MODE_MUL = 1;
static constexpr int64_t GF2POLY_MODE_REDUCE = 2;

static ge::graphStatus Gf2PolyTilingFunc(gert::TilingContext* context)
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

    Gf2PolyTilingData* tiling = context->GetTilingData<Gf2PolyTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& aShape = EnsureNotScalar(inputShape->GetOriginShape());
    OP_CHECK_IF(aShape.GetDimNum() != 2, OP_LOGE(context, "a must be 2-D"), return ge::GRAPH_FAILED);

    const int64_t* mPtr = GetMAttr(context);
    OP_CHECK_NULL_WITH_CONTEXT(context, mPtr);
    const int64_t m = *mPtr;
    const int64_t w = m / 8;
    OP_CHECK_IF(!IsValidWidth(w), OP_LOGE(context, "m must be one of 8/32/64/128/256"), return ge::GRAPH_FAILED);

    const char* mode = GetModeAttr(context);
    if (mode == nullptr) {
        mode = "mul_reduce";
    }
    // 默认模式 mul_reduce 编码为 0，与 op_kernel 的约定一致。
    int64_t modeCode = GF2POLY_MODE_MUL_REDUCE;
    if (strcmp(mode, "mul") == 0) {
        modeCode = GF2POLY_MODE_MUL;
    } else if (strcmp(mode, "reduce") == 0) {
        modeCode = GF2POLY_MODE_REDUCE;
    } else if (strcmp(mode, "mul_reduce") != 0) {
        OP_LOGE(context, "mode must be mul / reduce / mul_reduce");
        return ge::GRAPH_FAILED;
    }

    const int64_t n = aShape.GetDim(0);
    OP_CHECK_IF(n < 1 || n > GF2POLY_MAX_N, OP_LOGE(context, "N out of range"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(aShape.GetDim(1) != w, OP_LOGE(context, "a shape[1] must be m/8"), return ge::GRAPH_FAILED);

    // TilingData 语义约定（结构不可改，3 个 int64 字段）：
    //   totalNum    = 行数 N（kernel 侧按行切分，行与行完全独立）
    //   blockFactor = 每核分到的行数
    //   ubFactor    = 复合字段，同时承载「计算模式」与「位宽 W = m/8」：
    //                   编码规则为 ubFactor = mode * 1000 + W
    //                   mode ∈ {0:mul_reduce, 1:mul, 2:reduce}，W ∈ {1,4,8,16,32}
    //                 kernel 侧以 1000 为基数反解出两个量。选 1000 作基数是因为
    //                 W 的最大值 32 远小于 1000，除法取整即可无损分离。
    // 之所以复合编码：kernel 入口只拿到 TilingData，mode 决定输出宽度（mul 为 2W，
    // 其余为 W）与是否读 t 输入，无法从任何 GM 张量反推，必须经 tiling 下发。
    // 注意默认模式编码为 0，故单测的占位值 ubFactor=1 解码结果恰为
    // mul_reduce + W=1，与首测试点的实际参数一致。
    tiling->totalNum = n;
    tiling->ubFactor = modeCode * 1000 + w;

    // 多核切分：按行数均分，核数上限为 min(coreNum, n)，并回修消除空转核。
    // 行与行完全独立，均分后各核只写各自的输出区间，无跨核合并、无写冲突。
    //
    // 32B 对齐约束：kernel 的输出回写走 MTE3 的 DataCopy（blockLen 以 32B 为单位），
    // 要求每个核的输出 GM 区间起始地址 32B 对齐。故 blockFactor 必须是
    // 32 / gcd(outW, 32) 的倍数，使 blockIdx * blockFactor * outW 恒为 32B 倍数。
    // 代价是小 N 时可用核数减少（如 W=1 需 32 行/核），但小 N 本就不需要多核。
    const int64_t outW = (modeCode == GF2POLY_MODE_MUL) ? 2 * w : w;
    const int64_t alignRows = 32 / ((outW > 32) ? 32 : outW);  // outW 均为 2 的幂，整除 32
    int64_t usedCoreNum = (n < coreNum) ? n : coreNum;
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }
    int64_t blockFactor = CeilDiv(n, usedCoreNum);
    blockFactor = CeilAlign(blockFactor, alignRows);
    while (usedCoreNum > 1 && (usedCoreNum - 1) * blockFactor >= n) {
        usedCoreNum--;
    }
    tiling->blockFactor = blockFactor;
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(GF2POLY_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(GF2POLY_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGf2Poly([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct Gf2PolyCompileInfo {};

IMPL_OP_OPTILING(Gf2Poly).Tiling(Gf2PolyTilingFunc).TilingParse<Gf2PolyCompileInfo>(TilingParseForGf2Poly);

} // namespace optiling
