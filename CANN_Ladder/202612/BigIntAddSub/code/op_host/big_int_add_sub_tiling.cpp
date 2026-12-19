/*!
 * \file big_int_add_sub_tiling.cpp
 * \brief BigIntAddSub 算子 Tiling 实现
 *
 * 输入 [B, L] uint32，输出 [B, L+1] uint32。每行独立做有符号大整数加/减。
 * 多核按行切分（blockFactor 为 8*L 的倍数，保证每核处理整行且输入 DataCopy 32B 对齐）；
 * UB 按行切分（ubFactor 为 8*L 的倍数），输出侧需 (ubFactor/L)*(L+1) 个元素。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/big_int_add_sub_tiling_data.h"
#include "../op_kernel/big_int_add_sub_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;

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

static ge::graphStatus BigIntAddSubTilingFunc(gert::TilingContext* context)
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

    BigIntAddSubTilingData* tiling = context->GetTilingData<BigIntAddSubTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 读取输入 shape：[B, L]
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& inShape = EnsureNotScalar(inputShape->GetStorageShape());
    int64_t dimNum = inShape.GetDimNum();
    int64_t B = 1, L = 1;
    if (dimNum == 2) {
        B = inShape.GetDim(0);
        L = inShape.GetDim(1);
    } else if (dimNum == 1) {
        B = 1;
        L = inShape.GetDim(0);
    } else if (dimNum == 0) {
        B = 1;
        L = 1;
    } else {
        L = inShape.GetDim(dimNum - 1);
        B = 1;
        for (int64_t d = 0; d < dimNum - 1; d++) {
            B *= inShape.GetDim(d);
        }
    }
    if (B <= 0) B = 1;
    if (L <= 0) L = 1;
    int64_t totalNum = B * L;

    // 读取属性：attr(0) = mode ("add" / "sub")
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const char* modeStr = (attrs != nullptr) ? attrs->GetStr(0) : nullptr;
    int64_t mode = 0;  // 0=add, 1=sub
    if (modeStr != nullptr && modeStr[0] == 's') {
        mode = 1;
    }

    // 多核切分：blockFactor 是 8*L 的倍数（保证行对齐 + 输入 DataCopy 32B 对齐）
    constexpr int64_t E8 = 8;
    int64_t alignUnit = L * E8;
    if (alignUnit < E8) alignUnit = E8;
    int64_t blockFactor = CeilDiv(totalNum, coreNum);
    blockFactor = CeilAlign(blockFactor, alignUnit);
    if (blockFactor <= 0) blockFactor = alignUnit;
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);
    if (usedCoreNum <= 0) usedCoreNum = 1;
    if (usedCoreNum > coreNum) usedCoreNum = coreNum;

    // UB 切分：ubFactor 是 8*L 的倍数
    // UB 占用 = aBuf(ubFactor) + bBuf(ubFactor) + outBuf((ubFactor/L)*(L+1))
    //         = 4 * (3*ubFactor + ubFactor/L) 字节 = 4*ubFactor*(3L+1)/L
    constexpr int64_t SAFETY_MARGIN = 16384;
    constexpr int64_t UB_FACTOR_CAP = 8192;
    int64_t coeffNum = 3 * L + 1;
    int64_t ubFactorMax = (static_cast<int64_t>(ubSize) - SAFETY_MARGIN) * L / (TYPE_SIZE * coeffNum);
    if (ubFactorMax > UB_FACTOR_CAP) ubFactorMax = UB_FACTOR_CAP;
    ubFactorMax = FloorAlign(ubFactorMax, alignUnit);
    if (ubFactorMax < alignUnit) ubFactorMax = alignUnit;
    int64_t ubFactor = ubFactorMax;
    if (ubFactor > blockFactor) ubFactor = blockFactor;
    ubFactor = FloorAlign(ubFactor, alignUnit);
    if (ubFactor < alignUnit) ubFactor = alignUnit;

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->mode = mode;
    tiling->wordLen = L;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey（输入固定 uint32 → mode 1）
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr &&
        (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(BIGINTADDSUB_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(BIGINTADDSUB_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForBigIntAddSub([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct BigIntAddSubCompileInfo {};

IMPL_OP_OPTILING(BigIntAddSub).Tiling(BigIntAddSubTilingFunc).TilingParse<BigIntAddSubCompileInfo>(TilingParseForBigIntAddSub);

}  // namespace optiling