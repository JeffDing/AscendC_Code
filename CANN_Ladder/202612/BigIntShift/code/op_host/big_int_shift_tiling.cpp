/*!
 * \file big_int_shift_tiling.cpp
 * \brief BigIntShift 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/big_int_shift_tiling_data.h"
#include "../op_kernel/big_int_shift_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) return g_vec_1_shape;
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

static ge::graphStatus BigIntShiftTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    BigIntShiftTilingData* tiling = context->GetTilingData<BigIntShiftTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 读取输入 shape：[B, L]
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& inShape = EnsureNotScalar(inputShape->GetStorageShape());
    int64_t dimNum = inShape.GetDimNum();
    int64_t B = 1, L = 1;
    if (dimNum == 2) { B = inShape.GetDim(0); L = inShape.GetDim(1); }
    else if (dimNum == 1) { B = 1; L = inShape.GetDim(0); }
    else if (dimNum == 0) { B = 1; L = 1; }
    else {
        L = inShape.GetDim(dimNum - 1);
        B = 1;
        for (int64_t d = 0; d < dimNum - 1; d++) B *= inShape.GetDim(d);
    }
    if (B <= 0) B = 1;
    if (L <= 0) L = 1;
    int64_t totalNum = B * L;
    int64_t width = 32 * L;

    // 读取属性
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* shiftPtr = attrs->GetInt(0);
    int64_t shift = (shiftPtr != nullptr) ? *shiftPtr : 0;
    const char* dirStr = attrs->GetStr(1);
    int64_t direction = 0;
    if (dirStr != nullptr) {
        direction = (dirStr[0] == 'r' && dirStr[1] == 'i' && dirStr[2] == 'g' && dirStr[3] == 'h' && dirStr[4] == 't') ? 1 : 0;
    }

    int64_t s32 = shift / 32;
    int64_t sb = shift % 32;
    int64_t zeroRow = (shift >= width) ? 1 : 0;

    // 多核切分：blockFactor 是 8*L 的倍数（保证行对齐 + 输出 32B 对齐）
    constexpr int64_t E8 = 8;
    int64_t alignUnit = L * E8;
    if (alignUnit < 1) alignUnit = E8;
    int64_t blockFactor = CeilDiv(totalNum, coreNum);
    blockFactor = CeilAlign(blockFactor, alignUnit);
    if (blockFactor <= 0) blockFactor = alignUnit;
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);
    if (usedCoreNum <= 0) usedCoreNum = 1;
    if (usedCoreNum > coreNum) usedCoreNum = coreNum;

    // UB 切分：ubFactor 是 8*L 的倍数
    // loadBuf: align8(ubFactor + s32 + 8) 元素
    // yBuf: align8(ubFactor) 元素
    constexpr int64_t SAFETY_MARGIN = 16384;
    constexpr int64_t UB_FACTOR_CAP = 8192;
    int64_t ubFactorMax = (static_cast<int64_t>(ubSize) - 4 * s32 - 88 - SAFETY_MARGIN) / 8;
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
    tiling->shift = shift;
    tiling->direction = direction;
    tiling->wordLen = L;
    tiling->width = width;
    tiling->s32 = s32;
    tiling->sb = sb;
    tiling->zeroRow = zeroRow;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(BIGINTSHIFT_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(BIGINTSHIFT_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForBigIntShift([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct BigIntShiftCompileInfo {};

IMPL_OP_OPTILING(BigIntShift).Tiling(BigIntShiftTilingFunc).TilingParse<BigIntShiftCompileInfo>(TilingParseForBigIntShift);

} // namespace optiling
