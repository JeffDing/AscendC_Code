/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t BLOCK_ALIGN_SIZE = 32;
constexpr int64_t BUFFER_NUM = 2;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

// 逐元素算子，输出 shape 即两个输入广播后的 shape，此处从输出 shape 反推元素总数
static int64_t GetTotalNum(gert::TilingContext* context)
{
    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    const gert::StorageShape* x2Shape = context->GetInputShape(1);
    const gert::StorageShape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return 0;
    }
    gert::Shape yStorageShape = EnsureNotScalar(yShape->GetStorageShape());
    int64_t num = yStorageShape.GetShapeSize();
    if (num > 0) {
        return num;
    }
    if (x1Shape == nullptr || x2Shape == nullptr) {
        return 0;
    }
    gert::Shape x1StorageShape = EnsureNotScalar(x1Shape->GetStorageShape());
    gert::Shape x2StorageShape = EnsureNotScalar(x2Shape->GetStorageShape());
    int64_t x1Num = x1StorageShape.GetShapeSize();
    int64_t x2Num = x2StorageShape.GetShapeSize();
    if (x1Num == x2Num) {
        return x1Num;
    }
    return 0;
}

static int64_t GetTypeSize(gert::TilingContext* context)
{
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return 0;
    }
    switch (inputDesc->GetDataType()) {
        case ge::DT_FLOAT:
            return static_cast<int64_t>(sizeof(float));
        case ge::DT_FLOAT16:
            return static_cast<int64_t>(sizeof(int16_t));
        case ge::DT_BF16:
            return static_cast<int64_t>(sizeof(int16_t));
        default:
            return 0;
    }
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

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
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

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    int64_t totalNum = GetTotalNum(context);
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "totalNum is invalid"), return ge::GRAPH_FAILED);

    int64_t typeSize = GetTypeSize(context);
    OP_CHECK_IF(typeSize == 0, OP_LOGE(context, "typeSize is 0"), return ge::GRAPH_FAILED);

    // UB 单次循环长度：两份输入加一份 bool 输出，整体按 32B 对齐
    int64_t bytesPerElement = 2 * typeSize + static_cast<int64_t>(sizeof(int8_t));
    int64_t ubFactor = FloorAlign(static_cast<int64_t>(ubSize) / bytesPerElement, BLOCK_ALIGN_SIZE);
    OP_CHECK_IF(ubFactor == 0, OP_LOGE(context, "ubFactor is 0"), return ge::GRAPH_FAILED);
    if (totalNum < ubFactor) {
        ubFactor = totalNum;
    }

    // 按核数切分，块大小按 ubFactor 对齐，避免尾块跨核
    int64_t blockFactor = CeilDiv(totalNum, coreNum);
    blockFactor = CeilAlign(blockFactor, ubFactor);
    if (blockFactor < MIN_SPLIT_THRESHOLD) {
        blockFactor = totalNum;
    }
    int64_t realCoreNum = CeilDiv(totalNum, blockFactor);

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(realCoreNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
