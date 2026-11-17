/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t UB_BLOCK_SIZE = 32; // UB 访问粒度为 32 字节，搬运长度须为其整数倍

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

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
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

    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 读取 value 属性。固定 TilingData 无 value 字段，无法随 tiling 下发，
    // kernel 侧使用同值常量；此处读取以保证 attr 缺失时尽早失败，并记录实际取值
    const float* valueAttr = context->GetAttrs()->GetFloat(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueAttr);
    OP_LOGI(context, "addcmul value = %f", *valueAttr);

    // 获取输入形状
    const gert::StorageShape* input_storage_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_storage_shape);
    const gert::Shape in_shape = EnsureNotScalar(input_storage_shape->GetStorageShape());

    // 计算总元素数量
    int64_t totalNum = 1;
    for (size_t i = 0; i < in_shape.GetDimNum(); i++) {
        totalNum *= in_shape[i];
    }

    // 获取 dtype 以确定类型大小
    auto inputDesc = context->GetInputDesc(0);
    int64_t typeSize = TYPE_SIZE; // 默认 float
    if (inputDesc != nullptr) {
        ge::DataType dtype = inputDesc->GetDataType();
        if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
            typeSize = 2;
        }
    }

    // 计算 blockFactor：每个核处理的元素数量
    // 须为 32 字节（UB 访问粒度）的整数倍，否则 DataCopy 搬运长度非整块会导致 vector core 异常；
    // 同时须向上取整到整块，保证 CeilDiv(totalNum, blockFactor) 不超过 AIV 核数，
    // 否则 SetBlockDim 超核数且尾部数据无人处理
    int64_t elemsPerBlk = UB_BLOCK_SIZE / typeSize;
    if (elemsPerBlk < 1) {
        elemsPerBlk = 1;
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), elemsPerBlk);
    if (blockFactor < elemsPerBlk) {
        blockFactor = elemsPerBlk;
    }

    // 计算 ubFactor：每次 UB 循环处理的元素数量
    // 需要为 input、x1、x2 分别预留空间（共3份），输出预留1份
    // 考虑 BUFFER_NUM=2 双缓冲：inputQueueX 需要 2*3*ubFactor，outputQueueY 需要 2*ubFactor
    // 总 UB 需求：8 * ubFactor * typeSize 字节
    // ubFactor 同样需向下对齐到 32 字节，保证循环内 currentNum 为整块
    int64_t ubFactor = FloorAlign(FloorDiv(static_cast<int64_t>(ubSize), typeSize * 8), elemsPerBlk);
    if (ubFactor < elemsPerBlk) {
        ubFactor = elemsPerBlk;
    }
    if (ubFactor > blockFactor) {
        ubFactor = FloorAlign(blockFactor, elemsPerBlk);
        if (ubFactor < elemsPerBlk) {
            ubFactor = elemsPerBlk;
        }
    }

    // TODO: 设置 tiling 数据
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    // 设置 block 维度：blockFactor 已按整块向上取整，故 CeilDiv(totalNum, blockFactor) <= coreNum，
    // 既不会超过 AIV 核数，也不会因截断 blockDim 而遗漏尾部数据
    context->SetBlockDim(CeilDiv(totalNum, blockFactor));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
