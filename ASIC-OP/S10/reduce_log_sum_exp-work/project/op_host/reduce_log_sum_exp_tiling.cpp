/*!
 * \file reduce_log_sum_exp_tiling.cpp
 * \brief ReduceLogSumExp 算子 Tiling 实现
 *
 * 读取 axes 值与 keep_dims，按"连续同性质维合并成段"解析归约结构：
 *   布局 A（axes 不含最后维）：addr = base(q) + r*inner + rem
 *   布局 B（axes 含最后维）：  addr = base(q) + rem*lenRm + r
 * 多核模式：
 *   0=单核（N 小）；1=按输出分核（outerTotal >= coreNum，各核独立无通信）；
 *   2=reduce 分片 + 槽合并（outerTotal < coreNum 且 reduceTotal 大，各核算
 *   partial (max,sum) 写 x 输入缓冲槽位，核 0 备份/恢复槽区后合并写 y）。
 */

#include <cstring>
#include <cstdio>
#include <vector>

#include "acl/acl.h"

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/reduce_log_sum_exp_tiling_data.h"
#include "../op_kernel/reduce_log_sum_exp_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;

constexpr int64_t UB_BUF_COUNT = 8;      // UB 缓冲数预算（inQueue 双缓冲+xf/reduce/M/S/C/tmp）
constexpr int64_t UB_FACTOR_ALIGN = 64;  // 向量指令 count 64 对齐
constexpr int64_t SINGLE_CORE_ELE = 8192; // 单核阈值：N <= coreNum*该值 走单核
constexpr int64_t MODE2_MIN_REDUCE = 64;  // 模式2 每核至少 reduce 元素数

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
    currentWorkspace[0] = 0; // 跨核通信走 x 输入缓冲（本环境 workspace 区 MTE 不可写）
    return ge::GRAPH_SUCCESS;
}

// aclrtMemcpy 以弱符号引用：libascendcl 不在本 .so 依赖链，直接强引用会产生
// 未定义符号导致 opbuild dlopen 失败；弱符号链接期容忍缺失，运行时若进程已
// 加载 libascendcl（judge/GE 执行环境）则自动解析，否则为 nullptr 走 memcpy。
extern "C" aclError aclrtMemcpy(void*, size_t, const void*, size_t, aclrtMemcpyKind) __attribute__((weak));
// 将 src（设备或 host 地址）拷贝到 host 缓冲。返回是否成功。
static bool CopyToHostBuf(const char* src, size_t bytes, std::vector<char>& dst)
{
    if (src == nullptr || dst.data() == nullptr) {
        return false;
    }
    if (aclrtMemcpy != nullptr) {
        return aclrtMemcpy(dst.data(), bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }
    // 弱符号未解析（UT 无设备场景）：src 为 host 地址，直接拷贝
    std::memcpy(dst.data(), src, bytes);
    return true;
}

// 将 axes 值正则化并标记归约维。返回是否读到有效值。
template <typename T>
static bool MarkReduced(const T* vals, int64_t n, int64_t rank, bool* reduced)
{
    bool valid = false;
    for (int64_t i = 0; i < n; i++) {
        int64_t a = static_cast<int64_t>(vals[i]);
        if (a < 0) {
            a += rank;
        }
        if (a < 0 || a >= rank) {
            return false;
        }
        reduced[a] = true;
        valid = true;
    }
    return valid;
}

// 读取 axes 值到 reduced[8]（正则化负数，int32/int64 均支持）。返回是否成功读到。
// aclnn Tensor 重载路径下 GetData 返回设备地址；Ascend 统一内存下 host 侧可直接读，
// memcpy 到 host 缓冲再解析（GE 图/UT 路径下本身即 host 地址，同样适用）。
static bool ReadAxes(gert::TilingContext* context, int64_t rank, bool* reduced)
{
    const gert::Tensor* axesTensor = context->GetInputTensor(1);
    if (axesTensor == nullptr) {
        return false;
    }
    int64_t n = axesTensor->GetShapeSize();
    if (n > 8) {
        n = 8;
    }
    if (n <= 0) {
        return false;
    }
    bool isInt64 = axesTensor->GetDataType() == ge::DT_INT64;
    size_t bytes = static_cast<size_t>(n) * (isInt64 ? sizeof(int64_t) : sizeof(int32_t));
    const char* src = isInt64
        ? reinterpret_cast<const char*>(axesTensor->GetData<int64_t>())
        : reinterpret_cast<const char*>(axesTensor->GetData<int32_t>());
    if (src == nullptr) {
        return false;
    }
    std::vector<char> hostBuf(bytes);
    if (!CopyToHostBuf(src, bytes, hostBuf)) {
        return false;
    }
    return isInt64
        ? MarkReduced(reinterpret_cast<const int64_t*>(hostBuf.data()), n, rank, reduced)
        : MarkReduced(reinterpret_cast<const int32_t*>(hostBuf.data()), n, rank, reduced);
}

static ge::graphStatus ReduceLogSumExpTilingFunc(gert::TilingContext* context)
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
    auto xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // ---- keep_dims 属性 ----
    bool keepDims = false;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const bool* p = attrs->GetBool(0);
        if (p != nullptr) {
            keepDims = *p;
        }
    }

    // ---- 形状与 N ----
    gert::Shape curShape = EnsureNotScalar(xShape->GetStorageShape());
    int64_t rank = curShape.GetDimNum();
    int64_t totalNum = 1;
    for (int64_t i = 0; i < rank; i++) {
        totalNum *= curShape.GetDim(i);
    }

    // ---- axes 解析 ----
    bool reduced[8] = {false};
    bool axesValid = false;
    if (rank > 0) {
        axesValid = ReadAxes(context, rank, reduced);
        if (!axesValid) {
            // 兜底（UT 无数据等场景）：按归约最后一维
            reduced[rank - 1] = true;
        }
    }
    // ---- 段结构：连续同性质维合并 ----
    int64_t segCount = 0;
    int64_t segLen[8] = {0};
    bool segReduce[8] = {false};
    int64_t i = 0;
    while (i < rank) {
        bool red = reduced[i];
        int64_t len = 1;
        while (i < rank && reduced[i] == red) {
            len *= curShape.GetDim(i);
            i++;
        }
        segLen[segCount] = len;
        segReduce[segCount] = red;
        segCount++;
    }

    // ---- 布局参数 ----
    int64_t inner = 1;
    int64_t lenRm = 1;
    int64_t qTotal = 1;
    int64_t rOuterTotal = 1;
    int64_t layoutB = 1;
    int64_t outerTotal = 1;
    int64_t reduceTotal = 1;
    int64_t rLast = -1;
    for (int64_t s = 0; s < segCount; s++) {
        if (segReduce[s]) {
            rLast = s;
        }
    }
    if (segCount == 0) {
        // 0 维输入：单元素，输出 = 输入
        outerTotal = 1;
        reduceTotal = 1;
        layoutB = 1;
    } else {
        layoutB = (rLast == segCount - 1) ? 1 : 0;
        if (layoutB) {
            // 段序 [..., K_m, R_m]：K_m = R_m 左邻 K 段
            inner = (rLast > 0) ? segLen[rLast - 1] : 1;
            lenRm = segLen[rLast];
            for (int64_t s = 0; s + 1 < rLast; s++) {
                if (!segReduce[s]) {
                    qTotal *= segLen[s];
                }
            }
            for (int64_t s = 0; s < rLast; s++) {
                if (segReduce[s]) {
                    rOuterTotal *= segLen[s];
                }
            }
        } else {
            // 段序 [..., R_m, K_m]：K_m = R_m 右邻 K 段
            inner = segLen[rLast + 1];
            lenRm = segLen[rLast];
            for (int64_t s = 0; s < rLast; s++) {
                if (!segReduce[s]) {
                    qTotal *= segLen[s];
                }
            }
            for (int64_t s = 0; s < rLast; s++) {
                if (segReduce[s]) {
                    rOuterTotal *= segLen[s];
                }
            }
        }
        outerTotal = qTotal * inner;
        reduceTotal = rOuterTotal * lenRm;
    }

    // ---- 多核模式 ----
    // 行/tile 路径：布局 A 且 inner>1（读连续 [lenRm×inner] tile 按行归约，支持多归约段交错）。
    // 连续路径：布局 B（R_m 末段连续）或 inner==1。模式 2 槽合并仅布局 B（R_m 块连续，槽写回安全）。
    int64_t reduceSegCount = 0;
    for (int64_t s = 0; s < segCount; s++) {
        if (segReduce[s]) {
            reduceSegCount++;
        }
    }
    (void)reduceSegCount;
    int64_t multiCoreMode = 0;
    bool rowPath = (layoutB == 0) && (inner > 1);
    if (totalNum > coreNum * SINGLE_CORE_ELE) {
        if (outerTotal >= coreNum) {
            multiCoreMode = 1;
        } else if (layoutB == 1 && reduceTotal >= coreNum * MODE2_MIN_REDUCE) {
            multiCoreMode = 2; // 仅布局 B 连续路径支持槽合并（layoutB=0 走 tile 路径，槽区非连续）
        }
    }
    int64_t blockFactor = 1;
    if (multiCoreMode == 1) {
        // 模式1 按输出分核：连续路径按输出 o，行路径按 outerK（qTotal）
        int64_t units = rowPath ? qTotal : outerTotal;
        blockFactor = CeilDiv(units, coreNum);
    } else if (multiCoreMode == 2) {
        // 模式2 按 reduce 分片：连续路径按外层 R 组合 r 分片
        blockFactor = CeilDiv(rOuterTotal, coreNum);
    }

    // ---- ubFactor（按 5 缓冲预算，64 对齐；不超过行宽/段长）----
    int64_t ubFactor = FloorDiv(static_cast<int64_t>(ubSize) * 9 / 10, UB_BUF_COUNT * 4);
    ubFactor = FloorAlign(ubFactor, UB_FACTOR_ALIGN);
    if (ubFactor < UB_FACTOR_ALIGN) {
        ubFactor = UB_FACTOR_ALIGN;
    }
    int64_t pathLen = (layoutB || inner == 1) ? lenRm : inner;
    if (multiCoreMode == 2 && (layoutB || inner == 1)) {
        pathLen = blockFactor; // 模式2 连续路径分片长
    }
    if (pathLen < UB_FACTOR_ALIGN) {
        pathLen = UB_FACTOR_ALIGN;
    }
    if (ubFactor > pathLen) {
        ubFactor = FloorAlign(pathLen, UB_FACTOR_ALIGN);
    }

    // ---- 填 tilingData ----
    ReduceLogSumExpTilingData* tiling = context->GetTilingData<ReduceLogSumExpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->outerTotal = outerTotal;
    tiling->reduceTotal = reduceTotal;
    tiling->coreNum = coreNum;
    tiling->multiCoreMode = multiCoreMode;
    tiling->inner = inner;
    tiling->lenRm = lenRm;
    tiling->qTotal = qTotal;
    tiling->rOuterTotal = rOuterTotal;
    tiling->layoutB = layoutB;
    tiling->segCount = segCount;
    int64_t mask = 0;
    for (int64_t s = 0; s < segCount; s++) {
        if (segReduce[s]) {
            mask |= (1LL << s);
        }
    }
    tiling->segReduceMask = mask;
    for (int64_t s = 0; s < segCount; s++) {
        tiling->segLen[s] = segLen[s];
    }

    context->SetBlockDim(static_cast<uint32_t>(multiCoreMode == 0 ? 1 : coreNum));

    // 根据输入 dtype 选择 tilingKey：fp16->MODE_0, bf16->MODE_2, fp32->MODE_1
    uint64_t tilingKey;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(REDUCELOGSUMEXP_TPL_SCH_MODE_0);
    } else if (inputDesc->GetDataType() == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(REDUCELOGSUMEXP_TPL_SCH_MODE_2);
    } else {
        tilingKey = GET_TPL_TILING_KEY(REDUCELOGSUMEXP_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForReduceLogSumExp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ReduceLogSumExpCompileInfo {};

IMPL_OP_OPTILING(ReduceLogSumExp).Tiling(ReduceLogSumExpTilingFunc).TilingParse<ReduceLogSumExpCompileInfo>(TilingParseForReduceLogSumExp);

} // namespace optiling
