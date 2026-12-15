/*!
 * \file fused_matmul_sigmoid_mul_tiling.cpp
 * \brief FusedMatmulSigmoidMul 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/fused_matmul_sigmoid_mul_tiling_data.h"
#include "../op_kernel/fused_matmul_sigmoid_mul_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr int64_t MAX_DIM = 16384;
constexpr int64_t MAX_TILE = 4096;
constexpr int64_t UB_RESERVE = 16384;
// cube 路径：Gate 中间结果 workspace 上限（字节）、cube 启动门槛与 matmul 基本块
constexpr int64_t WS_BYTES_LIMIT = 128LL * 1024 * 1024;
constexpr int64_t CUBE_MIN_ROWS = 4096;
constexpr int64_t CUBE_MIN_K = 128;
constexpr int64_t CUBE_BASE_MN = 128;
constexpr int64_t CUBE_MAX_SINGLE_N = 128;  // 单核 N 上限（cube 输出行步进需 32B 对齐）
constexpr int64_t CUBE_MAX_ELEMS = 8192;
constexpr int64_t VEC_MIN_WIDTH = 64;
constexpr int64_t VEC_BIG_WIDTH = 512;
constexpr int64_t VEC_BYTES_PER_ELEM = 16;  // 广播/att fp32/att bf16/out bf16
constexpr int64_t VEC_UB_RESERVE = 96 * 1024;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNumAiv,
                                      int64_t& coreNumAic)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNumAiv = ascendcPlatform.GetCoreNumAiv();
    coreNumAic = ascendcPlatform.GetCoreNumAic();
    OP_CHECK_IF(coreNumAiv == 0, OP_LOGE(context, "coreNumAiv is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context, size_t size)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = size;
    return ge::GRAPH_SUCCESS;
}

static void FillCubeTiling(FusedMatmulSigmoidMulTilingData* tiling, int64_t N, int64_t K, int64_t singleM,
                           int64_t singleN, int64_t segRows, int64_t coreNum)
{
    TCubeTiling& t = tiling->mmTiling;
    t.usedCoreNum = static_cast<int32_t>(coreNum);
    // KFC 服务端（AIC）的迭代次数只由 tiling 的 M/N/baseM/baseN 决定（SetSingleShape 只改客户端
    // 的计数器），因此 M/N 必须描述"单核这一块"的大小，否则 AIC 会多迭代并写越界。
    t.M = static_cast<int32_t>(singleM);
    t.N = static_cast<int32_t>(singleN);
    t.Ka = static_cast<int32_t>(K);
    t.Kb = static_cast<int32_t>(K);
    t.singleCoreM = static_cast<int32_t>(singleM);
    t.singleCoreN = static_cast<int32_t>(singleN);
    t.singleCoreK = static_cast<int32_t>(K);

    int64_t baseM = CUBE_BASE_MN;
    if (baseM > singleM) {
        baseM = singleM;
    }
    // base 块不能超过单核负责的 N，否则 cube 会越过本核的输出区域写 GM
    int64_t baseN = CUBE_BASE_MN;
    int64_t nLimit = CeilAlign<int64_t>(singleN, 16);
    if (baseN > nLimit) {
        baseN = nLimit;
    }
    int64_t baseK = CUBE_BASE_MN;
    if (baseK > CeilAlign<int64_t>(K, 16)) {
        baseK = CeilAlign<int64_t>(K, 16);
    }
    t.baseM = static_cast<int32_t>(baseM);
    t.baseN = static_cast<int32_t>(baseN);
    t.baseK = static_cast<int32_t>(baseK);
    t.depthA1 = 2;
    t.depthB1 = 2;
    t.stepM = 1;
    t.stepN = 1;
    t.stepKa = 1;
    t.stepKb = 1;
    t.isBias = 0;
    t.transLength = 0;
    t.iterateOrder = 0;
    t.shareMode = 0;
    t.dbL0A = 1;
    t.dbL0B = 1;
    t.dbL0C = 0;
}

// 挑选 M/N 方向核划分。M、N 都按"覆盖式"切分：singleM/singleN 取 16 对齐的 2 的幂，
// 核数按 ceil(segRows/singleM)、ceil(N/singleN) 向上取整，最后一块由 SetTail 收尾，
// 因此不要求 segRows/N 被整除。硬约束只有两条：
//   baseM 必须整除 singleM（singleM <= 128 时 baseM = singleM；更大时 baseM = 128）
//   singleN <= 128，保证 baseN == singleN，Epilogue 的行步进与紧密平铺一致
// 核数不足一次覆盖 N 时每核循环 nSegs 段。返回 false 表示无合法划分，调用方退回 AIV。
static bool ChooseCubeGrid(int64_t N, int64_t segRows, int64_t coreNum, int64_t& mCores, int64_t& nCores,
                           int64_t& singleM, int64_t& singleN, int64_t& nSegs)
{
    int64_t bestCost = -1;
    int64_t bestMc = 0;
    int64_t bestNc = 0;
    int64_t bestSm = 0;
    int64_t bestSn = 0;
    int64_t bestSegs = 0;
    for (int64_t sm = 16; sm <= segRows; sm *= 2) {
        if (sm > CUBE_MAX_SINGLE_N && sm % CUBE_MAX_SINGLE_N != 0) {
            continue;
        }
        int64_t mc = CeilDiv(segRows, sm);
        if (mc > coreNum) {
            continue;
        }
        for (int64_t sn = 16; sn <= CUBE_MAX_SINGLE_N; sn *= 2) {
            // 已知限制：N 方向的非满列块（curN < singleN）在 mCores > 1 时 cube 的紧密写入
            // 布局不可靠（实测 bad≈5%~7%），因此要求 singleN 整除 N；
            // 非满块只允许出现在 M 方向（该组合已验证正确）。
            if (N % sn != 0) {
                continue;
            }
            int64_t nc = CeilDiv(N, sn);
            int64_t ncMax = coreNum / mc;
            if (nc > ncMax) {
                nc = ncMax;
            }
            if (nc < 1) {
                continue;
            }
            int64_t segs = CeilDiv(N, nc * sn);
            // 单核搬运量 ≈ segs*(sm+sn)（乘 K 后同比例），再按核数折算成单核时间
            int64_t cost = (sm + sn) * segs * 1024 / (mc * nc);
            // 代价相同时优先更大的 sn（baseN 大则 cube 的算术强度高）
            if (bestCost < 0 || cost < bestCost || (cost == bestCost && sn > bestSn)) {
                bestCost = cost;
                bestMc = mc;
                bestNc = nc;
                bestSm = sm;
                bestSn = sn;
                bestSegs = segs;
            }
        }
    }
    if (bestCost < 0) {
        return false;
    }
    mCores = bestMc;
    nCores = bestNc;
    singleM = bestSm;
    singleN = bestSn;
    nSegs = bestSegs;
    return true;
}

static ge::graphStatus FusedMatmulSigmoidMulTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNumAiv;
    int64_t coreNumAic;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNumAiv, coreNumAic) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::StorageShape* wShape = context->GetInputShape(1);
    const gert::StorageShape* aShape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, wShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, aShape);

    const gert::Shape& xs = EnsureNotScalar(xShape->GetStorageShape());
    const gert::Shape& ws = EnsureNotScalar(wShape->GetStorageShape());
    const gert::Shape& as = EnsureNotScalar(aShape->GetStorageShape());
    OP_CHECK_IF(xs.GetDimNum() != 2, OP_LOGE(context, "x must be 2-D"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ws.GetDimNum() != 2, OP_LOGE(context, "weight must be 2-D"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(as.GetDimNum() != 3, OP_LOGE(context, "attention must be 3-D"), return ge::GRAPH_FAILED);

    const int64_t M = xs.GetDim(0);
    const int64_t K = xs.GetDim(1);
    const int64_t N = ws.GetDim(0);
    const int64_t K2 = ws.GetDim(1);
    const int64_t AM = as.GetDim(0);
    const int64_t AN = as.GetDim(1);
    const int64_t D = as.GetDim(2);

    OP_CHECK_IF(K2 != K, OP_LOGE(context, "weight second dim must equal K"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(AM != M || AN != N, OP_LOGE(context, "attention must be (M, N, D)"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(M < 1 || M > MAX_DIM || N < 1 || N > MAX_DIM || K < 1 || K > MAX_DIM || D < 1 || D > MAX_DIM,
                OP_LOGE(context, "M/N/K/D must be in [1, 16384]"), return ge::GRAPH_FAILED);

    FusedMatmulSigmoidMulTilingData* tiling = context->GetTilingData<FusedMatmulSigmoidMulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    tiling->m = M;
    tiling->n = N;
    tiling->k = K;
    tiling->d = D;
    const int64_t totalRows = M * N;
    tiling->totalRows = totalRows;
    tiling->totalNum = totalRows;

    // AIV 路径参数
    int64_t rowsPerCore = CeilDiv(totalRows, coreNumAiv);
    if (rowsPerCore < 1) {
        rowsPerCore = 1;
    }
    tiling->rowsPerCore = rowsPerCore;
    tiling->blockFactor = rowsPerCore;

    // UB 预算：K 方向每元素 24B（x/w 的 BF16+FP32、acc、tmp、work），D 方向每元素 8B
    int64_t tileK = (static_cast<int64_t>(ubSize) > UB_RESERVE) ? (static_cast<int64_t>(ubSize) - UB_RESERVE) / 24 : MAX_TILE;
    if (tileK > MAX_TILE) {
        tileK = MAX_TILE;
    }
    tileK = FloorAlign<int64_t>(tileK, 16);
    if (tileK < 16) {
        tileK = 16;
    }
    int64_t remain = static_cast<int64_t>(ubSize) - UB_RESERVE - tileK * 24;
    int64_t tileD = remain / 8;
    if (tileD > MAX_TILE) {
        tileD = MAX_TILE;
    }
    tileD = FloorAlign<int64_t>(tileD, 16);
    if (tileD < 16) {
        tileD = 16;
    }
    if (tileK > K) {
        tileK = CeilAlign<int64_t>(K, 16);
    }
    if (tileD > D) {
        tileD = CeilAlign<int64_t>(D, 16);
    }
    tiling->tileK = tileK;
    tiling->tileD = tileD;
    tiling->ubFactor = tileD;

    // 选择实现路径：Gate 规模较大时用 cube 完成矩阵乘（cube 输出 fp32）
    bool useCube = (totalRows >= CUBE_MIN_ROWS) && (K >= CUBE_MIN_K) && (coreNumAic > 0);
    int64_t segRows = M;
    int64_t numSegs = 1;
    int64_t mCores = 1;
    int64_t nCores = coreNumAic;
    int64_t singleM = M;
    int64_t singleN = N;
    int64_t nSegs = 1;
    if (useCube) {
        if (M * N * static_cast<int64_t>(sizeof(float)) > WS_BYTES_LIMIT) {
            segRows = FloorAlign<int64_t>(WS_BYTES_LIMIT / (N * static_cast<int64_t>(sizeof(float))), 16);
        }
        if (segRows < 16) {
            segRows = 16;
        }
        if (segRows > M) {
            segRows = M;
        }
        numSegs = CeilDiv(M, segRows);
        useCube = ChooseCubeGrid(N, segRows, coreNumAic, mCores, nCores, singleM, singleN, nSegs);
    }

    uint64_t tilingKey = 0;
    if (!useCube) {
        tiling->implMode = 0;
        int64_t blockDim = CeilDiv(totalRows, rowsPerCore);
        if (blockDim < 1) {
            blockDim = 1;
        }
        if (blockDim > coreNumAiv) {
            blockDim = coreNumAiv;
        }
        OP_CHECK_IF(GetWorkspaceSize(context, 0) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);
        context->SetBlockDim(static_cast<uint32_t>(blockDim));
        tilingKey = GET_TPL_TILING_KEY(FUSEDMATMULSIGMOIDMUL_TPL_SCH_MODE_0);
    } else {
        tiling->implMode = 1;

        // AIV tile：列宽取 8 的幂，便于 Brcb 逐级广播且与 32B 行对齐一致
        int64_t vecWidth = (D >= VEC_BIG_WIDTH) ? VEC_BIG_WIDTH : VEC_MIN_WIDTH;
        int64_t tileElems = static_cast<int64_t>(ubSize) > VEC_UB_RESERVE
                                ? (static_cast<int64_t>(ubSize) - VEC_UB_RESERVE) / VEC_BYTES_PER_ELEM
                                : CUBE_MAX_ELEMS;
        if (tileElems > CUBE_MAX_ELEMS) {
            tileElems = CUBE_MAX_ELEMS;
        }
        tileElems = FloorAlign<int64_t>(tileElems, vecWidth);
        if (tileElems < vecWidth) {
            tileElems = vecWidth;
        }
        int64_t gTile = 2048;
        if (gTile > singleN) {
            gTile = CeilAlign<int64_t>(singleN, 8);
        }

        FillCubeTiling(tiling, N, K, singleM, singleN, segRows, mCores * nCores);
        tiling->segRows = segRows;
        tiling->numSegs = numSegs;
        tiling->mCores = mCores;
        tiling->nCores = nCores;
        tiling->singleM = singleM;
        tiling->singleN = singleN;
        tiling->nSegs = nSegs;
        tiling->tileElems = tileElems;
        tiling->vecWidth = vecWidth;
        tiling->gTile = gTile;

        // 每核独占一块紧凑的 singleM*singleN Gate 区域
        size_t wsBytes = static_cast<size_t>(Ops::Base::GetWorkspaceSize(context)) +
                         static_cast<size_t>(mCores * nCores * singleM * singleN) * sizeof(float);
        OP_CHECK_IF(GetWorkspaceSize(context, wsBytes) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);
        context->SetBlockDim(static_cast<uint32_t>(mCores * nCores));
        tilingKey = GET_TPL_TILING_KEY(FUSEDMATMULSIGMOIDMUL_TPL_SCH_MODE_1);
    }

    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForFusedMatmulSigmoidMul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct FusedMatmulSigmoidMulCompileInfo {};

IMPL_OP_OPTILING(FusedMatmulSigmoidMul).Tiling(FusedMatmulSigmoidMulTilingFunc).TilingParse<FusedMatmulSigmoidMulCompileInfo>(TilingParseForFusedMatmulSigmoidMul);

} // namespace optiling
