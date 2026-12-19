/*!
 * \file conv2d_backward_weight_tiling.cpp
 * \brief Conv2dBackwardWeight 算子 Tiling 实现
 *
 * 输入 x: (N, C_in, H_in, W_in)，grad_output: (N, C_out, H_out, W_out)
 * 输出 grad_weight: (C_out, C_in, kernel_h, kernel_w)
 * 属性: kernel_h, kernel_w, stride(默认1), padding(默认0), dilation(默认1)
 *
 * 多核切分：按 (co, ci) 块切分。块 b=(co,ci) 的输出是 GM 上连续 kh*kw 个元素，
 * 块号按 32B cache line 对齐（blockAlign = 32/gcd(32, kh*kw*Ts)），保证不同核的
 * 输出区间独占 cache line——否则不同核并发写同一 line 的不同字节会丢失更新
 * （多核随机坏元素的根源）。
 * UB 切分（v4：[ci][pair] 累加 + 单块连续写回）：
 *   xPlane:  ciA * R * winWA * Ts，R = (kh-1)*dilation+1 行覆盖所有 pair 的 h 需求，
 *            winWA = 列窗口宽（wTile 个 w_out 所需的全部 w_in 列）按 epb 对齐
 *   goPlane: goRowA * Ts（单行 W_out）
 *   xT2:     ciA * wTile * khkwV * Ts（[ci][w][pair] 标量提取矩阵）
 *   gw:      ciA * khkwV * 4B（float32 累加，[ci][pair] 紧凑行宽）
 *   outTmp:  half 时 ciA * khkwV * Ts（cast 用）
 *   temp:    khkwV * Ts（广播临时向量）
 * 在预算内优先大 wTile（x 平面对齐开销小），再最大化 ciTile。
 */
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/conv2d_backward_weight_tiling_data.h"
#include "../op_kernel/conv2d_backward_weight_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;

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

static ge::graphStatus Conv2dBackwardWeightTilingFunc(gert::TilingContext* context)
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

    Conv2dBackwardWeightTilingData* tiling = context->GetTilingData<Conv2dBackwardWeightTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // ---- 读取输入 shape：x (N, C_in, H_in, W_in), grad_output (N, C_out, H_out, W_out) ----
    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::StorageShape* goShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, goShape);
    const gert::Shape& xShapeArr = EnsureNotScalar(xShape->GetStorageShape());
    const gert::StorageShape* goStorageShape = goShape;
    const gert::Shape& goShapeArr = EnsureNotScalar(goStorageShape->GetStorageShape());

    int64_t N = 1, C_in = 1, H_in = 1, W_in = 1;
    int64_t C_out = 1, H_out = 1, W_out = 1;
    if (xShapeArr.GetDimNum() >= 4) {
        N = xShapeArr.GetDim(0);
        C_in = xShapeArr.GetDim(1);
        H_in = xShapeArr.GetDim(2);
        W_in = xShapeArr.GetDim(3);
    } else if (xShapeArr.GetDimNum() == 3) {
        C_in = xShapeArr.GetDim(0);
        H_in = xShapeArr.GetDim(1);
        W_in = xShapeArr.GetDim(2);
    } else if (xShapeArr.GetDimNum() == 2) {
        H_in = xShapeArr.GetDim(0);
        W_in = xShapeArr.GetDim(1);
    } else if (xShapeArr.GetDimNum() == 1) {
        W_in = xShapeArr.GetDim(0);
    }
    if (goShapeArr.GetDimNum() >= 4) {
        C_out = goShapeArr.GetDim(1);
        H_out = goShapeArr.GetDim(2);
        W_out = goShapeArr.GetDim(3);
    } else if (goShapeArr.GetDimNum() == 3) {
        C_out = goShapeArr.GetDim(0);
        H_out = goShapeArr.GetDim(1);
        W_out = goShapeArr.GetDim(2);
    } else if (goShapeArr.GetDimNum() == 2) {
        H_out = goShapeArr.GetDim(0);
        W_out = goShapeArr.GetDim(1);
    } else if (goShapeArr.GetDimNum() == 1) {
        W_out = goShapeArr.GetDim(0);
    }
    if (N <= 0) N = 1;
    if (C_in <= 0) C_in = 1;
    if (H_in <= 0) H_in = 1;
    if (W_in <= 0) W_in = 1;
    if (C_out <= 0) C_out = 1;
    if (H_out <= 0) H_out = 1;
    if (W_out <= 0) W_out = 1;

    // ---- 读取属性：kernel_h, kernel_w, stride, padding, dilation ----
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    int64_t kernel_h = 1, kernel_w = 1, stride = 1, padding = 0, dilation = 1;
    if (attrs != nullptr) {
        const int64_t* pH = attrs->GetInt(0);
        const int64_t* pW = attrs->GetInt(1);
        if (pH != nullptr) kernel_h = *pH;
        if (pW != nullptr) kernel_w = *pW;
        if (attrs->GetAttrNum() > 2) {
            const int64_t* pS = attrs->GetInt(2);
            if (pS != nullptr) stride = *pS;
        }
        if (attrs->GetAttrNum() > 3) {
            const int64_t* pP = attrs->GetInt(3);
            if (pP != nullptr) padding = *pP;
        }
        if (attrs->GetAttrNum() > 4) {
            const int64_t* pD = attrs->GetInt(4);
            if (pD != nullptr) dilation = *pD;
        }
    }
    if (kernel_h <= 0) kernel_h = 1;
    if (kernel_w <= 0) kernel_w = 1;
    if (stride <= 0) stride = 1;
    if (padding < 0) padding = 0;
    if (dilation <= 0) dilation = 1;

    int64_t totalBlocks = C_out * C_in;
    int64_t khkw = kernel_h * kernel_w;

    // ---- 读取输入 dtype（决定元素大小与 tilingKey）----
    auto inputDesc = context->GetInputDesc(0);
    bool isHalf = (inputDesc != nullptr) &&
        (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16);
    int64_t Ts = isHalf ? 2 : 4;

    // ---- 多核切分：按 (co,ci) 块切分，块号 32B cache line 对齐 ----
    // 块 b 的输出 = GM flat [b*khkw, (b+1)*khkw)，共 khkw*Ts 字节。块号对齐
    // blockAlign 使每核的输出区间起点/长度都落在 32B 边界上，核间 cache line
    // 独占，杜绝并发写同一 line 不同字节的丢失更新。
    int64_t blockBytes = khkw * Ts;
    int64_t g = 32, r0 = blockBytes;
    while (r0 != 0) { int64_t t = g % r0; g = r0; r0 = t; }  // g = gcd(32, blockBytes)
    int64_t blockAlign = 32 / g;
    int64_t blocksPerCore = CeilDiv(totalBlocks, coreNum);
    blocksPerCore = (blocksPerCore + blockAlign - 1) / blockAlign * blockAlign;
    if (blocksPerCore < blockAlign) blocksPerCore = blockAlign;
    int64_t usedCoreNum = CeilDiv(totalBlocks, blocksPerCore);
    if (usedCoreNum <= 0) usedCoreNum = 1;
    if (usedCoreNum > coreNum) usedCoreNum = coreNum;

    // ---- UB 切分（v4：[ci][pair] 累加 + 单块连续写回，预算内优先大 wTile）----
    // 各缓冲（含 DataCopyPad 保守检查所需的尾部 padding，见 kernel Init）：
    //   xPlane:  ciA*R*winWA*Ts ; goPlane: goRowA*Ts
    //   xT2:     ciA*wTile*khkwV*Ts（[ci][w][pair]）
    //   gw:      ciA*khkwV*4（float 累加，紧凑行宽）
    //   outTmp:  half 时 ciA*khkwV*Ts；temp: khkwV*Ts
    // epb = 32/Ts，ciA = 16 对齐的 ciTile，R = (kh-1)*dilation+1。
    constexpr int64_t SAFETY_MARGIN = 32768;
    constexpr int64_t BLOCK_COUNT_CAP = 4080;  // DataCopyPad blockCount ≤ 4095，留余量
    int64_t avail = static_cast<int64_t>(ubSize) - SAFETY_MARGIN;
    if (avail < 16384) avail = 16384;

    int64_t ciCap = (C_in < BLOCK_COUNT_CAP) ? C_in : BLOCK_COUNT_CAP;

    int64_t epb = 32 / Ts;
    int64_t R = (kernel_h - 1) * dilation + 1;
    int64_t khkwV = (khkw + 15) / 16 * 16;
    int64_t goRowA = (W_out + epb - 1) / epb * epb;

    // x 平面列窗口宽：覆盖 [w0, w0+wTile) 的 w_out 所需的全部 w_in 列。
    // 注意不能 clamp 到 W_in：kernel 侧 winEnd = w0*stride - padding + winW 后再
    // min(W_in)，padding>0 时 winStart 被钳到 0，若 winW 已 clamp 会使右端少算
    // (unclamped - W_in) 列，导致 kw 较大的 pair 漏累加（dil2/k5/sample2 等
    // padding 用例值错的根源）。UB 容量按 unclamped 宽对齐分配即可。
    auto winWidth = [&](int64_t wt) -> int64_t {
        int64_t ww = (wt - 1) * stride + (kernel_w - 1) * dilation + 1;
        if (ww < 1) ww = 1;
        return ww;
    };

    // 必须与 kernel InitBuffer 的每一项严格一一对应：少算任何一项都会让
    // ciTile 被高估，小图（W_out 小 → winW 小 → ubNeed 小）时 ciTile 取到
    // 上限，实际分配超 UB → 硬件报 507035（如 W_out=8 的 3x3 形状）。
    auto ubNeed = [&](int64_t ci, int64_t wt, int64_t ww) -> int64_t {
        int64_t ciA = (ci + 15) / 16 * 16;
        int64_t wAlign = 32 / Ts;
        int64_t wwA = (ww + epb - 1) / epb * epb;
        int64_t wtA = (wt + wAlign - 1) / wAlign * wAlign;  // 行宽 32B 对齐
        int64_t xPairRow = wtA + 2 * wAlign;  // 与 kernel xPairElems 行宽一致
        int64_t xT2E = ciA * wt * khkwV;
        int64_t xPairE = ciA * khkw * xPairRow;
        int64_t xTE = xT2E > xPairE ? xT2E : xPairE;  // xTBuf 取大者
        int64_t tempE = ciA * khkwV;
        if (tempE < khkw * 8) tempE = khkw * 8;
        if (tempE < khkwV) tempE = khkwV;
        int64_t goPairE = khkw * xPairRow;
        int64_t mulDstE = wtA + wAlign;
        if (mulDstE < 128) mulDstE = 128;
        int64_t reduceE = tempE > 256 ? tempE : 256;
        int64_t cpE = (4 * khkwV + 7) / 8 * 8;
        bool fastPath = (!isHalf) && (stride == 1) && (dilation == 1);

        int64_t need = 0;
        // xPlane + goPlane
        need += ciA * R * wwA * Ts + goRowA * Ts;
        // xT + temp + mul + goPair
        need += (xTE + tempE + wtA + goPairE) * Ts;
        // Mul 专用 dst + ReduceSum 专用 sharedTmp
        need += (mulDstE + reduceE) * 4;
        // gw(float) + sumBuf(float) + pack(T) + outTmp(half 时)
        need += ciA * khkwV * (4 + 4 + Ts + (isHalf ? Ts : 0));
        // double-double 补偿 UB：gwLo（共用）+ fp32 的 ddZ/ddE + Dekker scratch
        need += (isHalf ? 1 : 3) * ciA * khkwV * 4 + cpE * 4;
        // 快速路径 Dekker 双拆乘积：xl + spTmp（各 xPairE）、gol（goPairE）、
        // pLo + spMul（各 wtA+wAlign）、loSum（khkw*8 + ciA*khkwV），均 float。
        if (fastPath) {
            need += (2 * xPairE + goPairE + 2 * (wtA + wAlign) + khkw * 8 + ciA * khkwV) * 4;
        }
        // fp16 快速路径 float 提升：goRowF + xPairF + mulF + sumTmpF
        if (isHalf) {
            int64_t sumTmpE = khkw * 8 > khkwV ? khkw * 8 : khkwV;
            need += (goRowA + ciA * khkw * wtA + wtA + sumTmpE) * 4;
        }
        return need;
    };

    // 搜索：wTile 优先从大到小（x 平面对齐开销小、MulAddDst 次数不变），
    // 每个 wTile 内 ci 从 ciCap 向下（16 对齐）找第一个放得下的组合。
    static const int64_t wTileLevels[] = {64, 32, 16, 8, 4, 2, 1};
    int64_t bestCi = 0;
    int64_t bestWt = 1;
    int64_t winW = 1;
    int64_t prevWt = 0;
    for (int64_t li = 0; li < 7 && bestCi == 0; li++) {
        int64_t wt = wTileLevels[li];
        if (wt > W_out) wt = W_out;
        if (wt < 1) wt = 1;
        if (wt == prevWt) continue;  // W_out 小时的重复级别
        prevWt = wt;
        int64_t ww = winWidth(wt);
        int64_t ciTry = (ciCap < 16) ? ciCap : (ciCap / 16) * 16;
        if (ciTry < 1) ciTry = 1;
        for (;;) {
            if (ubNeed(ciTry, wt, ww) <= avail) {
                bestCi = ciTry;
                bestWt = wt;
                winW = ww;
                break;
            }
            if (ciTry <= 16) break;  // 再降 ciA 不变，无意义
            ciTry = ((ciTry - 1) / 16) * 16;
            if (ciTry < 16) ciTry = 16;
        }
    }
    if (bestCi == 0) {
        // 兜底：极小 UB 场景（可能 UB 溢出，仅保证可运行）
        bestCi = (ciCap < 16) ? ciCap : 16;
        bestWt = 1;
        winW = winWidth(1);
    }
    int64_t ciTile = bestCi;
    int64_t wTile = bestWt;
    if (ciTile < 1) ciTile = 1;

    tiling->totalNum = C_out * C_in * khkw;
    tiling->blockFactor = blocksPerCore;
    tiling->ubFactor = ciTile;
    tiling->N = N;
    tiling->C_in = C_in;
    tiling->H_in = H_in;
    tiling->W_in = W_in;
    tiling->C_out = C_out;
    tiling->H_out = H_out;
    tiling->W_out = W_out;
    tiling->kernel_h = kernel_h;
    tiling->kernel_w = kernel_w;
    tiling->stride = stride;
    tiling->padding = padding;
    tiling->dilation = dilation;
    tiling->totalBlocks = totalBlocks;
    tiling->ciTile = ciTile;
    tiling->wTile = wTile;
    tiling->winW = winW;

    // 分块 fp32 校准：仅 float 启用。每 G 个 (n,h_out) 归约行 flush 一次块累加，
    // 使块大小 cs≈CS_TARGET 个归约点（cs=G*W_out）。half 恒走 exact（redRowGroup=0）。
    int64_t redRowGroup = 0;
    if (!isHalf) {
        const int64_t CS_TARGET = 256;
        redRowGroup = (W_out > 0) ? ((CS_TARGET + W_out / 2) / W_out) : 1;
        if (redRowGroup < 1) redRowGroup = 1;
    }
    tiling->redRowGroup = redRowGroup;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey（输入 float16 → mode 0，float32 → mode 1）
    uint64_t tilingKey;
    if (isHalf) {
        tilingKey = GET_TPL_TILING_KEY(CONV2DBACKWARDWEIGHT_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(CONV2DBACKWARDWEIGHT_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConv2dBackwardWeight([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct Conv2dBackwardWeightCompileInfo {};

IMPL_OP_OPTILING(Conv2dBackwardWeight).Tiling(Conv2dBackwardWeightTilingFunc).TilingParse<Conv2dBackwardWeightCompileInfo>(TilingParseForConv2dBackwardWeight);

}  // namespace optiling
