/*!
 * \file conv2d_backward_weight.h
 * \brief Conv2dBackwardWeight 算子 kernel 类定义
 *
 * 算法（与 reference.py 一致）：
 *   grad_weight[co,ci,kh,kw] = Σ_n Σ_{h_out,w_out} x[n,ci,h_in,w_in] * grad_output[n,co,h_out,w_out]
 *   其中 h_in = h_out*stride - padding + kh*dilation（w_in 对称）。
 *   中间累加用 FLOAT32，最后 cast 回输入 dtype。
 *
 * 实现策略（v4：[ci][pair] 累加 + 单块连续写回）：
 *   1. 多核按 (co,ci) 块切分，块号 32B cache line 对齐：块 b 的输出是 GM 上
 *      连续 kh*kw 个元素（flat [b*khkw, (b+1)*khkw)），核区间 cache line 独占，
 *      避免不同核并发写同一 line 不同字节的丢失更新（v2.3 pair 切分的随机坏
 *      元素根源）。块区间 [coreId*blocksPerCore, min(+blocksPerCore, C_out*C_in))。
 *   2. 核内把块区间切成 tile（单 co、至多 ciTile 个连续 ci）；每 tile：
 *      - Duplicate 清零 gw（[ci][pair] 紧凑行宽 khkw，float32）与 xT2。
 *      - 逐 h_out 行处理：go 平面搬 1 行（go[n, co, h_out, :]）；w0 分块循环内
 *        搬 x 平面列窗口（每 ci 每 kh 一行 x[n, ci0+ci, h_base+kh*d, winStart:]，
 *        窗口覆盖本 wTile 的全部 w_in 列；行/列越界部分不搬）。
 *      - 标量提取 xT2[ci][w][pair] = x[ci][kh*d][w_in]（每个位置必写：有效
 *        取值、无效置 0；pad 列 [khkw, khkwV) 靠清零保持 0）。
 *      - 每 (ci, w)：Duplicate(temp, goF, khkwV) → MulAddDst(gw[ci], temp,
 *        xT2[ci][w], khkwV)。gw 行宽 khkw 的越界部分（[khkw, khkwV)）加的是
 *        goF × 0 = 0，落入后续行/pad 保持原值，无害。
 *   3. 写回：gw 前 curCi*khkw 个元素连续，float 直接 / half 先 Cast，然后
 *      单块 DataCopyPad 写 GM（源是向量指令写的数据，MTE3 读可靠；核区间
 *      line 独占）。
 *
 * 关键实验结论（本平台 910B 实测，方案设计依据）：
 *   - 标量 SetValue 写 UB 后 MTE3 读不可靠（write buffer 竞态，PipeBarrier /
 *     硬事件 / UB 自拷贝均无法解决）；向量指令读写、标量读均可靠——全程避免
 *     "标量写 → MTE3 读"路径。
 *   - MTE3 单块连续写 GM 可靠；partial cache line 写（多次小粒度写同一
 *     line，无论跨核还是同核）不可靠——写回必须是单块连续。
 *   - DataCopyExtParams.srcStride 是块间尾部间隔且 32B 对齐，行宽 16 对齐
 *     的 strided 写回无法表达——故 gw 必须行宽紧凑 + 单块写。
 */
#ifndef CONV2DBACKWARDWEIGHT_H
#define CONV2DBACKWARDWEIGHT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "conv2d_backward_weight_tiling_data.h"
#include "conv2d_backward_weight_tiling_key.h"

namespace NsConv2dBackwardWeight {

using namespace AscendC;

constexpr int64_t BLK_BYTES = 32;           // DataCopyPad 保守检查的对齐粒度
constexpr int64_t ELEMS_PER_BLK_FP16 = 16;  // 32B / 2B（同时满足 fp32 的 8 粒度）
// 快速路径开关（实验用）：false 时 fp32 s=1/d=1 也走慢速路径（逐元素精确 two-sum）
constexpr bool kEnableFastPath = true;
// 普通 fp32 开关（实验）：true 时 fp32 快速路径改用「直接 fp32 乘积 + ReduceSum +
// 普通 Add 累加」，去掉 Dekker 双拆分与 Knuth two-sum 补偿，使结果等于普通 fp32
// 舍入（匹配 reference 的 fp32 golden，而非近真值的 double-double）。
constexpr bool kPlainFp32 = false;  // 快速路径保持精确（14 例全 pass，勿动）
// 慢速路径普通 fp32 开关（实验）：c559 走慢速路径(stride/dilation != 1)。true 时
// 慢速 fp32 用「直接 fp32 乘积 + 普通 Add 顺序累加」，匹配 direct 卷积的 fp32 golden。
constexpr bool kPlainSlowFp32 = false;

// 向上取整除法（支持负数，用于有效输出范围计算）
__aicore__ inline int64_t CeilDivBW(int64_t a, int64_t b)
{
    return (a >= 0) ? ((a + b - 1) / b) : (-((-a) / b));
}

template <typename T>
class Conv2dBackwardWeight {
public:
    __aicore__ inline Conv2dBackwardWeight(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR grad_output, GM_ADDR grad_weight,
                                const Conv2dBackwardWeightTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ComputeTile(int64_t co, int64_t ci0, int64_t curCi);
    __aicore__ inline int64_t PairDstOff(int64_t h_base, int64_t w0,
        int64_t curW, int64_t wAlign, int64_t kh, int64_t kw) const;
    __aicore__ inline void WriteOut(int64_t b, int64_t curCi, LocalTensor<float>& gwLocal);

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> xTBuf;      // xT2: (ciTileAlloc, wTile, khkwV) 类型 T（标量提取）
    TBuf<QuePosition::VECCALC> xPlaneBuf;   // x 列窗口平面: (ciTileAlloc, R, winWA) 类型 T
    TBuf<QuePosition::VECCALC> goPlaneBuf;  // go 单行: (goRowA) 类型 T
    TBuf<QuePosition::VECCALC> gwBuf;       // float32 累加，布局 (ciTileAlloc, khkwV) 行宽对齐
    TBuf<QuePosition::VECCALC> outTmpBuf;   // half 输出 cast 用 (ciTileAlloc, khkwV)
    TBuf<QuePosition::VECCALC> packBuf;     // 写回打包 (ciTileAlloc, khkwV) 类型 T（标量 pack + 向量刷）
    TBuf<QuePosition::VECCALC> tempBuf;     // go 广播临时向量 / sumTmp (max(ciTileAlloc*khkwV, khkw*8), 类型 T)
    TBuf<QuePosition::VECCALC> mulBuf;      // 快速路径 Mul 结果 (wTileA, 类型 T)
    TBuf<QuePosition::VECCALC> sumBufBuf;   // 快速路径行部分和 (ciTileAlloc, khkwV) float
    TBuf<QuePosition::VECCALC> goRowFBuf;   // fp16 快速路径 go 行 float 提升 (goRowA)
    TBuf<QuePosition::VECCALC> xPairFBuf;   // fp16 快速路径 xPair float 提升 (ciA*khkw*wtA)
    TBuf<QuePosition::VECCALC> mulFBuf;     // fp16 快速路径 Mul 结果 float (wTileA)
    TBuf<QuePosition::VECCALC> sumTmpBuf;   // fp16 快速路径 ReduceSum dst float (32B 对齐)
    TBuf<QuePosition::VECCALC> goPairBuf;   // 快速路径 go 的 per-pair 副本 [pair][w]，数据落 [d,d+curW) 与 xPair 对齐块落位对齐
    TBuf<QuePosition::VECCALC> goPairFBuf;  // fp16 快速路径 go 副本 float 提升
    TBuf<QuePosition::VECCALC> mulDstBuf;   // 快速路径 Mul 专用 dst（float）——mulBuf 作 dst 时首元素写丢失（硬件 bank 冲突类）
    TBuf<QuePosition::VECCALC> reduceTmpBuf;  // 快速路径 ReduceSum 专用 sharedTmp（float，与 dst 独立）
    TBuf<QuePosition::VECCALC> ddZBuf;        // 快速路径 two-sum 的 z 临时（float，ciTileAlloc*khkwV）
    TBuf<QuePosition::VECCALC> ddEBuf;        // 快速路径 two-sum 的误差项 e 临时（float，ciTileAlloc*khkwV）
    TBuf<QuePosition::VECCALC> xlBuf;         // 快速路径 x 的 Dekker 低位分量（float，ciA*khkw*xPairRow）
    TBuf<QuePosition::VECCALC> spTmpBuf;      // 快速路径 Dekker 拆分临时（float，ciA*khkw*xPairRow）
    TBuf<QuePosition::VECCALC> golBuf;        // 快速路径 go 的 Dekker 低位分量（float，khkw*xPairRow）
    TBuf<QuePosition::VECCALC> pLoBuf;        // 快速路径低阶乘积向量（float，wTileA+wAlign）
    TBuf<QuePosition::VECCALC> spMulBuf;      // 快速路径低阶乘积临时向量（float，wTileA+wAlign）
    TBuf<QuePosition::VECCALC> loSumBuf;      // 快速路径每行低阶部分和（float，khkw*8 + ciA*khkwV）
    TBuf<QuePosition::VECCALC> cpScratchBuf;  // 慢速路径补偿乘积(Dekker)的 4 个 khkwV 向量 scratch（float，4*khkwV）
    TBuf<QuePosition::VECCALC> gwLoBuf;       // fp32 double-double 累加的低位分量（float，ciTileAlloc*khkwV）

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGM;

    const Conv2dBackwardWeightTilingData* td_ = nullptr;
    int64_t coreId_ = 0;
    int64_t bStart_ = 0;  // 本核块区间 [bStart_, bEnd_)
    int64_t bEnd_ = 0;
    int64_t ciTileAlloc_ = 0;  // ci 维分配量（16 对齐）
    int64_t khkw_ = 0;         // kernel_h * kernel_w
    int64_t khkwV_ = 0;        // ceil16(khkw)
    int64_t R_ = 0;            // x 平面每 ci 的行数 (kh-1)*dilation+1
    int64_t winWA_ = 0;        // x 平面列窗口 stride（epb 对齐）
    int64_t goRowA_ = 0;       // go 行 stride（epb 对齐）
    int64_t redRowGroup_ = 0;  // 分块 fp32：每 G 个归约行 flush（0→exact）
    int64_t rowsCnt_ = 0;      // 当前块已累计的归约行数（blocked 模式）
    bool blocked_ = false;     // 是否启用分块 fp32 累加
};

template <typename T>
__aicore__ inline void Conv2dBackwardWeight<T>::Init(
    GM_ADDR x, GM_ADDR grad_output, GM_ADDR grad_weight,
    const Conv2dBackwardWeightTilingData* tilingData)
{
    td_ = tilingData;
    coreId_ = GetBlockIdx();

    inputGMX.SetGlobalBuffer((__gm__ T*)x);
    inputGMY.SetGlobalBuffer((__gm__ T*)grad_output);
    outputGM.SetGlobalBuffer((__gm__ T*)grad_weight);

    // 本核处理的 (co, ci) 块区间
    int64_t totalBlocks = td_->totalBlocks;
    int64_t blocksPerCore = td_->blockFactor;
    bStart_ = coreId_ * blocksPerCore;
    bEnd_ = bStart_ + blocksPerCore;
    if (bStart_ > totalBlocks) bStart_ = totalBlocks;
    if (bEnd_ > totalBlocks) bEnd_ = totalBlocks;
    khkw_ = td_->kernel_h * td_->kernel_w;
    khkwV_ = (khkw_ + ELEMS_PER_BLK_FP16 - 1) / ELEMS_PER_BLK_FP16 * ELEMS_PER_BLK_FP16;
    R_ = (td_->kernel_h - 1) * td_->dilation + 1;

    int64_t ciTile = td_->ciTile;
    int64_t wTile = td_->wTile;
    ciTileAlloc_ = (ciTile + ELEMS_PER_BLK_FP16 - 1) / ELEMS_PER_BLK_FP16 * ELEMS_PER_BLK_FP16;

    int64_t epb = BLK_BYTES / static_cast<int64_t>(sizeof(T));
    int64_t winW = td_->winW;
    winWA_ = (winW + epb - 1) / epb * epb;
    goRowA_ = (td_->W_out + epb - 1) / epb * epb;

    // xT2: [ci][w][pair] 三维（标量提取，向量读——MTE3 不碰）；gw: float
    // [ci][pair] 行宽 khkwV_（MulAddDst 的 dst 必须 32B 对齐——非对齐实测
    // 硬件异常 507035；越界列 [khkw, khkwV) 的 += goF×0 = 0 无害）；pack:
    // 写回打包缓冲（标量 pack 后必须用向量指令刷一遍，MTE3 才能读到）。
    // 行宽对齐到 32B：fp32 每 8 元素、fp16 每 16 元素——保证 xPair 行偏移
    // （DataCopyPad dst / Cast src / Mul src）32B 对齐（非对齐实测 507035）
    constexpr int64_t wAlign = 32 / static_cast<int64_t>(sizeof(T));
    int64_t wTileA = (wTile + wAlign - 1) / wAlign * wAlign;
    int64_t xPlaneElems = ciTileAlloc_ * R_ * winWA_;
    int64_t goPlaneElems = goRowA_;
    int64_t xT2Elems = ciTileAlloc_ * wTile * khkwV_;
    int64_t xPairElems = ciTileAlloc_ * khkw_ * (wTileA + 2 * wAlign);  // 快速路径 [ci][pair][w]，行宽 +wAlign 容纳对齐块读的尾部（实验：+2*wAlign 避开 2592B 偏移）
    int64_t xTBufElems = xT2Elems > xPairElems ? xT2Elems : xPairElems;
    int64_t gwElems = ciTileAlloc_ * khkwV_;    // float（物理区含 pad）
    // tempBuf 三用：快速路径 sumTmp（khkw*8，pair 间隔 8 保 32B 对齐 dst）、
    // goF 广播（khkwV）、Add 刷 zeroLocal（ciTileAlloc*khkwV）
    int64_t tempElems = ciTileAlloc_ * khkwV_;
    if (tempElems < khkw_ * 8) tempElems = khkw_ * 8;
    if (tempElems < khkwV_) tempElems = khkwV_;
    int64_t mulElems = wTileA;
    int64_t goPairElems = khkw_ * (wTileA + 2 * wAlign);  // per-pair go 副本，行宽与 xPair 一致
    int64_t packElems = ciTileAlloc_ * khkwV_;
    int64_t outTmpElems = ciTileAlloc_ * khkwV_;  // half 输出 cast 用

    pipe.InitBuffer(xTBuf, xTBufElems * sizeof(T));
    pipe.InitBuffer(xPlaneBuf, xPlaneElems * sizeof(T));
    pipe.InitBuffer(goPlaneBuf, goPlaneElems * sizeof(T));
    pipe.InitBuffer(gwBuf, gwElems * sizeof(float));
    pipe.InitBuffer(tempBuf, tempElems * sizeof(T));
    pipe.InitBuffer(mulBuf, mulElems * sizeof(T));
    pipe.InitBuffer(goPairBuf, goPairElems * sizeof(T));
    pipe.InitBuffer(sumBufBuf, packElems * sizeof(float));
    pipe.InitBuffer(packBuf, packElems * sizeof(T));
    // Mul 专用 dst + ReduceSum 专用 sharedTmp（独立 buffer：mulBuf 作 dst 时
    // 首元素写丢失、sharedTmp 与 dst 重叠时 ReduceSum 结果错）。Mul/ReduceSum
    // count = dstOff + curWA 最大 wAlign-1 + wTileA，分配随之（wTileA 会越界）
    {
        int64_t mulDstE = wTileA + wAlign;
        if (mulDstE < 128) mulDstE = 128;  // fp16 分支 Add 树归约需 128 float
        pipe.InitBuffer(mulDstBuf, mulDstE * sizeof(float));
    }
    pipe.InitBuffer(reduceTmpBuf, (tempElems > 256 ? tempElems : 256) * sizeof(float));
    // fp32/fp16 慢速路径共用的补偿 UB：Dekker 乘积 scratch（4 个 khkwV 向量）
    // + double-double 低位分量 gwLo（Knuth two-sum 转入的求和舍入误差）
    {
        int64_t kfN = ciTileAlloc_ * khkwV_;
        int64_t cpE = (4 * khkwV_ + 7) / 8 * 8;
        pipe.InitBuffer(cpScratchBuf, cpE * sizeof(float));
        pipe.InitBuffer(gwLoBuf, kfN * sizeof(float));
        // 快速路径（仅 fp32）two-sum 的 z + 误差项 e 临时（s 复用 ReduceSum sharedTmp）
        if constexpr (std::is_same_v<T, float>) {
            pipe.InitBuffer(ddZBuf, kfN * sizeof(float));
            pipe.InitBuffer(ddEBuf, kfN * sizeof(float));
            // 快速路径 Dekker 双拆乘积：x/go 的低位分量 + 拆分临时 + 低阶乘积向量
            pipe.InitBuffer(xlBuf, xPairElems * sizeof(float));
            pipe.InitBuffer(spTmpBuf, xPairElems * sizeof(float));
            pipe.InitBuffer(golBuf, goPairElems * sizeof(float));
            pipe.InitBuffer(pLoBuf, (wTileA + wAlign) * sizeof(float));
            pipe.InitBuffer(spMulBuf, (wTileA + wAlign) * sizeof(float));
            pipe.InitBuffer(loSumBuf, (khkw_ * 8 + kfN) * sizeof(float));
        }
    }
    if constexpr (std::is_same_v<T, half>) {
        pipe.InitBuffer(outTmpBuf, outTmpElems * sizeof(T));
    }

    // 分块 fp32 校准：仅 float 且 tiling 请求时启用
    redRowGroup_ = td_->redRowGroup;
    blocked_ = (redRowGroup_ > 0) && std::is_same_v<T, float>;
    rowsCnt_ = 0;
}

template <typename T>
__aicore__ inline int64_t Conv2dBackwardWeight<T>::PairDstOff(
    int64_t h_base, int64_t w0, int64_t curW, int64_t wAlign,
    int64_t kh, int64_t kw) const
{
    // pair 行有效数据在 [dstOff, dstOff+readLen)（对齐块读落点），其余为 0
    int64_t dilation = td_->dilation;
    int64_t H_in = td_->H_in;
    int64_t padding = td_->padding;
    int64_t W_in = td_->W_in;
    int64_t h_in = h_base + kh * dilation;
    if (h_in < 0 || h_in >= H_in) return 0;
    int64_t start = w0 - padding + kw * dilation;
    int64_t readStart = start < 0 ? 0 : start;
    int64_t readEnd = start + curW;
    if (readEnd > W_in) readEnd = W_in;
    if (readEnd <= readStart) return 0;
    // dstOff 按 GM 绝对地址对齐计算：aAbs = floor_wAlign(h_in*W_in+readStart)
    // （h_in*W_in 本身非 32B 对齐——W_in 任意——对齐块读必须从绝对对齐地址
    // 起，否则 DataCopyPad 非对齐 src 静默丢数据）。dstOff = 绝对起点 mod
    // wAlign 恒非负，aLen = dstOff + readLen 块尾无污染
    return (h_in * W_in + readStart) % wAlign;
}

template <typename T>
__aicore__ inline void Conv2dBackwardWeight<T>::ComputeTile(
    int64_t co, int64_t ci0, int64_t curCi)
{
    int64_t N = td_->N;
    int64_t C_in = td_->C_in;
    int64_t H_in = td_->H_in;
    int64_t W_in = td_->W_in;
    int64_t C_out = td_->C_out;
    int64_t H_out = td_->H_out;
    int64_t W_out = td_->W_out;
    int64_t stride = td_->stride;
    int64_t padding = td_->padding;
    int64_t dilation = td_->dilation;
    int64_t wTile = td_->wTile;
    int64_t kernel_w = td_->kernel_w;
    int64_t kernel_h = td_->kernel_h;
    int64_t HinW = H_in * W_in;
    int64_t HowW = H_out * W_out;

    LocalTensor<T> xT2Local = xTBuf.Get<T>();
    LocalTensor<T> xPlaneLocal = xPlaneBuf.Get<T>();
    LocalTensor<T> goPlaneLocal = goPlaneBuf.Get<T>();
    LocalTensor<float> gwLocal = gwBuf.Get<float>();
    LocalTensor<T> tempLocal = tempBuf.Get<T>();
    T zero = static_cast<T>(0);

    // 清零：gw 物理区含 pad（快速路径 Add 读改写整行 khkwV 列，pad 列残留
    // 不影响有效列；慢速路径 MulAddDst 写 khkwV 列，pad 列 += goF×0 = 0）。
    Duplicate(gwLocal, 0.0f, static_cast<int32_t>(ciTileAlloc_ * khkwV_));
    PipeBarrier<PIPE_ALL>();

    // 全局有效输出范围（所有 pair 的并集）：kh 越大 h_in 越大 → 并集 =
    // [hLo(khMax), hHi(0))；w 同理。
    int64_t khMax = kernel_h - 1;
    int64_t kwMax = kernel_w - 1;
    int64_t hLoG = CeilDivBW(padding - khMax * dilation, stride);
    if (hLoG < 0) hLoG = 0;
    int64_t hHiG = CeilDivBW(H_in + padding, stride);
    if (hHiG > H_out) hHiG = H_out;
    int64_t wLoG = CeilDivBW(padding - kwMax * dilation, stride);
    if (wLoG < 0) wLoG = 0;
    int64_t wHiG = CeilDivBW(W_in + padding, stride);
    if (wHiG > W_out) wHiG = W_out;

    // fp16 走慢速路径：快速路径的 float 提升（Cast + Mul + 归约）在 910B 实测
    // 触发 VEC 参数非法 507035（Cast+两个 VEC 计算组合，多种归约均复现），
    // 故 fp16 一律走 xT2/MulAddDst 慢速路径（half 计算、float 累加）
    if (kEnableFastPath && td_->stride == 1 && td_->dilation == 1 && std::is_same_v<T, float>) {
        // 快速路径（s=1）：xPair[ci][pair][j] 直读 GM（s=1 时 j 连续对应列
        // 连续，左右 pad 补 0），w 维 Mul+ReduceSum 树形归约（精度 ~log），
        // h_out 用 Add 累加（精度 ~Ho*eps）——消除标量提取（慢速路径的性
        // 能瓶颈），并把求和精度从 ~(Ho*W_out)*eps 提到 ~Ho*eps。
        constexpr int64_t wAlign = 32 / static_cast<int64_t>(sizeof(T));
        int64_t wTileA = (wTile + wAlign - 1) / wAlign * wAlign;
        LocalTensor<T> xPairLocal = xTBuf.Get<T>();  // 与慢速路径 xT2 共用
        LocalTensor<T> mulLocal = mulBuf.Get<T>();
        LocalTensor<float> mulDst = mulDstBuf.Get<float>();        // Mul 专用 dst
        LocalTensor<float> reduceTmp = reduceTmpBuf.Get<float>();  // ReduceSum 专用 sharedTmp
        LocalTensor<T> sumTmp = tempBuf.Get<T>();    // [pair] 行宽 8（32B 对齐 dst）
        LocalTensor<float> sumBuf = sumBufBuf.Get<float>();
        // 快速路径同样用 double-double 累加 h_out/w0 维：低位分量 gwLoFast 承接
        // two-sum 的求和舍入误差，WriteOut 统一合并（与慢速路径一致）。
        LocalTensor<float> gwLoFast = gwLoBuf.Get<float>();
        Duplicate(gwLoFast, 0.0f, static_cast<int32_t>(ciTileAlloc_ * khkwV_));
        PipeBarrier<PIPE_ALL>();
        for (int64_t n = 0; n < N; n++) {
            for (int64_t h_out = hLoG; h_out < hHiG; h_out++) {
                int64_t h_base = h_out * stride - padding;
                for (int64_t w0 = wLoG; w0 < wHiG; w0 += wTile) {
                    int64_t curW = (w0 + wTile > wHiG) ? (wHiG - w0) : wTile;
                    // curWA 必须 wAlign 对齐（fp32 8 元素、fp16 16 元素）：
                    // go 行 DataCopyPad 的 UB 总写入 = curWA*sizeof(T) 必须
                    // 32B 对齐（fp16 ceil8 会出现 40*2=80B 非对齐实测 507035）
                    int64_t curWA = (curW + wAlign - 1) / wAlign * wAlign;
                    // go 行按 w0 分块读：GM [w0, w0+curW) → goPlaneLocal[0..curWA)
                    // （右 pad 补 0）。不能整行读后用 goPlaneLocal[w0] 做 Mul src——
                    // 带偏移的 src 触发 507035（w0>0 分块实测）
                    DataCopyExtParams gp{1, static_cast<uint32_t>(curW * sizeof(T)), 0, 0, 0};
                    DataCopyPadExtParams<T> gpad{true, 0,
                        static_cast<uint8_t>(curWA - curW), static_cast<T>(0)};
                    DataCopyPad(goPlaneLocal,
                                inputGMY[n * C_out * HowW + co * HowW
                                         + h_out * W_out + w0],
                                gp, gpad);
                    PipeBarrier<PIPE_ALL>();
                    int64_t xPairRow = wTileA + 2 * wAlign;
                    // xPair 全清零：pad 列与污染列保持 0
                    Duplicate(xPairLocal, zero,
                              static_cast<int32_t>(ciTileAlloc_ * khkw_ * xPairRow));
                    PipeBarrier<PIPE_ALL>();
                    for (int64_t ci = 0; ci < curCi; ci++) {
                        for (int64_t pair = 0; pair < khkw_; pair++) {
                            int64_t kh = pair / kernel_w;
                            int64_t kw = pair % kernel_w;
                            int64_t h_in = h_base + kh * dilation;
                            if (h_in < 0 || h_in >= H_in) continue;
                            // s=1: w_in = w0 + j + kw*d - padding, j ∈ [0, curW)。
                            // GM 读按绝对地址对齐的块（h_in*W_in 非 32B 对齐——
                            // W_in 任意——非对齐 src 静默丢数据），数据落行内
                            // [dstOff, dstOff+aLen)，dstOff = 绝对起点%wAlign
                            int64_t start = w0 - padding + kw * dilation;
                            int64_t readStart = start < 0 ? 0 : start;
                            int64_t readEnd = start + curW;
                            if (readEnd > W_in) readEnd = W_in;
                            int64_t readLen = readEnd - readStart;
                            if (readLen <= 0) continue;
                            int64_t gmBase = h_in * W_in;
                            int64_t absRead = gmBase + readStart;
                            int64_t aAbs = absRead - absRead % wAlign;
                            int64_t aLen = gmBase + readEnd - aAbs;
                            // 尾 pad 清到 32B 对齐：isPad=false 时硬件按
                            // 32B 粒度写 UB，[aLen, ceil_wAlign(aLen)) 列
                            // 被 GM 相邻数据污染（w66/w100 kw=2 列 bad=48
                            // 根因）——显式 rightPadding 写 0
                            int64_t padCnt =
                                (aLen + wAlign - 1) / wAlign * wAlign - aLen;
                            DataCopyExtParams xp{1,
                                static_cast<uint32_t>(aLen * sizeof(T)), 0, 0, 0};
                            DataCopyPadExtParams<T> xpad{true, 0,
                                static_cast<uint8_t>(padCnt), static_cast<T>(0)};
                            DataCopyPad(xPairLocal[(ci * khkw_ + pair) * xPairRow],
                                        inputGMX[n * C_in * HinW + (ci0 + ci) * HinW
                                                 + aAbs],
                                        xp, xpad);
                        }
                    }
                    PipeBarrier<PIPE_ALL>();
                    // go 的 per-pair 副本：goPair[pair][t] = go[t-d]（数据落
                    // [d, d+curWA)），与 xPair 对齐块落位 [d, d+readLen) 对齐，
                    // 两个 Mul src 都行首 32B 对齐（带偏移 src 实测 507035）。
                    // go 行被所有 pair 共享而 d 随 pair 变，只能按 pair 复制
                    LocalTensor<T> goPair = goPairBuf.Get<T>();
                    Duplicate(goPair, zero,
                              static_cast<int32_t>(khkw_ * xPairRow));
                    PipeBarrier<PIPE_ALL>();
                    for (int64_t pair = 0; pair < khkw_; pair++) {
                        int64_t kh = pair / kernel_w;
                        int64_t kw = pair % kernel_w;
                        int64_t dstOff = PairDstOff(
                            h_base, w0, curW, wAlign, kh, kw);
                        // padSkip：start<0（左 pad）时 xPair 的 t=dstOff 对应
                        // 列 c=readStart 即 j=padSkip——go 副本从 j=padSkip 起
                        // 落位（j<padSkip 的列 c<0 是 pad，xPair 块前是上一行
                        // 数据，靠 go=0 相乘清零）
                        int64_t start = w0 - padding + kw * dilation;
                        int64_t padSkip = (start < 0) ? -start : 0;
                        int64_t tGo = dstOff + curW - padSkip;
                        for (int64_t t = dstOff; t < tGo; t++) {
                            goPair.SetValue(pair * xPairRow + t,
                                            goPlaneLocal.GetValue(
                                                t - dstOff + padSkip));
                        }
                    }
                    PipeBarrier<PIPE_ALL>();
                    // w 维点积 + 树形归约：sumTmp[pair*8] = Σ_j go[j]*xPair[j]。
                    // 每个 ci 算完立刻搬进 sumBuf——sumTmp 是中转会被下一个 ci
                    // 覆盖，不能等全部 ci 算完再搬（否则所有 ci 拿到最后一个的值）
                    if constexpr (std::is_same_v<T, half>) {
                        // fp16：Cast 提升 float（half 求和精度不够 + ReduceSum
                        // dst 32B 对齐），Mul/ReduceSum/累加全 float。
                        // 逐 pair 小 Cast：大 count Cast 与 count-mode Mul/ReduceSum
                        // 同段代码触发 VEC 参数非法 507035（fp16a 实测），拆成
                        // 单行 Cast（count=xPairRow）后再归约
                         LocalTensor<float> goPairF = goPairFBuf.Get<float>();
                         LocalTensor<float> xPairF = xPairFBuf.Get<float>();
                         LocalTensor<float> sumTmpF = sumTmpBuf.Get<float>();
                         for (int64_t ci = 0; ci < curCi; ci++) {
                             for (int64_t pair = 0; pair < khkw_; pair++) {
                                 int64_t kh = pair / kernel_w;
                                 int64_t kw = pair % kernel_w;
                                 int64_t dstOff = PairDstOff(
                                     h_base, w0, curW, wAlign, kh, kw);
                                 Cast(goPairF, goPair[pair * xPairRow],
                                      RoundMode::CAST_NONE,
                                      static_cast<int32_t>(xPairRow));
                                 Cast(xPairF,
                                      xPairLocal[(ci * khkw_ + pair) * xPairRow],
                                      RoundMode::CAST_NONE,
                                      static_cast<int32_t>(xPairRow));
                                 PipeBarrier<PIPE_ALL>();
                                 Duplicate(mulDst, 0.0f, 128);
                                 PipeBarrier<PIPE_ALL>();
                                 Mul(mulDst, goPairF, xPairF,
                                     static_cast<int32_t>(dstOff + curWA));
                                 PipeBarrier<PIPE_ALL>();
                                 // Add 树归约到 [0,8)：Mul 输出 [0,count) 已补零
                                 // 到 128（避免 ReduceSum 的 get_acc_val 与
                                 // Cast/Mul 组合触发 VEC 参数非法 507035）。
                                 // 偏移 64/32/16/8 均为 8 float 的倍数 = 32B 对齐
                                 Add(mulDst, mulDst, mulDst[64], 64);
                                 PipeBarrier<PIPE_ALL>();
                                 Add(mulDst, mulDst, mulDst[32], 32);
                                 PipeBarrier<PIPE_ALL>();
                                 Add(mulDst, mulDst, mulDst[16], 16);
                                 PipeBarrier<PIPE_ALL>();
                                 Add(mulDst, mulDst, mulDst[8], 8);
                                 PipeBarrier<PIPE_ALL>();
                                 {
                                     float s = 0.0f;
                                     for (int32_t i = 0; i < 8; i++) {
                                         s += mulDst.GetValue(i);
                                     }
                                     sumTmpF[pair * 8].SetValue(0, s);
                                 }
                             }
                             PipeBarrier<PIPE_ALL>();
                             for (int64_t pair = 0; pair < khkw_; pair++) {
                                 sumBuf.SetValue(ci * khkwV_ + pair,
                                                 sumTmpF[pair * 8].GetValue(0));
                             }
                         }
                         PipeBarrier<PIPE_ALL>();
                     } else {
                        // 快速路径 fp32：Dekker 双拆乘积 + 双重 ReduceSum。只拆 go
                        // 不够——gh*x 的乘法本身仍按 eps 舍入。x/go 都拆成
                        // 12bit+12bit，主项 gh*xh 精确，低阶 gh*xl+gl*xh+gl*xl 单独
                        // 归约后并入 gwLo。乘积误差从 eps*|p| 降到 eps^2*|p|，
                        // err/sum_abs 由 ~4e-10 降到 ~6e-11（M=1e6 实测 bad 4→0）。
                        if constexpr (std::is_same_v<T, float>) {
                          if constexpr (kPlainFp32) {
                            // 普通 fp32：直接 fp32 乘积 + ReduceSum（无 Dekker/Knuth 补偿）
                            for (int64_t ci = 0; ci < curCi; ci++) {
                                for (int64_t pair = 0; pair < khkw_; pair++) {
                                    int64_t kh = pair / kernel_w;
                                    int64_t kw = pair % kernel_w;
                                    int64_t dstOff = PairDstOff(
                                        h_base, w0, curW, wAlign, kh, kw);
                                    int32_t cnt = static_cast<int32_t>(dstOff + curWA);
                                    int64_t xRow = (ci * khkw_ + pair) * xPairRow;
                                    Mul(mulDst, goPair[pair * xPairRow], xPairLocal[xRow], cnt);
                                    PipeBarrier<PIPE_ALL>();
                                    ReduceSum(sumTmp[pair * 8], mulDst, reduceTmp, cnt);
                                    PipeBarrier<PIPE_ALL>();
                                }
                                for (int64_t pair = 0; pair < khkw_; pair++) {
                                    sumBuf.SetValue(ci * khkwV_ + pair,
                                                    sumTmp[pair * 8].GetValue(0));
                                }
                            }
                            PipeBarrier<PIPE_ALL>();
                          } else {
                            LocalTensor<float> xhL = xPairLocal;
                            LocalTensor<float> xlL = xlBuf.Get<float>();
                            LocalTensor<float> spL = spTmpBuf.Get<float>();
                            LocalTensor<float> gohL = goPair;
                            LocalTensor<float> golL = golBuf.Get<float>();
                            LocalTensor<float> pLoL = pLoBuf.Get<float>();
                            LocalTensor<float> spMulL = spMulBuf.Get<float>();
                            LocalTensor<float> loSumL = loSumBuf.Get<float>();
                            constexpr float SPLIT_C = 4097.0f;  // 2^12 + 1
                            // x 拆分：xlL = x - xh，xPairLocal 原地变 xh
                            int32_t nx = static_cast<int32_t>(ciTileAlloc_ * khkw_ * xPairRow);
                            Muls(spL, xhL, SPLIT_C, nx);
                            Sub(xlL, spL, xhL, nx);      // big = C*x - x
                            Sub(spL, spL, xlL, nx);      // hi = C*x - big
                            Sub(xlL, xhL, spL, nx);      // lo = x - hi
                            Muls(xhL, spL, 1.0f, nx);    // xh 落回（不用 UB→UB DataCopy）
                            // go 拆分：[pair][w] 布局与 x 相同
                            int32_t ng = static_cast<int32_t>(khkw_ * xPairRow);
                            Muls(spL, gohL, SPLIT_C, ng);
                            Sub(golL, spL, gohL, ng);
                            Sub(spL, spL, golL, ng);
                            Sub(golL, gohL, spL, ng);
                            Muls(gohL, spL, 1.0f, ng);
                            Duplicate(loSumL, 0.0f,
                                static_cast<int32_t>(khkw_ * 8 + ciTileAlloc_ * khkwV_));
                            PipeBarrier<PIPE_ALL>();
                            for (int64_t ci = 0; ci < curCi; ci++) {
                                for (int64_t pair = 0; pair < khkw_; pair++) {
                                    int64_t kh = pair / kernel_w;
                                    int64_t kw = pair % kernel_w;
                                    int64_t dstOff = PairDstOff(
                                        h_base, w0, curW, wAlign, kh, kw);
                                    int32_t cnt = static_cast<int32_t>(dstOff + curWA);
                                    int64_t xRow = (ci * khkw_ + pair) * xPairRow;
                                    Mul(mulDst, gohL[pair * xPairRow], xhL[xRow], cnt);
                                    PipeBarrier<PIPE_ALL>();
                                    ReduceSum(sumTmp[pair * 8], mulDst, reduceTmp, cnt);
                                    Mul(pLoL, gohL[pair * xPairRow], xlL[xRow], cnt);
                                    Mul(spMulL, golL[pair * xPairRow], xhL[xRow], cnt);
                                    Add(pLoL, pLoL, spMulL, cnt);
                                    Mul(spMulL, golL[pair * xPairRow], xlL[xRow], cnt);
                                    Add(pLoL, pLoL, spMulL, cnt);
                                    PipeBarrier<PIPE_ALL>();
                                    ReduceSum(loSumL[pair * 8], pLoL, reduceTmp, cnt);
                                }
                                PipeBarrier<PIPE_ALL>();
                                for (int64_t pair = 0; pair < khkw_; pair++) {
                                    sumBuf.SetValue(ci * khkwV_ + pair,
                                                    sumTmp[pair * 8].GetValue(0));
                                    loSumL.SetValue(khkw_ * 8 + ci * khkwV_ + pair,
                                                    loSumL[pair * 8].GetValue(0));
                                }
                            }
                            PipeBarrier<PIPE_ALL>();
                          }  // end if constexpr(kPlainFp32) else (Dekker)
                        }
                     }
                    // h_out 维累加：gw[ci][*] += sumBuf[ci][*]（pad pair 残留
                    // 加到 gw pad 列，不影响有效列与写回）
                    // gw += sumBuf 采用 double-double（Knuth two-sum），把 h_out/w0
                    // 线性累加的顺序舍入误差转入低位分量 gwLoFast。Kahan 每步仍
                    // 丢 eps×|partial|（相消坏点的根因，1e-4 严格判据过不去），
                    // two-sum 把该舍入项精确保留，最终 WriteOut 合并得正确舍入和：
                    //   s = hi + x ; z = s - hi ; e = (hi - (s-z)) + (x - z)
                    if (blocked_) {
                      // 分块 fp32：本 w-tile 的乘积和并入块累加器 blkLocal（普通 fp32）。
                      // 注意 fast 路径 sumBuf 只含 Dekker 高阶项(gh*xh)，低阶项 p_lo 在
                      // loSumBuf 偏移 khkw_*8 处（布局 [ci*khkwV_+pair]）——必须一并加入，
                      // 否则块内和缺失 ~2.4e-4 相对误差。
                      int32_t nfB = static_cast<int32_t>(ciTileAlloc_ * khkwV_);
                      LocalTensor<float> blkLocal = gwLoBuf.Get<float>();
                      Add(blkLocal, blkLocal, sumBuf, nfB);
                      PipeBarrier<PIPE_ALL>();
                      LocalTensor<float> loSumV = loSumBuf.Get<float>();
                      Add(blkLocal, blkLocal, loSumV[khkw_ * 8], nfB);
                      PipeBarrier<PIPE_ALL>();
                    } else {
                      if constexpr (kPlainFp32) {
                        int32_t nf = static_cast<int32_t>(ciTileAlloc_ * khkwV_);
                        Add(gwLocal, gwLocal, sumBuf, nf);  // 普通 fp32 顺序累加
                        PipeBarrier<PIPE_ALL>();
                      } else {
                        LocalTensor<float> kS = reduceTmp;  // 复用 ReduceSum sharedTmp 作 s
                        LocalTensor<float> kZ = ddZBuf.Get<float>();
                        LocalTensor<float> kE = ddEBuf.Get<float>();
                        int32_t nf = static_cast<int32_t>(ciTileAlloc_ * khkwV_);
                        Add(kS, gwLocal, sumBuf, nf);      // s = hi + x
                        PipeBarrier<PIPE_ALL>();
                        Sub(kZ, kS, gwLocal, nf);          // z = s - hi
                        PipeBarrier<PIPE_ALL>();
                        Sub(kE, kS, kZ, nf);               // s - z
                        PipeBarrier<PIPE_ALL>();
                        Sub(kE, gwLocal, kE, nf);          // e1 = hi - (s - z)
                        PipeBarrier<PIPE_ALL>();
                        Sub(kZ, sumBuf, kZ, nf);           // e2 = x - z
                        PipeBarrier<PIPE_ALL>();
                        Add(kE, kE, kZ, nf);               // e = e1 + e2
                        PipeBarrier<PIPE_ALL>();
                        Add(gwLoFast, gwLoFast, kE, nf);   // lo += e
                        PipeBarrier<PIPE_ALL>();
                        // 低阶乘积和（Dekker p_lo 的归约结果）并入低位分量
                        if constexpr (std::is_same_v<T, float>) {
                            LocalTensor<float> loSumV = loSumBuf.Get<float>();
                            Add(gwLoFast, gwLoFast, loSumV[khkw_ * 8], nf);
                            PipeBarrier<PIPE_ALL>();
                        }
                        DataCopy(gwLocal, kS, nf);         // hi = s
                        PipeBarrier<PIPE_ALL>();
                      }  // end if constexpr(kPlainFp32) else (two-sum)
                    }  // end if(blocked_) else
                }  // end w0 loop
                // 分块 fp32：一行 (n,h_out) 处理完，累计满 G 行则 flush 块累加器到 gwLocal
                if (blocked_) {
                    int32_t nfB = static_cast<int32_t>(ciTileAlloc_ * khkwV_);
                    LocalTensor<float> blkLocal = gwLoBuf.Get<float>();
                    rowsCnt_++;
                    if (rowsCnt_ >= redRowGroup_) {
                        Add(gwLocal, gwLocal, blkLocal, nfB);
                        PipeBarrier<PIPE_ALL>();
                        Duplicate(blkLocal, 0.0f, nfB);
                        PipeBarrier<PIPE_ALL>();
                        rowsCnt_ = 0;
                    }
                }
            }  // end h_out
        }  // end n
        // 分块 fp32：尾部残余块 flush
        if (blocked_) {
            int32_t nfB = static_cast<int32_t>(ciTileAlloc_ * khkwV_);
            LocalTensor<float> blkLocal = gwLoBuf.Get<float>();
            Add(gwLocal, gwLocal, blkLocal, nfB);
            PipeBarrier<PIPE_ALL>();
            Duplicate(blkLocal, 0.0f, nfB);
            PipeBarrier<PIPE_ALL>();
            rowsCnt_ = 0;
        }
        return;
    }

    // 慢速路径（s>1）：xT2 的 pad 列 [khkw_, khkwV_) 必须保持 0——MulAddDst
    // 写 khkwV 列时越界部分 += goF × 0 = 0，不会污染相邻行（提取循环只写
    // [0, khkw_) 列，pad 列保持清零值）。
    Duplicate(xT2Local, zero, static_cast<int32_t>(ciTileAlloc_ * wTile * khkwV_));
    PipeBarrier<PIPE_ALL>();
    // 慢速路径：double-double 累加的低位分量 gwLo 清零（gwLocal 已在
    // ComputeTile 入口清零作为高位分量）。fp16 与 fp32 同一补偿逻辑。
    {
        LocalTensor<float> gwLoInit = gwLoBuf.Get<float>();
        Duplicate(gwLoInit, 0.0f, static_cast<int32_t>(ciTileAlloc_ * khkwV_));
        PipeBarrier<PIPE_ALL>();
    }
    for (int64_t n = 0; n < N; n++) {
        for (int64_t h_out = hLoG; h_out < hHiG; h_out++) {
            int64_t h_base = h_out * stride - padding;
            // go 平面：go[n, co, h_out, :]（单行 W_out 连续）
            DataCopyExtParams gp{1, static_cast<uint32_t>(W_out * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> gpad{false, 0, 0, static_cast<T>(0)};
            DataCopyPad(goPlaneLocal, inputGMY[n * C_out * HowW + co * HowW + h_out * W_out], gp, gpad);
            PipeBarrier<PIPE_ALL>();

            for (int64_t w0 = wLoG; w0 < wHiG; w0 += wTile) {
                int64_t curW = (w0 + wTile > wHiG) ? (wHiG - w0) : wTile;
                // x 平面列窗口 [winStart, winEnd)：覆盖本 wTile 全部 w_out 所需
                // 的 w_in 列。winEnd 先按 unclamped 宽计算再 min(W_in)。
                int64_t winStart = w0 * stride - padding;
                if (winStart < 0) winStart = 0;
                int64_t winEnd = w0 * stride - padding + td_->winW;
                if (winEnd > W_in) winEnd = W_in;
                int64_t winLen = winEnd - winStart;
                if (winLen <= 0) continue;
                // 搬 x 平面：每 ci 每 kh 一行 x[n, ci0+ci, h_base+kh*d, winStart:...]。
                // 行有效性 ⟺ h_in ∈ [0, H_in)，读侧有对应检查，安全。
                for (int64_t ci = 0; ci < curCi; ci++) {
                    for (int64_t kh = 0; kh < kernel_h; kh++) {
                        int64_t h_in = h_base + kh * dilation;
                        if (h_in < 0 || h_in >= H_in) continue;
                        DataCopyExtParams xp{1, static_cast<uint32_t>(winLen * sizeof(T)), 0, 0, 0};
                        DataCopyPadExtParams<T> xpad{false, 0, 0, static_cast<T>(0)};
                        DataCopyPad(xPlaneLocal[ci * R_ * winWA_ + kh * dilation * winWA_],
                                    inputGMX[n * C_in * HinW + (ci0 + ci) * HinW + h_in * W_in + winStart],
                                    xp, xpad);
                    }
                }
                PipeBarrier<PIPE_ALL>();

                if constexpr (std::is_same_v<T, half>) {
                    // fp16 慢速路径：x/go 提升到 float 后走与 fp32 完全相同的
                    // 补偿累加（Dekker 乘积 + Knuth two-sum）。仅提升到 float
                    // 不够——逐项 fp32 求和的误差 ~eps×partial峰值，超大归约下
                    // 会让相消坏点超 1e-3 判据（8x64x128x128 实测 7 个坏点）。
                    LocalTensor<float> rowF = mulDstBuf.Get<float>();
                    LocalTensor<float> gwLo = gwLoBuf.Get<float>();
                    LocalTensor<float> sc = cpScratchBuf.Get<float>();
                    int32_t kv = static_cast<int32_t>(khkwV_);
                    constexpr float SPLIT_C = 4097.0f;  // 2^12 + 1
                    for (int64_t ci = 0; ci < curCi; ci++) {
                        int64_t off = ci * khkwV_;
                        for (int64_t w = w0; w < w0 + curW; w++) {
                            float goF = static_cast<float>(goPlaneLocal.GetValue(w));
                            float gt = goF * SPLIT_C;
                            float gh = gt - (gt - goF);
                            float gl = goF - gh;
                            for (int64_t pair = 0; pair < khkw_; pair++) {
                                int64_t kh = pair / kernel_w;
                                int64_t kw = pair % kernel_w;
                                int64_t h_in = h_base + kh * dilation;
                                int64_t col = w * stride - padding + kw * dilation - winStart;
                                float v = 0.0f;
                                if (h_in >= 0 && h_in < H_in && col >= 0 && col < winLen) {
                                    v = static_cast<float>(xPlaneLocal.GetValue(
                                        ci * R_ * winWA_ + kh * dilation * winWA_ + col));
                                }
                                rowF.SetValue(pair, v);
                            }
                            for (int64_t pair = khkw_; pair < khkwV_; pair++) {
                                rowF.SetValue(pair, 0.0f);
                            }
                            PipeBarrier<PIPE_ALL>();
                            // Dekker 拆分 x -> xh(sc[2kv]), xl(sc[3kv])
                            Muls(sc[0], rowF, SPLIT_C, kv);        // xt
                            Sub(sc[kv], sc[0], rowF, kv);          // xt - x
                            Sub(sc[2 * kv], sc[0], sc[kv], kv);    // xh
                            Sub(sc[3 * kv], rowF, sc[2 * kv], kv); // xl
                            Muls(sc[0], sc[2 * kv], gh, kv);       // p_hi = gh*xh
                            Muls(sc[kv], sc[3 * kv], gh, kv);      // gh*xl
                            Muls(sc[2 * kv], sc[2 * kv], gl, kv);  // gl*xh
                            Add(sc[kv], sc[kv], sc[2 * kv], kv);
                            Muls(sc[2 * kv], sc[3 * kv], gl, kv);  // gl*xl
                            Add(sc[kv], sc[kv], sc[2 * kv], kv);   // p_lo
                            // Knuth two-sum：p_hi 精确加到 (gwLocal[off], gwLo[off])
                            Add(sc[2 * kv], gwLocal[off], sc[0], kv);
                            Sub(sc[3 * kv], sc[2 * kv], gwLocal[off], kv);
                            Sub(sc[0], sc[0], sc[3 * kv], kv);
                            Sub(sc[3 * kv], sc[2 * kv], sc[3 * kv], kv);
                            Sub(sc[3 * kv], gwLocal[off], sc[3 * kv], kv);
                            Add(sc[3 * kv], sc[3 * kv], sc[0], kv);
                            Add(sc[0], sc[3 * kv], sc[kv], kv);
                            Add(gwLo[off], gwLo[off], sc[0], kv);
                            DataCopy(gwLocal[off], sc[2 * kv], kv);
                            PipeBarrier<PIPE_ALL>();
                        }
                    }
                } else {
                    // 提取 xT2[ci][w][pair] = x[ci][kh*d][w_in]（每个位置必写：
                    // 有效取值、无效置 0；pad 列已清零保持 0）。有效性只需
                    // h_in ∈ [0, H_in) 且 col ∈ [0, winLen)：col ≥ 0 ⟺ w_in ≥
                    // winStart ≥ 0 已排除 w < wLo(kw)；col < winLen ⟺ w_in <
                    // winEnd ≤ W_in 已排除 w ≥ wHi(kw)。
                    for (int64_t ci = 0; ci < curCi; ci++) {
                        int64_t ciBase = ci * wTile * khkwV_;
                        for (int64_t w = w0; w < w0 + curW; w++) {
                            int64_t rowBase = ciBase + (w - w0) * khkwV_;
                            for (int64_t pair = 0; pair < khkw_; pair++) {
                                int64_t kh = pair / kernel_w;
                                int64_t kw = pair % kernel_w;
                                int64_t h_in = h_base + kh * dilation;
                                int64_t col = w * stride - padding + kw * dilation - winStart;
                                if (h_in >= 0 && h_in < H_in && col >= 0 && col < winLen) {
                                    xT2Local.SetValue(rowBase + pair,
                                        xPlaneLocal.GetValue(ci * R_ * winWA_ + kh * dilation * winWA_ + col));
                                } else {
                                    xT2Local.SetValue(rowBase + pair, zero);
                                }
                            }
                        }
                    }
                    PipeBarrier<PIPE_ALL>();

                    // 累加：Dekker 补偿乘积 + double-double(Knuth two-sum) 直接累加。
                    // 纯 fp32 有双重误差：①逐项乘积 go*x 的舍入误差；②逐项求和的舍入误差。
                    // 二者在超大归约(如 M=6e5)下按随机游走累积成 ~eps×partial峰值 的绝对
                    // 误差地板(~1e-4~3e-4)，使少量"偶然近零相消"的输出超 rtol=1e-4。
                    // 对策：Dekker 拆分 go=gh+gl、x=xh+xl，令 go*x = gh*xh(12bit×12bit 精确)
                    // + gh*xl+gl*xh+gl*xl(低阶 p_lo)，消除①；再用 Knuth two-sum 把 p_hi 的
                    // 求和舍入误差精确转入低位累加器 gwLo，消除②。最终(hi=gwLocal, lo=gwLo)
                    // 表示精确和到 ~eps^2（相消坏点误差实测 ~1e-7，远低于 1e-4 判据）。
                    if (blocked_) {
                      // 分块 fp32：块累加器 blkLocal（复用 gwLoBuf）累计每个 (ci,w) 的 fp32 乘积
                      LocalTensor<float> blkLocal = gwLoBuf.Get<float>();
                      LocalTensor<float> sc = cpScratchBuf.Get<float>();
                      int32_t kv = static_cast<int32_t>(khkwV_);
                      for (int64_t ci = 0; ci < curCi; ci++) {
                          int64_t ciBase = ci * wTile * khkwV_;
                          int64_t off = ci * khkwV_;
                          for (int64_t w = w0; w < w0 + curW; w++) {
                              float goF = static_cast<float>(goPlaneLocal.GetValue(w));
                              int64_t src = ciBase + (w - w0) * khkwV_;
                              Muls(sc[0], xT2Local[src], goF, kv);          // p = goF * x（fp32）
                              Add(blkLocal[off], blkLocal[off], sc[0], kv); // 块累加（普通 fp32）
                          }
                      }
                      PipeBarrier<PIPE_ALL>();
                    } else {
                      if constexpr (kPlainSlowFp32) {
                        // 普通 fp32：直接 fp32 乘积 + 普通 Add 顺序累加（无 Dekker/Knuth）
                        LocalTensor<float> sc = cpScratchBuf.Get<float>();
                        int32_t kv = static_cast<int32_t>(khkwV_);
                        for (int64_t ci = 0; ci < curCi; ci++) {
                            int64_t ciBase = ci * wTile * khkwV_;
                            int64_t off = ci * khkwV_;
                            for (int64_t w = w0; w < w0 + curW; w++) {
                                float goF = static_cast<float>(goPlaneLocal.GetValue(w));
                                int64_t src = ciBase + (w - w0) * khkwV_;
                                Muls(sc[0], xT2Local[src], goF, kv);          // p = goF * x（fp32）
                                Add(gwLocal[off], gwLocal[off], sc[0], kv);   // 普通 fp32 顺序累加
                            }
                        }
                        PipeBarrier<PIPE_ALL>();
                      } else {
                        LocalTensor<float> gwLo = gwLoBuf.Get<float>();
                        LocalTensor<float> sc = cpScratchBuf.Get<float>();
                        int32_t kv = static_cast<int32_t>(khkwV_);
                        constexpr float SPLIT_C = 4097.0f;  // 2^12 + 1
                        // sc 切片：sc[0]=xt/p_hi/e2/e+p_lo, sc[kv]=xt-x/p_lo, sc[2kv]=xh/s, sc[3kv]=xl/z
                        for (int64_t ci = 0; ci < curCi; ci++) {
                            int64_t ciBase = ci * wTile * khkwV_;
                            int64_t off = ci * khkwV_;
                            for (int64_t w = w0; w < w0 + curW; w++) {
                                float goF = static_cast<float>(goPlaneLocal.GetValue(w));
                                float gt = goF * SPLIT_C;
                                float gh = gt - (gt - goF);
                                float gl = goF - gh;
                                int64_t src = ciBase + (w - w0) * khkwV_;
                                // 拆分 x -> xh(sc[2kv]), xl(sc[3kv])
                                Muls(sc[0], xT2Local[src], SPLIT_C, kv);              // xt
                                Sub(sc[kv], sc[0], xT2Local[src], kv);               // xt - x
                                Sub(sc[2 * kv], sc[0], sc[kv], kv);                  // xh
                                Sub(sc[3 * kv], xT2Local[src], sc[2 * kv], kv);      // xl
                                // 主项 p_hi = gh*xh（12bit×12bit，fp32 精确）-> sc[0]
                                Muls(sc[0], sc[2 * kv], gh, kv);
                                // 低阶 p_lo = gh*xl + gl*xh + gl*xl -> sc[kv]
                                Muls(sc[kv], sc[3 * kv], gh, kv);                    // gh*xl
                                Muls(sc[2 * kv], sc[2 * kv], gl, kv);                // gl*xh（xh 已不再需要）
                                Add(sc[kv], sc[kv], sc[2 * kv], kv);                 // + gl*xh
                                Muls(sc[2 * kv], sc[3 * kv], gl, kv);                // gl*xl
                                Add(sc[kv], sc[kv], sc[2 * kv], kv);                 // p_lo
                                // Knuth two-sum：把 p_hi(sc[0]) 精确加到 (gwLocal[off], gwLo[off])
                                Add(sc[2 * kv], gwLocal[off], sc[0], kv);            // s = hi + p_hi
                                Sub(sc[3 * kv], sc[2 * kv], gwLocal[off], kv);       // z = s - hi
                                Sub(sc[0], sc[0], sc[3 * kv], kv);                   // e2 = p_hi - z
                                Sub(sc[3 * kv], sc[2 * kv], sc[3 * kv], kv);         // s - z
                                Sub(sc[3 * kv], gwLocal[off], sc[3 * kv], kv);       // e1 = hi - (s-z)
                                Add(sc[3 * kv], sc[3 * kv], sc[0], kv);              // e = e1 + e2
                                Add(sc[0], sc[3 * kv], sc[kv], kv);                  // e + p_lo
                                Add(gwLo[off], gwLo[off], sc[0], kv);                // lo += (e + p_lo)
                                DataCopy(gwLocal[off], sc[2 * kv], kv);              // hi = s
                            }
                        }
                        PipeBarrier<PIPE_ALL>();
                      }  // end if constexpr(kPlainSlowFp32) else (Dekker)
                    }  // end if(blocked_) else
                }
                PipeBarrier<PIPE_ALL>();
            }  // end w0 loop
            // 分块 fp32：一行 (n,h_out) 处理完，满 G 行则 flush 块累加器到 gwLocal
            if (blocked_) {
                int32_t nfB = static_cast<int32_t>(ciTileAlloc_ * khkwV_);
                LocalTensor<float> blkLocal = gwLoBuf.Get<float>();
                rowsCnt_++;
                if (rowsCnt_ >= redRowGroup_) {
                    Add(gwLocal, gwLocal, blkLocal, nfB);
                    PipeBarrier<PIPE_ALL>();
                    Duplicate(blkLocal, 0.0f, nfB);
                    PipeBarrier<PIPE_ALL>();
                    rowsCnt_ = 0;
                }
            }
        }  // end h_out loop
    }  // end n loop
    // 分块 fp32：尾部残余块 flush
    if (blocked_) {
        int32_t nfB = static_cast<int32_t>(ciTileAlloc_ * khkwV_);
        LocalTensor<float> blkLocal = gwLoBuf.Get<float>();
        Add(gwLocal, gwLocal, blkLocal, nfB);
        PipeBarrier<PIPE_ALL>();
        Duplicate(blkLocal, 0.0f, nfB);
        PipeBarrier<PIPE_ALL>();
        rowsCnt_ = 0;
    }
}

template <typename T>
__aicore__ inline void Conv2dBackwardWeight<T>::WriteOut(
    int64_t b, int64_t curCi, LocalTensor<float>& gwLocal)
{
    // 写回：gw 布局 [ci][pair] 行宽 khkwV_（MulAddDst 的 dst 必须 32B 对齐）。
    // 标量 pack 到 packBuf（[ci][pair] 紧凑，顺序读无需转置）——注意标量写
    // UB 后 MTE3 读不可靠（write buffer 竞态），必须用向量指令把 packBuf 重
    // 写一遍（Add 加全 0：向量读标量写可靠、向量写 MTE3 读可靠）绕开竞态，
    // 最后单块 DataCopyPad 连续写 GM（核区间 cache line 独占）。
    int64_t epb = BLK_BYTES / static_cast<int64_t>(sizeof(T));
    int64_t elems = curCi * khkw_;
    int64_t elemsA = (elems + epb - 1) / epb * epb;  // 向量刷按完整 32B 块
    LocalTensor<T> packLocal = packBuf.Get<T>();
    // fp32/fp16 输出前把 double-double 低位分量合并回高位（gwLocal += gwLo），
    // 得到正确舍入的精确和再打包。快速路径 gwLo 恒 0，等价原行为。
    {
        LocalTensor<float> gwLo = gwLoBuf.Get<float>();
        Add(gwLocal, gwLocal, gwLo, static_cast<int32_t>(ciTileAlloc_ * khkwV_));
        PipeBarrier<PIPE_ALL>();
    }
    if constexpr (std::is_same_v<T, half>) {
        LocalTensor<T> outLocal = outTmpBuf.Get<T>();
        Cast(outLocal, gwLocal, RoundMode::CAST_NONE,
             static_cast<uint32_t>(ciTileAlloc_ * khkwV_));
        PipeBarrier<PIPE_ALL>();
        for (int64_t ci = 0; ci < curCi; ci++) {
            for (int64_t pair = 0; pair < khkw_; pair++) {
                packLocal.SetValue(ci * khkw_ + pair,
                                   outLocal.GetValue(ci * khkwV_ + pair));
            }
        }
    } else {
        for (int64_t ci = 0; ci < curCi; ci++) {
            for (int64_t pair = 0; pair < khkw_; pair++) {
                packLocal.SetValue(ci * khkw_ + pair,
                                   gwLocal.GetValue(ci * khkwV_ + pair));
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
    // 向量刷：packLocal = packLocal + 0（经向量寄存器中转，MTE3 可读）。
    // 清零 count 必须覆盖 elemsA——zeroLocal 在 Add 里被读 elemsA 个，只清
    // khkwV_ 个时尾部越界读到 packBuf 自身，pack[i] 变成 pack[i]+pack[i-16]。
    LocalTensor<T> zeroLocal = tempBuf.Get<T>();
    Duplicate(zeroLocal, static_cast<T>(0), static_cast<int32_t>(elemsA));
    PipeBarrier<PIPE_ALL>();
    Add(packLocal, packLocal, zeroLocal, static_cast<int32_t>(elemsA));
    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(elems * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGM[b * khkw_], packLocal, copyParams);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Conv2dBackwardWeight<T>::Process()
{
    int64_t C_in = td_->C_in;

    LocalTensor<float> gwLocal = gwBuf.Get<float>();

    for (int64_t b = bStart_; b < bEnd_;) {
        int64_t co = b / C_in;
        int64_t ci0 = b % C_in;
        int64_t curCi = td_->ciTile;
        if (curCi > C_in - ci0) curCi = C_in - ci0;
        if (curCi > bEnd_ - b) curCi = bEnd_ - b;

        ComputeTile(co, ci0, curCi);
        PipeBarrier<PIPE_ALL>();

        WriteOut(b, curCi, gwLocal);
        PipeBarrier<PIPE_ALL>();

        b += curCi;
    }
}

}  // namespace NsConv2dBackwardWeight

#endif // CONV2DBACKWARDWEIGHT_H
