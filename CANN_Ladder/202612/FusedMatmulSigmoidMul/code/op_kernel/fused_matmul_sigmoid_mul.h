/*!
 * \file fused_matmul_sigmoid_mul.h
 * \brief FusedMatmulSigmoidMul 算子 kernel 类定义
 *
 * Y[m, n, d] = attention[m, n, d] * sigmoid(sum_k x[m, k] * weight[n, k])
 *
 * 提供两条实现路径，由 tilingKey 选择（tilingKey 同时等于 tiling 中的 implMode）：
 *   0（AIV）  ：纯向量实现，Gate 沿 K 方向分块 Mul+Add 累加后 ReduceSum，适合小规模；
 *   1（cube） ：Gate 由 cube 完成 M×N×K 矩阵乘（AIV 通过 KFC 驱动 AIC），
 *               写入 workspace 后由 AIV 做 sigmoid 并与 attention 相乘。
 *               按 m 分段，段内把 (m, n) 平面切成 mCores × nCores 个矩形，
 *               每个 AIV 核只消费自己矩形内的 Gate，天然无需跨核同步。
 */

#ifndef FUSEDMATMULSIGMOIDMUL_H
#define FUSEDMATMULSIGMOIDMUL_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fused_matmul_sigmoid_mul_tiling_data.h"
#include "fused_matmul_sigmoid_mul_tiling_key.h"

namespace NsFusedMatmulSigmoidMul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t BLK_BF16 = 16;  // 32B / 2B
constexpr int64_t BLK_F32 = 8;    // 32B / 4B

template <typename T>
class FusedMatmulSigmoidMul {
public:
    __aicore__ inline FusedMatmulSigmoidMul(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR attention, GM_ADDR y,
                                const FusedMatmulSigmoidMulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(const GlobalTensor<T>& src, LocalTensor<T>& dst, int64_t offset, int64_t len);
    __aicore__ inline float ComputeGate(int64_t m, int64_t n);
    __aicore__ inline void StoreRow(int64_t row, float s);

    TPipe pipe;
    TBuf<QuePosition::VECCALC> xBfBuf;
    TBuf<QuePosition::VECCALC> wBfBuf;
    TBuf<QuePosition::VECCALC> xBuf;
    TBuf<QuePosition::VECCALC> wBuf;
    TBuf<QuePosition::VECCALC> accBuf;
    TBuf<QuePosition::VECCALC> tmpBuf;
    TBuf<QuePosition::VECCALC> workBuf;
    TBuf<QuePosition::VECCALC> sigBuf;
    TBuf<QuePosition::VECCALC> oneBuf;
    TBuf<QuePosition::VECCALC> attBfBuf;
    TBuf<QuePosition::VECCALC> attBuf;
    TBuf<QuePosition::VECCALC> outBfBuf;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> wGm_;
    GlobalTensor<T> attGm_;
    GlobalTensor<T> yGm_;

    const FusedMatmulSigmoidMulTilingData* td_ = nullptr;
    int64_t startRow_ = 0;
    int64_t endRow_ = 0;
};

template <typename T>
__aicore__ inline void FusedMatmulSigmoidMul<T>::Init(GM_ADDR x, GM_ADDR weight, GM_ADDR attention, GM_ADDR y,
                                                      const FusedMatmulSigmoidMulTilingData* tilingData)
{
    td_ = tilingData;

    int64_t totalRows = td_->totalRows;
    int64_t coreId = static_cast<int64_t>(GetBlockIdx());
    startRow_ = coreId * td_->rowsPerCore;
    endRow_ = startRow_ + td_->rowsPerCore;
    if (startRow_ > totalRows) {
        startRow_ = totalRows;
    }
    if (endRow_ > totalRows) {
        endRow_ = totalRows;
    }

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    wGm_.SetGlobalBuffer((__gm__ T*)weight);
    attGm_.SetGlobalBuffer((__gm__ T*)attention);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    int64_t tileK = td_->tileK;
    int64_t tileD = td_->tileD;

    pipe.InitBuffer(xBfBuf, tileK * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(wBfBuf, tileK * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(xBuf, tileK * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(wBuf, tileK * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(accBuf, tileK * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(tmpBuf, tileK * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(workBuf, tileK * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(sigBuf, BLK_F32 * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(oneBuf, BLK_F32 * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(attBfBuf, tileD * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(attBuf, tileD * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(outBfBuf, tileD * static_cast<int64_t>(sizeof(T)));
}

template <typename T>
__aicore__ inline void FusedMatmulSigmoidMul<T>::CopyIn(const GlobalTensor<T>& src, LocalTensor<T>& dst,
                                                        int64_t offset, int64_t len)
{
    int64_t alignLen = (len + BLK_BF16 - 1) / BLK_BF16 * BLK_BF16;
    uint8_t rightPad = static_cast<uint8_t>(alignLen - len);
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{rightPad > 0, 0, rightPad, static_cast<T>(0)};
    DataCopyPad(dst, src[offset], copyParams, padParams);
}

template <typename T>
__aicore__ inline float FusedMatmulSigmoidMul<T>::ComputeGate(int64_t m, int64_t n)
{
    LocalTensor<T> xBf = xBfBuf.Get<T>();
    LocalTensor<T> wBf = wBfBuf.Get<T>();
    LocalTensor<float> xF = xBuf.Get<float>();
    LocalTensor<float> wF = wBuf.Get<float>();
    LocalTensor<float> acc = accBuf.Get<float>();
    LocalTensor<float> tmp = tmpBuf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> sum = sigBuf.Get<float>();
    LocalTensor<float> one = oneBuf.Get<float>();

    const int64_t K = td_->k;
    const int64_t tileK = td_->tileK;
    const int64_t xBase = m * K;
    const int64_t wBase = n * K;

    Duplicate(acc, 0.0f, static_cast<int32_t>(tileK));
    PipeBarrier<PIPE_V>();

    for (int64_t k0 = 0; k0 < K; k0 += tileK) {
        int64_t len = K - k0;
        if (len > tileK) {
            len = tileK;
        }
        int64_t alignLen = (len + BLK_BF16 - 1) / BLK_BF16 * BLK_BF16;
        CopyIn(xGm_, xBf, xBase + k0, len);
        CopyIn(wGm_, wBf, wBase + k0, len);
        PipeBarrier<PIPE_ALL>();
        Cast(xF, xBf, RoundMode::CAST_NONE, static_cast<int32_t>(alignLen));
        Cast(wF, wBf, RoundMode::CAST_NONE, static_cast<int32_t>(alignLen));
        PipeBarrier<PIPE_V>();
        Mul(tmp, xF, wF, static_cast<int32_t>(alignLen));
        PipeBarrier<PIPE_V>();
        Add(acc, acc, tmp, static_cast<int32_t>(alignLen));
        // 下一轮会覆盖 xBf/wBf，必须等本轮向量读完成
        PipeBarrier<PIPE_ALL>();
    }

    ReduceSum<float>(sum, acc, work, static_cast<int32_t>(tileK));
    PipeBarrier<PIPE_ALL>();

    // sigmoid(g) = 1 / (1 + exp(-g))，FLOAT32 计算
    Duplicate(one, 1.0f, static_cast<int32_t>(BLK_F32));
    Muls(tmp, sum, -1.0f, static_cast<int32_t>(BLK_F32));
    PipeBarrier<PIPE_V>();
    Exp(tmp, tmp, static_cast<int32_t>(BLK_F32));
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 1.0f, static_cast<int32_t>(BLK_F32));
    PipeBarrier<PIPE_V>();
    Div(sum, one, tmp, static_cast<int32_t>(BLK_F32));
    PipeBarrier<PIPE_ALL>();

    return sum.GetValue(0);
}

template <typename T>
__aicore__ inline void FusedMatmulSigmoidMul<T>::StoreRow(int64_t row, float s)
{
    LocalTensor<T> attBf = attBfBuf.Get<T>();
    LocalTensor<float> attF = attBuf.Get<float>();
    LocalTensor<T> outBf = outBfBuf.Get<T>();

    const int64_t D = td_->d;
    const int64_t tileD = td_->tileD;
    const int64_t rowBase = row * D;

    for (int64_t d0 = 0; d0 < D; d0 += tileD) {
        int64_t len = D - d0;
        if (len > tileD) {
            len = tileD;
        }
        int64_t alignLen = (len + BLK_BF16 - 1) / BLK_BF16 * BLK_BF16;
        CopyIn(attGm_, attBf, rowBase + d0, len);
        PipeBarrier<PIPE_ALL>();
        Cast(attF, attBf, RoundMode::CAST_NONE, static_cast<int32_t>(alignLen));
        PipeBarrier<PIPE_V>();
        Muls(attF, attF, s, static_cast<int32_t>(alignLen));
        PipeBarrier<PIPE_V>();
        Cast(outBf, attF, RoundMode::CAST_RINT, static_cast<int32_t>(alignLen));
        // 写 GM 前必须等向量 Cast 完成，避免搬出 UB 中的旧数据
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
        DataCopyPad(yGm_[rowBase + d0], outBf, copyParams);
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline void FusedMatmulSigmoidMul<T>::Process()
{
    for (int64_t row = startRow_; row < endRow_; ++row) {
        int64_t m = row / td_->n;
        int64_t n = row - m * td_->n;
        float s = ComputeGate(m, n);
        StoreRow(row, s);
    }
}

/* ========================================================================
 * cube + vector 融合实现
 *
 * 关键点：
 *  - REGIST_MATMUL_OBJ 在 AIC 上进入 KfcServer 常驻循环，全部 AIV 退出后
 *    才 return，因此矩阵乘必须由 AIV 侧（KFC client）发起，AIC 不做业务逻辑。
 *  - 每个 AIV 核独占一个 (mIdx, nIdx) 矩形：先发起自己矩形的矩阵乘并等待完成，
 *    再消费同一矩形内的 Gate，因此不存在跨核同步。
 *  - Gate 的按行广播（sigmoid 值乘到 D 维）用 Brcb 逐级展开（8→64→512），
 *    避免逐行 GetValue 带来的标量同步。
 * ======================================================================== */

template <typename T>
class FusedMatmulSigmoidMulCube {
public:
    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, T, false>;
    using BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, T, true>;
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, false>;
    using BiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, false>;
    // matmul::Matmul 在 AIV 侧解析为 MatmulClient（KFC client），在 AIC 侧解析为
    // MatmulServiceAux（KFC server），二者都提供 SetOrgShape/IterateAll 等接口。
    using MMType = matmul::Matmul<AType, BType, CType, BiasType>;

    __aicore__ inline FusedMatmulSigmoidMulCube(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR attention, GM_ADDR y, GM_ADDR workspace,
                                const FusedMatmulSigmoidMulTilingData* tilingData, TPipe* pipe, MMType* mm);
    __aicore__ inline void Process();

private:
    __aicore__ inline void GateMatmul(int64_t segBaseRow, int64_t mBegin, int64_t curRows, int64_t curM,
                                      int64_t nBegin, int64_t curN);
    __aicore__ inline void Epilogue(int64_t segBaseRow, int64_t mBegin, int64_t mEnd, int64_t nBegin, int64_t nEnd);
    __aicore__ inline void CopyInGate(const LocalTensor<float>& dst, int64_t offset, int64_t len);
    __aicore__ inline void CopyInAtt(const LocalTensor<T>& dst, int64_t offset, int64_t rows, int64_t cols);
    __aicore__ inline void CopyOutAtt(int64_t offset, const LocalTensor<T>& src, int64_t rows, int64_t cols);
    __aicore__ inline LocalTensor<float> ExpandS(const LocalTensor<float>& src, int64_t rows);

    TPipe* pipe_ = nullptr;
    MMType* mm_ = nullptr;

    TBuf<QuePosition::VECCALC> gBuf;
    TBuf<QuePosition::VECCALC> sBuf;
    TBuf<QuePosition::VECCALC> expBuf;
    TBuf<QuePosition::VECCALC> attBfBuf;
    TBuf<QuePosition::VECCALC> attBuf;
    TBuf<QuePosition::VECCALC> outBfBuf;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> wGm_;
    GlobalTensor<T> attGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> wsGm_;

    const FusedMatmulSigmoidMulTilingData* td_ = nullptr;
    int64_t wsBase_ = 0;      // 本核在 Gate workspace 中的起始元素偏移（每核一块 singleM*singleN）
    int64_t rowWidth_ = 64;   // AIV tile 的列宽（8^k，bf16 行按 32B 对齐后与之匹配）
    int64_t tileRows_ = 1;    // AIV tile 的行数
    int64_t dChunk_ = 64;     // D 方向单次处理列数
};

template <typename T>
__aicore__ inline void FusedMatmulSigmoidMulCube<T>::Init(GM_ADDR x, GM_ADDR weight, GM_ADDR attention, GM_ADDR y,
                                                          GM_ADDR workspace,
                                                          const FusedMatmulSigmoidMulTilingData* tilingData,
                                                          TPipe* pipe, MMType* mm)
{
    td_ = tilingData;
    pipe_ = pipe;
    mm_ = mm;

    xGm_.SetGlobalBuffer((__gm__ T*)x, td_->m * td_->k);
    wGm_.SetGlobalBuffer((__gm__ T*)weight, td_->n * td_->k);
    attGm_.SetGlobalBuffer((__gm__ T*)attention, td_->totalRows * td_->d);
    yGm_.SetGlobalBuffer((__gm__ T*)y, td_->totalRows * td_->d);
    wsGm_.SetGlobalBuffer((__gm__ float*)GetUserWorkspace(workspace));

    rowWidth_ = td_->vecWidth;
    tileRows_ = td_->tileElems / rowWidth_;
    // Epilogue 每次最多展开 128 行：Brcb 的 repeat 是 uint8，且源数据必须全部有效
    if (tileRows_ > 128) {
        tileRows_ = 128;
    }
    // s[c1] 作为 Brcb 的源必须 32B 对齐，因此行步进取 8 的倍数
    tileRows_ = tileRows_ / 8 * 8;
    if (tileRows_ < 8) {
        tileRows_ = 8;
    }
    dChunk_ = (td_->d >= rowWidth_) ? rowWidth_ : td_->d;
    if (dChunk_ < 1) {
        dChunk_ = 1;
    }

    pipe_->InitBuffer(gBuf, td_->gTile * static_cast<int64_t>(sizeof(float)));
    pipe_->InitBuffer(sBuf, td_->gTile * static_cast<int64_t>(sizeof(float)));
    pipe_->InitBuffer(expBuf, 2 * td_->tileElems * static_cast<int64_t>(sizeof(float)));
    pipe_->InitBuffer(attBfBuf, td_->tileElems * static_cast<int64_t>(sizeof(T)));
    pipe_->InitBuffer(attBuf, td_->tileElems * static_cast<int64_t>(sizeof(float)));
    pipe_->InitBuffer(outBfBuf, td_->tileElems * static_cast<int64_t>(sizeof(T)));
}

template <typename T>
__aicore__ inline void FusedMatmulSigmoidMulCube<T>::GateMatmul(int64_t segBaseRow, int64_t mBegin,
                                                                int64_t curRows, int64_t curM, int64_t nBegin,
                                                                int64_t curN)
{
    const int64_t K = td_->k;
    const int64_t N = td_->n;
    mm_->SetOrgShape(static_cast<int32_t>(curM), static_cast<int32_t>(N), static_cast<int32_t>(K));
    mm_->SetSingleShape(static_cast<int32_t>(curRows), static_cast<int32_t>(curN), static_cast<int32_t>(K));
    mm_->SetTensorA(xGm_[(segBaseRow + mBegin) * K]);
    // weight 为 (N, K) 行主序，必须显式声明 B 转置；SetTensorB 的默认实参是 false
    mm_->SetTensorB(wGm_[nBegin * K], true);
    // enSequentialWrite 只能为 true（false 时 KFC 的 WaitIterateAll 不支持，系统不响应）。
    // true 时 cube 按 baseM*baseN 紧密平铺，因此每核必须写自己独立的紧凑区域，
    // 只要 baseN == singleN，紧密布局的地址就是 (row * singleN + col)。
    // 第 4 个参数 waitIterateAll 必须为 true：AIC 服务端只在 sync||waitIterateAll 成立时
    // 才 NotifyEvent<PIPE_FIX>，否则随后的 WaitIterateAll 永远等不到事件（死锁）。
    mm_->template IterateAll<false>(wsGm_[wsBase_], 0, true, true);
    mm_->WaitIterateAll();
    mm_->End();
}

template <typename T>
__aicore__ inline void FusedMatmulSigmoidMulCube<T>::CopyInGate(const LocalTensor<float>& dst, int64_t offset,
                                                                int64_t len)
{
    int64_t alignLen = (len + BLK_F32 - 1) / BLK_F32 * BLK_F32;
    uint8_t rightPad = static_cast<uint8_t>(alignLen - len);
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{rightPad > 0, 0, rightPad, 0.0f};
    DataCopyPad(dst, wsGm_[offset], copyParams, padParams);
}

template <typename T>
__aicore__ inline void FusedMatmulSigmoidMulCube<T>::CopyInAtt(const LocalTensor<T>& dst, int64_t offset,
                                                               int64_t rows, int64_t cols)
{
    // 行间在 UB 上按 rowWidth_ 对齐，行内有效数据补齐到 32B
    int64_t padElems = (cols + BLK_BF16 - 1) / BLK_BF16 * BLK_BF16 - cols;
    int64_t dataBlocks = ((cols * static_cast<int64_t>(sizeof(T)) + 31) / 32);
    int64_t rowBlocks = rowWidth_ * static_cast<int64_t>(sizeof(T)) / 32;
    uint32_t dstGap = static_cast<uint32_t>(rowBlocks - dataBlocks);
    DataCopyExtParams copyParams{
        static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * static_cast<int64_t>(sizeof(T))),
        static_cast<uint32_t>((td_->d - cols) * static_cast<int64_t>(sizeof(T))), dstGap, 0};
    DataCopyPadExtParams<T> padParams{padElems > 0, 0, static_cast<uint8_t>(padElems), static_cast<T>(0)};
    DataCopyPad(dst, attGm_[offset], copyParams, padParams);
}

template <typename T>
__aicore__ inline void FusedMatmulSigmoidMulCube<T>::CopyOutAtt(int64_t offset, const LocalTensor<T>& src,
                                                                int64_t rows, int64_t cols)
{
    int64_t dataBlocks = ((cols * static_cast<int64_t>(sizeof(T)) + 31) / 32);
    int64_t rowBlocks = rowWidth_ * static_cast<int64_t>(sizeof(T)) / 32;
    uint32_t srcGap = static_cast<uint32_t>(rowBlocks - dataBlocks);
    DataCopyExtParams copyParams{
        static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * static_cast<int64_t>(sizeof(T))), srcGap,
        static_cast<uint32_t>((td_->d - cols) * static_cast<int64_t>(sizeof(T))), 0};
    DataCopyPad(yGm_[offset], src, copyParams);
}

template <typename T>
__aicore__ inline LocalTensor<float> FusedMatmulSigmoidMulCube<T>::ExpandS(const LocalTensor<float>& src,
                                                                           int64_t rows)
{
    // 每元素广播到 8 个连续元素，逐级 8 倍展开到 rowWidth_
    LocalTensor<float> all = expBuf.Get<float>();
    LocalTensor<float> cur = all;
    LocalTensor<float> nxt = all[td_->tileElems];
    BrcbRepeatParams params(1, 8);
    int64_t cnt = rows;
    Brcb(cur, src, static_cast<uint8_t>((cnt + 7) / 8), params);
    cnt *= 8;
    int64_t width = 8;
    while (width < rowWidth_) {
        Brcb(nxt, cur, static_cast<uint8_t>((cnt + 7) / 8), params);
        LocalTensor<float> tmp = cur;
        cur = nxt;
        nxt = tmp;
        cnt *= 8;
        width *= 8;
    }
    return cur;
}

template <typename T>
__aicore__ inline void FusedMatmulSigmoidMulCube<T>::Epilogue(int64_t segBaseRow, int64_t mBegin, int64_t mEnd,
                                                              int64_t nBegin, int64_t nEnd)
{
    const int64_t N = td_->n;
    const int64_t D = td_->d;
    const int64_t gTile = td_->gTile;
    const int64_t rows = tileRows_;
    const int64_t dl = dChunk_;

    LocalTensor<float> g = gBuf.Get<float>();
    LocalTensor<float> s = sBuf.Get<float>();
    LocalTensor<T> attBf = attBfBuf.Get<T>();
    LocalTensor<float> attF = attBuf.Get<float>();
    LocalTensor<T> outBf = outBfBuf.Get<T>();

    int64_t curN = nEnd - nBegin;
    for (int64_t r = mBegin; r < mEnd; ++r) {
        // cube 按 enSequentialWrite=true 平铺到本核的紧凑区（行步进 = 本块实际列宽 curN）
        int64_t gBase = wsBase_ + (r - mBegin) * curN;
        int64_t aBase = ((segBaseRow + r) * N + nBegin) * D;
        for (int64_t c0 = 0; c0 < curN; c0 += gTile) {
            int64_t gc = curN - c0;
            if (gc > gTile) {
                gc = gTile;
            }
            // Gate: 一次搬入 gc 个 fp32 并整体做 sigmoid
            CopyInGate(g, gBase + c0, gc);
            PipeBarrier<PIPE_ALL>();
            Muls(s, g, -1.0f, static_cast<int32_t>(gc));
            PipeBarrier<PIPE_V>();
            Exp(s, s, static_cast<int32_t>(gc));
            PipeBarrier<PIPE_V>();
            Adds(s, s, 1.0f, static_cast<int32_t>(gc));
            PipeBarrier<PIPE_V>();
            Duplicate(g, 1.0f, static_cast<int32_t>(gc));
            PipeBarrier<PIPE_V>();
            Div(s, g, s, static_cast<int32_t>(gc));
            PipeBarrier<PIPE_ALL>();

            for (int64_t c1 = 0; c1 < gc; c1 += rows) {
                int64_t rc = gc - c1;
                if (rc > rows) {
                    rc = rows;
                }
                // 只按本块实际行数 rc 展开，避免 Brcb 读到 s 的有效范围之外
                LocalTensor<float> sExp = ExpandS(s[c1], rc);
                PipeBarrier<PIPE_ALL>();
                int64_t tileOff = (c0 + c1) * D;
                for (int64_t d0 = 0; d0 < D; d0 += dl) {
                    int64_t cl = D - d0;
                    if (cl > dl) {
                        cl = dl;
                    }
                    int64_t elems = rc * rowWidth_;
                    CopyInAtt(attBf, aBase + tileOff + d0, rc, cl);
                    PipeBarrier<PIPE_ALL>();
                    Cast(attF, attBf, RoundMode::CAST_NONE, static_cast<int32_t>(elems));
                    PipeBarrier<PIPE_V>();
                    Mul(attF, attF, sExp, static_cast<int32_t>(elems));
                    PipeBarrier<PIPE_V>();
                    Cast(outBf, attF, RoundMode::CAST_RINT, static_cast<int32_t>(elems));
                    PipeBarrier<PIPE_ALL>();
                    CopyOutAtt(aBase + tileOff + d0, outBf, rc, cl);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }
}

template <typename T>
__aicore__ inline void FusedMatmulSigmoidMulCube<T>::Process()
{
    const int64_t coreId = static_cast<int64_t>(GetBlockIdx());
    const int64_t N = td_->n;
    const int64_t nCores = td_->nCores;
    const int64_t mCores = td_->mCores;
    if (coreId >= mCores * nCores) {
        return;
    }
    int64_t mIdx = coreId / nCores;
    int64_t nIdx = coreId - mIdx * nCores;
    // 每核在 Gate workspace 中占一块紧凑的 singleM*singleN
    wsBase_ = coreId * td_->singleM * td_->singleN;

    // 核数不足一次覆盖 N 时，每核按 nSegs 循环处理多段（每段复用同一块 ws 区域）
    for (int64_t nSeg = 0; nSeg < td_->nSegs; ++nSeg) {
        int64_t nBegin = (nSeg * nCores + nIdx) * td_->singleN;
        if (nBegin >= N) {
            break;
        }
        int64_t nEnd = nBegin + td_->singleN;
        if (nEnd > N) {
            nEnd = N;
        }
        for (int64_t seg = 0; seg < td_->numSegs; ++seg) {
            int64_t segBaseRow = seg * td_->segRows;
            int64_t curM = td_->m - segBaseRow;
            if (curM > td_->segRows) {
                curM = td_->segRows;
            }
            int64_t mBegin = mIdx * td_->singleM;
            if (mBegin >= curM) {
                continue;
            }
            int64_t mEnd = mBegin + td_->singleM;
            if (mEnd > curM) {
                mEnd = curM;
            }
            GateMatmul(segBaseRow, mBegin, mEnd - mBegin, curM, nBegin, nEnd - nBegin);
            Epilogue(segBaseRow, mBegin, mEnd, nBegin, nEnd);
        }
    }
}

} // namespace NsFusedMatmulSigmoidMul
#endif // FUSEDMATMULSIGMOIDMUL_H
