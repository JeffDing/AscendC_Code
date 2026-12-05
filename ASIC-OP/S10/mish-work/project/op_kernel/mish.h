/*!
 * \file mish.h
 * \brief Mish 算子 kernel 类定义
 *
 * Mish: y = x * tanh(softplus(x)), softplus(x) = ln(1 + e^x)
 * 统一在 fp32 域计算（half/bfloat16_t 先升位）。
 * tanh(softplus(x)) 有无溢出的统一公式：
 *   t = 1 - 2/((1+e^x)^2 + 1)
 * 推导：tanh(sp) = (e^2sp-1)/(e^2sp+1)，e^sp = 1+e^x，
 *       代入得 t = ((1+e^x)^2-1)/((1+e^x)^2+1) = 1 - 2/((1+e^x)^2+1)
 * 特殊值行为（硬件浮点语义天然正确）：
 *   x=+inf: e^x=inf, w=inf, den=inf, q=0, t=1, y=+inf
 *   x=-inf: e^x=0, w=1, den=2, q=1, t=0, y=-inf*0=NaN
 *   x=NaN : 传递为 NaN
 *   x 大正: t->1, y≈x；x 大负: t->0, y≈-0（与真值差 < atol）
 */

#ifndef MISH_H
#define MISH_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mish_tiling_data.h"
#include "mish_tiling_key.h"

namespace NsMish {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

// 输入升位到 fp32：half/bfloat16_t 用 Cast
template <typename T>
__aicore__ inline void UpCast(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t n)
{
    Cast(dst, src, RoundMode::CAST_NONE, static_cast<uint32_t>(n));
}

// float 特化：Muls 按位复制（保留 -0/NaN/Inf 语义）
template <>
__aicore__ inline void UpCast<float>(const LocalTensor<float>& dst, const LocalTensor<float>& src, int64_t n)
{
    Muls(dst, src, 1.0f, static_cast<uint32_t>(n));
}

// 结果写回：y = xOrig * tanhVal，先复用 tanhVal 缓冲保存 fp32 结果，再转回 T
template <typename T>
__aicore__ inline void WriteResult(const LocalTensor<T>& yLocal, const LocalTensor<float>& xOrig,
    const LocalTensor<float>& tanhVal, int64_t n)
{
    Mul(tanhVal, xOrig, tanhVal, static_cast<uint32_t>(n));
    Cast(yLocal, tanhVal, RoundMode::CAST_RINT, static_cast<uint32_t>(n));
}

// float 特化：直接 Mul 到输出
template <>
__aicore__ inline void WriteResult<float>(const LocalTensor<float>& yLocal, const LocalTensor<float>& xOrig,
    const LocalTensor<float>& tanhVal, int64_t n)
{
    Mul(yLocal, xOrig, tanhVal, static_cast<uint32_t>(n));
}

template <typename T>
class Mish {
public:
    __aicore__ inline Mish(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const MishTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    // fp32 域计算临时缓冲
    TBuf<TPosition::VECCALC> xOrigBuf;  // 原始输入（fp32 域，只读）
    TBuf<TPosition::VECCALC> xfBuf;     // 工作缓冲（e^x、w）
    TBuf<TPosition::VECCALC> w2Buf;     // 工作缓冲（den、q、t）
    TBuf<TPosition::VECCALC> twoBuf;    // 常量 2.0

    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 0;
    int64_t ubFactor_ = 0;
};

template <typename T>
__aicore__ inline void Mish<T>::Init(GM_ADDR x, GM_ADDR y, const MishTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockFactor_ = tilingData->blockFactor;
    ubFactor_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer((__gm__ T*)x);
    outputGMY.SetGlobalBuffer((__gm__ T*)y);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe.InitBuffer(xOrigBuf, ubFactor_ * sizeof(float));
    pipe.InitBuffer(xfBuf, ubFactor_ * sizeof(float));
    pipe.InitBuffer(w2Buf, ubFactor_ * sizeof(float));
    pipe.InitBuffer(twoBuf, ubFactor_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Mish<T>::Process()
{
    int64_t startIdx = static_cast<int64_t>(GetBlockIdx()) * blockFactor_;
    if (startIdx >= totalNum_) {
        return;
    }
    // 常量 -2.0 一次性填充，循环内复用（t = 1 + (-2)/den）
    LocalTensor<float> two = twoBuf.Get<float>();
    Duplicate(two, -2.0f, static_cast<uint32_t>(ubFactor_));
    int64_t realNum = blockFactor_;
    if (startIdx + realNum > totalNum_) {
        realNum = totalNum_ - startIdx;
    }
    for (int64_t offset = 0; offset < realNum; offset += ubFactor_) {
        int64_t currentNum = (realNum - offset < ubFactor_) ? (realNum - offset) : ubFactor_;
        CopyIn(startIdx + offset, currentNum);
        Compute(currentNum);
        CopyOut(startIdx + offset, currentNum);
    }
}

template <typename T>
__aicore__ inline void Mish<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[progress], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Mish<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> xOrig = xOrigBuf.Get<float>();
    LocalTensor<float> xf = xfBuf.Get<float>();
    LocalTensor<float> w2 = w2Buf.Get<float>();
    LocalTensor<float> two = twoBuf.Get<float>();
    uint32_t n = static_cast<uint32_t>(currentNum);

    UpCast(xOrig, xLocal, currentNum);  // xOrig = fp32(x)

    // t = 1 - 2/((1+e^x)^2 + 1) = 1 + (-2)/((1+e^x)^2 + 1)
    Exp(xf, xOrig, n);                  // v = e^x（xOrig 只读不破坏）
    Adds(xf, xf, 1.0f, n);              // w = 1 + e^x
    Mul(w2, xf, xf, n);                 // w^2
    Adds(w2, w2, 1.0f, n);              // den = w^2 + 1
    Div(w2, two, w2, n);                // q = -2/den（x 大正时 den=inf，q=-0）
    Adds(w2, w2, 1.0f, n);              // t = 1 + q = 1 - 2/den

    // y = x * t
    WriteResult(yLocal, xOrig, w2, currentNum);

    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue<T>(yLocal);
}

template <typename T>
__aicore__ inline void Mish<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

} // namespace NsMish
#endif // MISH_H
