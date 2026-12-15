/*!
 * \file gelu.h
 * \brief Gelu 算子 kernel 类定义
 *
 * y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 *   = x / (1 + exp(-2 * sqrt(2/pi) * (x + 0.044715 * x^3)))
 *
 * 计算统一在 float32 上完成：float16 输入先升精度，输出前再按就近舍入转回。
 */

#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

// -2 * sqrt(2/pi)
constexpr float GELU_COEF_X = -1.5957691216057308f;
// -2 * sqrt(2/pi) * 0.044715
constexpr float GELU_COEF_X3 = -0.0713548162726f;

template <typename T>
class Gelu {
public:
    __aicore__ inline Gelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void ComputeFloat(const LocalTensor<float>& src, const LocalTensor<float>& dst,
                                        const LocalTensor<float>& tmpA, const LocalTensor<float>& tmpB,
                                        int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> tmpX32_;
    TBuf<TPosition::VECCALC> tmpA_;
    TBuf<TPosition::VECCALC> tmpB_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 1;
    int64_t blockLength_ = 0;
    int64_t blockStart_ = 0;
    int64_t ubFactor_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    totalNum_ = tilingData->totalNum;
    blockFactor_ = tilingData->blockFactor;
    ubFactor_ = tilingData->ubFactor;
    if (ubFactor_ <= 0) {
        blockLength_ = 0;
        return;
    }

    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    blockStart_ = blockIdx * blockFactor_;
    if (blockStart_ >= totalNum_) {
        blockLength_ = 0;
        return;
    }
    blockLength_ = totalNum_ - blockStart_;
    if (blockLength_ > blockFactor_) {
        blockLength_ = blockFactor_;
    }

    uint32_t inputBytes = static_cast<uint32_t>(ubFactor_ * static_cast<int64_t>(sizeof(T)));
    inputBytes = (inputBytes + 31U) / 32U * 32U;
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, inputBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, inputBytes);

    uint32_t floatBytes = static_cast<uint32_t>(ubFactor_ * static_cast<int64_t>(sizeof(float)));
    floatBytes = (floatBytes + 31U) / 32U * 32U;
    pipe.InitBuffer(tmpA_, floatBytes);
    pipe.InitBuffer(tmpB_, floatBytes);
    if constexpr (!IsSameType<T, float>::value) {
        pipe.InitBuffer(tmpX32_, floatBytes);
    }
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(xLocal, inputGMX[blockStart_ + progress * ubFactor_], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::ComputeFloat(const LocalTensor<float>& src, const LocalTensor<float>& dst,
                                             const LocalTensor<float>& tmpA, const LocalTensor<float>& tmpB,
                                             int64_t currentNum)
{
    int32_t count = static_cast<int32_t>(currentNum);
    // tmpA = x^3
    Mul(tmpA, src, src, count);
    Mul(tmpA, tmpA, src, count);
    Muls(tmpA, tmpA, GELU_COEF_X3, count);
    // tmpB = -2 * sqrt(2/pi) * x
    Muls(tmpB, src, GELU_COEF_X, count);
    // tmpA = -2 * sqrt(2/pi) * (x + 0.044715 * x^3)
    Add(tmpA, tmpA, tmpB, count);
    Exp(tmpA, tmpA, count);
    Adds(tmpA, tmpA, 1.0f, count);
    // y = x / (1 + exp(...))
    Div(dst, src, tmpA, count);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> tmpA = tmpA_.Get<float>();
    LocalTensor<float> tmpB = tmpB_.Get<float>();

    if constexpr (IsSameType<T, float>::value) {
        ComputeFloat(xLocal, yLocal, tmpA, tmpB, currentNum);
    } else {
        LocalTensor<float> x32 = tmpX32_.Get<float>();
        Cast(x32, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(currentNum));
        ComputeFloat(x32, tmpB, tmpA, tmpB, currentNum);
        Cast(yLocal, tmpB, RoundMode::CAST_RINT, static_cast<uint32_t>(currentNum));
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(outputGMY[blockStart_ + progress * ubFactor_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubFactor_ - 1) / ubFactor_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = blockLength_ - i * ubFactor_;
        if (currentNum > ubFactor_) {
            currentNum = ubFactor_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsGelu
#endif // GELU_H
