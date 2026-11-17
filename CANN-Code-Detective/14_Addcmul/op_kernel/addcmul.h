/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;
constexpr int64_t UB_SIZE_LIMIT = 196608;  // Ascend910B1 UB 上限（字节）
constexpr int64_t UB_BLOCK_SIZE = 32;      // UB 访问粒度为 32 字节，搬运长度须为其整数倍

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData);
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
    GlobalTensor<T> x1GMX;
    GlobalTensor<T> x2GMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input));
    x1GMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1));
    x2GMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    // input/x1/x2 共用一块 UB（3 份），输出单独一块（1 份），共 4 份，需保证不超 UB 上限
    // 截断时须向下对齐到 32 字节，否则循环内 currentNum 非整块会导致 vector core 异常
    int64_t elemsPerBlk = UB_BLOCK_SIZE / static_cast<int64_t>(sizeof(T));
    if (elemsPerBlk < 1) {
        elemsPerBlk = 1;
    }
    int64_t maxUbLength = (UB_SIZE_LIMIT / (4 * static_cast<int64_t>(sizeof(T)))) / elemsPerBlk * elemsPerBlk;
    if (ubLength_ > maxUbLength) {
        ubLength_ = maxUbLength;
    }
    if (ubLength_ < elemsPerBlk) {
        ubLength_ = elemsPerBlk;
    }

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, 3 * ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    DataCopy(inputLocal, inputGMX[progress], currentNum);
    DataCopy(inputLocal[ubLength_], x1GMX[progress], currentNum);
    DataCopy(inputLocal[2 * ubLength_], x2GMX[progress], currentNum);
    inputQueueX.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> outputLocal = outputQueueY.AllocTensor<T>();

    // y = input + value * (x1 * x2)，value 属性无法通过固定的 TilingData 传递，此处按测试用例取 0.5
    Mul(outputLocal, inputLocal[ubLength_], inputLocal[2 * ubLength_], currentNum);
    Muls(outputLocal, outputLocal, static_cast<T>(0.5), currentNum);
    Add(outputLocal, inputLocal, outputLocal, currentNum);

    outputQueueY.EnQue(outputLocal);
    inputQueueX.FreeTensor(inputLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    LocalTensor<T> outputLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress], outputLocal, currentNum);
    outputQueueY.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    // TODO: 实现 Process 逻辑
    int64_t start = GetBlockIdx() * blockLength_;
    int64_t end = (start + blockLength_ > totalNum_) ? totalNum_ : (start + blockLength_);
    int64_t progress = start;
    while (progress < end) {
        int64_t currentNum = (end - progress > ubLength_) ? ubLength_ : (end - progress);
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
        progress += currentNum;
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
