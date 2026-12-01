/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 */

#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t MAX_CHUNK_ELEMS = 4096;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMMin;
    GlobalTensor<T> inputGMMax;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    inputGMX.SetGlobalBuffer((__gm__ T*)x);
    inputGMMin.SetGlobalBuffer((__gm__ T*)clip_value_min);
    inputGMMax.SetGlobalBuffer((__gm__ T*)clip_value_max);
    outputGMY.SetGlobalBuffer((__gm__ T*)y);
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ > MAX_CHUNK_ELEMS) {
        ubLength_ = MAX_CHUNK_ELEMS;
    }

    // 初始化队列 buffer
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(outputQueue, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
    LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();

    const uint32_t count = static_cast<uint32_t>(currentNum);
    if (currentNum * sizeof(T) > 65535) {
        // DataCopyPad 的 blockLen 为 uint16，超限时回退到 count 模式 DataCopy
        DataCopy(xLocal, inputGMX[progress], count);
        DataCopy(minLocal, inputGMMin[progress], count);
        DataCopy(maxLocal, inputGMMax[progress], count);
    } else {
        const uint16_t blockLen = static_cast<uint16_t>(currentNum * sizeof(T));
        DataCopyPad(xLocal, inputGMX[progress], {1, blockLen, 0, 0}, {false, 0, 0, 0});
        DataCopyPad(minLocal, inputGMMin[progress], {1, blockLen, 0, 0}, {false, 0, 0, 0});
        DataCopyPad(maxLocal, inputGMMax[progress], {1, blockLen, 0, 0}, {false, 0, 0, 0});
    }

    inputQueueX.EnQue(xLocal);
    inputQueueMin.EnQue(minLocal);
    inputQueueMax.EnQue(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> minLocal = inputQueueMin.DeQue<T>();
    LocalTensor<T> maxLocal = inputQueueMax.DeQue<T>();
    LocalTensor<T> yLocal = outputQueue.AllocTensor<T>();

    // y = max(min(x, clip_value_max), clip_value_min)
    Min(yLocal, xLocal, maxLocal, static_cast<uint32_t>(currentNum));
    Max(yLocal, yLocal, minLocal, static_cast<uint32_t>(currentNum));

    inputQueueX.FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
    outputQueue.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    LocalTensor<T> yLocal = outputQueue.DeQue<T>();

    const uint32_t count = static_cast<uint32_t>(currentNum);
    if (currentNum * sizeof(T) > 65535) {
        DataCopy(outputGMY[progress], yLocal, count);
    } else {
        const uint16_t blockLen = static_cast<uint16_t>(currentNum * sizeof(T));
        DataCopyPad(outputGMY[progress], yLocal, {1, blockLen, 0, 0});
    }
    outputQueue.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    // TODO: 实现 Process 逻辑
    int64_t blockIdx = GetBlockIdx();
    int64_t start = blockLength_ * blockIdx;
    int64_t end = start + blockLength_;
    if (end > totalNum_) {
        end = totalNum_;
    }

    for (int64_t progress = start; progress < end; progress += ubLength_) {
        int64_t currentNum = (progress + ubLength_ <= end) ? ubLength_ : (end - progress);
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
