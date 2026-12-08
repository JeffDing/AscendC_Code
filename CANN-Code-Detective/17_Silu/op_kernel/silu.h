/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

// 每轮 UB 处理元素数上限: 双队列(VECIN/VECOUT)各 BUFFER_NUM 深度, 合计
// 4*cap*sizeof(T) 字节, 远小于 192KB UB 池; kernel 侧同时按此值收敛 UB buffer 大小
constexpr int64_t SILU_UB_FACTOR_CAP = 1024;

template <typename T>
class Silu {
public:
    __aicore__ inline Silu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData);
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

    int64_t totalNum_ = 0;    // 输入总元素数
    int64_t blockLength_ = 0; // 每个核处理的元素数量
    int64_t ubLength_ = 0;    // 每次 UB 循环处理的元素数量
    int64_t blockIdx_ = 0;    // 当前核编号
    int64_t offset_ = 0;      // 当前核在 GM 上的起始偏移(元素)
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    if (blockLength_ < 1) {
        blockLength_ = 1;
    }
    if (ubLength_ < 1) {
        ubLength_ = 1;
    }
    // UB buffer 大小收敛, 防御 tiling 侧传入过大 ubFactor
    if (ubLength_ > SILU_UB_FACTOR_CAP) {
        ubLength_ = SILU_UB_FACTOR_CAP;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(totalNum_));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), static_cast<uint32_t>(totalNum_));
    blockIdx_ = static_cast<int64_t>(GetBlockIdx());
    offset_ = blockIdx_ * blockLength_;

    // TPipe 必须显式 InitBuffer, 否则 TQue 的 bufNum 为 0, AllocTensor 会 abort
    const uint32_t slotBytes = static_cast<uint32_t>(ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, slotBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, slotBytes);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[offset_ + progress * ubLength_], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // 输出 Tensor 复用为中间结果:
    //   yLocal = exp(-x) -> yLocal = 1 + exp(-x) -> yLocal = x / (1 + exp(-x))
    AscendC::Muls<T>(yLocal, xLocal, static_cast<T>(-1), static_cast<int32_t>(currentNum));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp<T>(yLocal, yLocal, static_cast<int32_t>(currentNum));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds<T>(yLocal, yLocal, static_cast<T>(1), static_cast<int32_t>(currentNum));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div<T>(yLocal, xLocal, yLocal, static_cast<int32_t>(currentNum));

    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams outParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(outputGMY[offset_ + progress * ubLength_], yLocal, outParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    int64_t total = totalNum_;
    for (int64_t i = 0; i < blockLength_; i += ubLength_) {
        int64_t cur = ubLength_;
        int64_t offset = offset_ + i;
        if (offset >= total) {
            break;
        }
        if (offset + cur > total) {
            cur = total - offset;
        }
        CopyIn(i, cur);
        Compute(cur);
        CopyOut(i, cur);
    }
}

} // namespace NsSilu
#endif // SILU_H
