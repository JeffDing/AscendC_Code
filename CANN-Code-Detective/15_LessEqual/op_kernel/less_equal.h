/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

#include <type_traits>

// CPU 仿真编译时 tikicpulib.h 会间接引入 <functional> 展开 std::less_equal，
// 与算子入口函数名 less_equal 冲突导致 less_equal<1> 歧义，此处仅在 UT 编译期重命名
#if defined(__CCE_KT_TEST__) || defined(ASCENDC_CPU_DEBUG)
#define less_equal less_equal_kernel_impl
#endif

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;
constexpr int32_t BLOCK_ALIGN_SIZE = 32;
// CMPMODE::LE，逐元素判断 x1 <= x2
constexpr int32_t LESS_EQUAL_CMP_MODE = 3;
// SELMODE::VSEL_TENSOR_SCALAR_MODE：dst/src0 为张量、src1 为标量，
// 硬件按掩码张量逐元素选择。与官方 hard_swish_grad_v2_220 的用法一致。
// 不可使用 VSEL_CMPMASK_SPR：该模式经 set_cmpmask 只载入掩码 buffer 起始的
// 256 位，超过一个 repeat 窗口后掩码被重复套用导致结果错误
constexpr int32_t LESS_EQUAL_SEL_MODE = 1;
// kernel 内部 UB 预算：两份输入 + 一份 bool 输出 + 一份比较掩码 + 一份 half 中转
constexpr int64_t UB_BUDGET_BYTES = 96 * 1024;

static __aicore__ inline int64_t CeilDivInt64(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

static __aicore__ inline int64_t FloorAlignInt64(int64_t a, int64_t b)
{
    return a / b * b;
}

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    // 比较结果掩码，每 8 个元素占 1 字节，buffer 按 32 字节对齐
    TBuf<TPosition::VECCALC> cmpBuf;
    // 常量 1 与 Select 结果的中转 buffer，均为 half 类型
    TBuf<TPosition::VECCALC> oneBuf;
    TBuf<TPosition::VECCALC> selBuf;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t blockOffset_ = 0;
    int64_t totalNum_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    int64_t blockIdx = GetBlockIdx();
    blockOffset_ = blockIdx * blockLength_;

    // 每核处理的数据不超过 blockLength_，同时受 totalNum_ 兜底
    int64_t blockTail = totalNum_ - blockOffset_;
    if (blockTail <= 0) {
        blockLength_ = 0;
    } else if (blockTail < blockLength_) {
        blockLength_ = blockTail;
    }

    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + blockOffset_, blockLength_);
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + blockOffset_, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + blockOffset_, blockLength_);

    // 按 UB 预算收敛单次循环长度：两份输入 + 一份 bool 输出 + 一份比较掩码，
    // 另有一份 half 中转结果。单次循环长度按 32B 对齐，
    // 既满足 Compare 的 count * sizeof(T) 为 256 字节整除，也保证掩码按 32B 对齐
    int64_t bytesPerElement = 2 * static_cast<int64_t>(sizeof(T)) + static_cast<int64_t>(sizeof(uint8_t)) +
        static_cast<int64_t>(sizeof(uint8_t)) / 8 + static_cast<int64_t>(sizeof(half));
    int64_t maxUbLength = FloorAlignInt64(UB_BUDGET_BYTES / bytesPerElement, BLOCK_ALIGN_SIZE);
    if (maxUbLength < BLOCK_ALIGN_SIZE) {
        maxUbLength = BLOCK_ALIGN_SIZE;
    }
    if (ubLength_ > maxUbLength) {
        ubLength_ = maxUbLength;
    }
    if (ubLength_ > blockLength_) {
        ubLength_ = blockLength_;
    }
    ubLength_ = FloorAlignInt64(ubLength_, BLOCK_ALIGN_SIZE);
    if (ubLength_ < BLOCK_ALIGN_SIZE) {
        ubLength_ = BLOCK_ALIGN_SIZE;
    }

    int64_t ubBytes = ubLength_ * static_cast<int64_t>(sizeof(T));
    ubBytes = (ubBytes + BLOCK_ALIGN_SIZE - 1) / BLOCK_ALIGN_SIZE * BLOCK_ALIGN_SIZE;

    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_);

    // 比较掩码按 8 个元素 1 字节打包，buffer 按 32B 对齐
    int64_t maskBytes = (CeilDivInt64(ubLength_, 8) + BLOCK_ALIGN_SIZE - 1) / BLOCK_ALIGN_SIZE * BLOCK_ALIGN_SIZE;
    if (maskBytes < BLOCK_ALIGN_SIZE) {
        maskBytes = BLOCK_ALIGN_SIZE;
    }
    pipe.InitBuffer(cmpBuf, maskBytes);
    pipe.InitBuffer(oneBuf, ubLength_ * static_cast<int64_t>(sizeof(half)));
    pipe.InitBuffer(selBuf, ubLength_ * static_cast<int64_t>(sizeof(half)));

    // 常量 1 与输入数据无关，在 Init 中一次性填充，供每批 Select 取用
    LocalTensor<half> oneLocal = oneBuf.Get<half>();
    Duplicate(oneLocal, static_cast<half>(1), static_cast<int32_t>(ubLength_));
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    DataCopy(x1Local, inputGMX1[progress], currentNum);
    DataCopy(x2Local, inputGMX2[progress], currentNum);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> cmpLocal = cmpBuf.Get<uint8_t>();
    LocalTensor<half> oneLocal = oneBuf.Get<half>();
    LocalTensor<half> selLocal = selBuf.Get<half>();

    // x1 <= x2 时对应掩码位为 1，否则为 0。
    // Compare 要求 count * sizeof(T) 为 256 字节整除：half 需 128 的倍数，
    // float 需 64 的倍数，故把 count 向上对齐到 256 字节对应的元素数，
    // 多余元素只影响掩码尾部，不会参与输出
    int64_t cmpAlign = 256 / static_cast<int64_t>(sizeof(T));
    int64_t cmpNum = CeilDivInt64(currentNum, cmpAlign) * cmpAlign;
    Compare(cmpLocal, x1Local, x2Local, static_cast<CMPMODE>(LESS_EQUAL_CMP_MODE),
        static_cast<uint32_t>(cmpNum));
    PipeBarrier<PIPE_ALL>();

    // 掩码位为 1（x1 <= x2）时选常量 1，否则选常量 0。
    // 使用 VSEL_TENSOR_SCALAR_MODE：dst/src0 为张量、src1 为标量，
    // 硬件按掩码张量逐元素选择，与官方 hard_swish_grad_v2_220 用法一致，
    // 不依赖 SPR 掩码寄存器，可正确处理任意长度
    Select(selLocal, cmpLocal, oneLocal, static_cast<half>(0),
        static_cast<SELMODE>(LESS_EQUAL_SEL_MODE), static_cast<uint32_t>(currentNum));
    PipeBarrier<PIPE_ALL>();

    // 转换为 bool 输出：half 的 1.0/0.0 转 uint8 后即为 1/0
    Cast(yLocal, selLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(currentNum));
    PipeBarrier<PIPE_ALL>();

    outputQueueY.EnQue(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    DataCopy(outputGMY[progress], yLocal, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t loopNum = CeilDivInt64(blockLength_, ubLength_);
    for (int64_t i = 0; i < loopNum; i++) {
        int64_t progress = i * ubLength_;
        int64_t currentNum = blockLength_ - progress;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
