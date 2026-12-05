/*!
 * \file poisson_nll_loss.h
 * \brief PoissonNllLoss 算子 kernel 类定义
 * loss_i（统一 fp32 域计算，half 先升位）:
 *   log_input=true : exp(x) - t*x（大 x 上溢 +inf 属合法语义）
 *   log_input=false: x - t*ln(x + eps)
 *   full=true 且 t>1: += t*ln(t) - t + 0.5*ln(2*pi*t)
 *     （Select 掩码：t<=1 时 0*ln0 等中间 NaN 被丢弃，不传播）
 * reduction=none: 逐元素输出（多核独立写各段，无跨核通信）
 * reduction=sum/mean: 各核 ReduceSum(vcadd)+Kahan 部分和 -> 写 x 输入缓冲
 *   32B 槽位（本环境写用户 workspace 会报 MTE invalid GM address 且破坏同
 *   executor 第 2 次执行，故走输入缓冲；核 0 备份槽区原始输入、合并后写回，
 *   保证二次执行输入不被槽残留污染）-> ffts 双 SyncAll -> core0 读回 Kahan
 *   合并（mean 乘 1/N）写 y[0]
 */

#ifndef POISSONNLLLOSS_H
#define POISSONNLLLOSS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "poisson_nll_loss_tiling_data.h"
#include "poisson_nll_loss_tiling_key.h"

namespace NsPoissonNllLoss {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t WS_SLOT_BYTES = 32; // 部分和槽 32B 对齐（DataCopyPad GM 地址要求）
constexpr float TWO_PI = 6.2831853f;

template <typename T>
class PoissonNllLoss {
public:
    __aicore__ inline PoissonNllLoss() {}

    __aicore__ inline void Init(GM_ADDR input_x, GM_ADDR target, GM_ADDR loss,
        const PoissonNllLossTilingData* tilingData)
    {
        totalNum_ = tilingData->totalNum;
        blockFactor_ = tilingData->blockFactor;
        ubFactor_ = tilingData->ubFactor;
        coreNum_ = tilingData->coreNum;
        reductionMode_ = tilingData->reductionMode;
        logInput_ = tilingData->logInput;
        full_ = tilingData->full;
        eps_ = tilingData->eps;
        meanScale_ = tilingData->meanScale;

        // 本核处理的元素区间 [startIdx_, startIdx_ + blockLength_)，越界核为空核
        startIdx_ = static_cast<int64_t>(GetBlockIdx()) * blockFactor_;
        blockLength_ = totalNum_ - startIdx_;
        if (blockLength_ > blockFactor_) {
            blockLength_ = blockFactor_;
        }
        if (blockLength_ < 0) {
            blockLength_ = 0;
        }

        inputGMX.SetGlobalBuffer((__gm__ T*)input_x, totalNum_);
        inputGMT.SetGlobalBuffer((__gm__ T*)target, totalNum_);
        // x 的 fp32 视图：sum/mean 多核时部分和槽区，槽 i 位于 x + i*32B 字节处
        // （多核时各核数据段起点 >= 槽区末端，写槽不会覆盖未读数据；见 tiling 阈值）
        inputGMXAcc.SetGlobalBuffer((__gm__ float*)input_x,
            totalNum_ * static_cast<int64_t>(sizeof(T)) / static_cast<int64_t>(sizeof(float)));
        outputGMY.SetGlobalBuffer((__gm__ T*)loss, reductionMode_ == 0 ? totalNum_ : 1);
        outputGMYBits.SetGlobalBuffer((__gm__ uint16_t*)loss, 1); // fp16 位转换写入视图

        pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubFactor_ * sizeof(T));
        pipe.InitBuffer(inputQueueT, BUFFER_NUM, ubFactor_ * sizeof(T));
        if constexpr (!IsSameType<T, float>::value) {
            pipe.InitBuffer(bufXf, ubFactor_ * sizeof(float));
            pipe.InitBuffer(bufTf, ubFactor_ * sizeof(float));
        }
        pipe.InitBuffer(bufTmpA, ubFactor_ * sizeof(float));
        pipe.InitBuffer(bufTmpB, ubFactor_ * sizeof(float));
        // Compare/Select 的 count 须 64 对齐（256B），缓冲按 max(ubFactor, 64) 分配
        int64_t calcNum = ubFactor_ < 64 ? 64 : ubFactor_;
        pipe.InitBuffer(bufMask, calcNum * sizeof(uint8_t));
        pipe.InitBuffer(bufReduce, 8 * sizeof(float)); // ReduceSum dst：一个 repeat 输出 8 元素
        if (reductionMode_ == 0) {
            pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubFactor_ * sizeof(T));
        } else {
            pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubFactor_ * sizeof(float)); // V4: 归约 src 中转（对齐缓冲）
            if (blockFactor_ < totalNum_) {
                pipe.InitBuffer(bufWs, coreNum_ * WS_SLOT_BYTES); // 部分和槽回读中转
                pipe.InitBuffer(bufWsBackup, coreNum_ * WS_SLOT_BYTES); // 核 0 备份槽区原始输入（二次执行前恢复）
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (reductionMode_ == 0) {
            // none：逐元素独立计算，空核直接返回
            if (blockLength_ <= 0) {
                return;
            }
            int64_t loopNum = (blockLength_ + ubFactor_ - 1) / ubFactor_;
            for (int64_t i = 0; i < loopNum; i++) {
                int64_t remain = blockLength_ - i * ubFactor_;
                int64_t currentNum = remain < ubFactor_ ? remain : ubFactor_;
                CopyIn(i, currentNum);
                ComputeNone(currentNum);
                CopyOut(i, currentNum);
            }
        } else {
            // sum/mean：各核部分和 -> 跨核合并（acc/comp 用成员变量，避免
            // 局部变量跨内联函数引用传递的兼容性问题）
            bool multiCore = blockFactor_ < totalNum_;
            if (multiCore && static_cast<int64_t>(GetBlockIdx()) == 0) {
                BackupSlots(); // 读输入前备份槽区（x 前段）原始数据，合并后写回
            }
            if (blockLength_ > 0) {
                int64_t loopNum = (blockLength_ + ubFactor_ - 1) / ubFactor_;
                for (int64_t i = 0; i < loopNum; i++) {
                    int64_t remain = blockLength_ - i * ubFactor_;
                    int64_t currentNum = remain < ubFactor_ ? remain : ubFactor_;
                    CopyIn(i, currentNum);
                    ComputeReduce(currentNum);
                }
            }
            if (multiCore) {
                // 双 SyncAll：先等所有核读完输入，再写槽，再等写槽完成读回合并
                SyncAll();
                WritePartSum(acc_);
                SyncAll();
                if (static_cast<int64_t>(GetBlockIdx()) == 0) {
                    MergeAndWrite();
                }
            } else if (static_cast<int64_t>(GetBlockIdx()) == 0) {
                // 单核：本核部分和即全量，mean 乘 1/N 后直接写 y
                if (reductionMode_ == 2) {
                    acc_ = acc_ * meanScale_;
                }
                WriteY();
            }
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum)
    {
        DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        LocalTensor<T> x = inputQueueX.AllocTensor<T>();
        DataCopyPad(x, inputGMX[startIdx_ + progress * ubFactor_], params, padParams);
        inputQueueX.EnQue(x);
        LocalTensor<T> t = inputQueueT.AllocTensor<T>();
        DataCopyPad(t, inputGMT[startIdx_ + progress * ubFactor_], params, padParams);
        inputQueueT.EnQue(t);
    }

    // 逐元素 loss（fp32 域）写入输出段。base 结果在 xf 中（in-place）。
    __aicore__ inline void ComputeNone(int64_t currentNum)
    {
        LocalTensor<T> x = inputQueueX.DeQue<T>();
        LocalTensor<T> t = inputQueueT.DeQue<T>();
        uint32_t un = static_cast<uint32_t>(currentNum);
        LocalTensor<float> xf;
        LocalTensor<float> tf;
        if constexpr (IsSameType<T, float>::value) {
            xf = x; // 直接引用 VECIN 缓冲（已是 fp32 域）
            tf = t;
        } else {
            xf = bufXf.Get<float>();
            tf = bufTf.Get<float>();
            Cast(xf, x, RoundMode::CAST_NONE, un);
            Cast(tf, t, RoundMode::CAST_NONE, un);
        }
        ComputeBase(xf, tf, currentNum);
        LocalTensor<T> yOut = outputQueueY.AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            Muls(yOut, xf, 1.0f, un); // 按位复制（保 -0/NaN/Inf 位型）
        } else {
            Cast(yOut, xf, RoundMode::CAST_RINT, un);
        }
        inputQueueX.FreeTensor(x);
        inputQueueT.FreeTensor(t);
        outputQueueY.EnQue(yOut);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum)
    {
        LocalTensor<T> y = outputQueueY.DeQue<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[startIdx_ + progress * ubFactor_], y, params);
        outputQueueY.FreeTensor(y);
    }

    // sum/mean 路径：段和 ReduceSum 后 Kahan 累加（acc/comp 为成员变量）
    __aicore__ inline void ComputeReduce(int64_t currentNum)
    {
        LocalTensor<T> x = inputQueueX.DeQue<T>();
        LocalTensor<T> t = inputQueueT.DeQue<T>();
        uint32_t un = static_cast<uint32_t>(currentNum);
        LocalTensor<float> xf;
        LocalTensor<float> tf;
        if constexpr (IsSameType<T, float>::value) {
            xf = x;
            tf = t;
        } else {
            xf = bufXf.Get<float>();
            tf = bufTf.Get<float>();
            Cast(xf, x, RoundMode::CAST_NONE, un);
            Cast(tf, t, RoundMode::CAST_NONE, un);
        }
        ComputeBase(xf, tf, currentNum);
        LocalTensor<float> reduceBuf = bufReduce.Get<float>();
        ReduceSum(reduceBuf, xf, reduceBuf, un);
        float s = reduceBuf.GetValue(0);
        inputQueueX.FreeTensor(x);
        inputQueueT.FreeTensor(t);
        // Kahan 补偿累加
        float tK = s - comp_;
        float newY = acc_ + tK;
        comp_ = (newY - acc_) - tK;
        acc_ = newY;
    }

    // loss 基础项 + Stirling 项（fp32 域），结果 in-place 写 xf
    __aicore__ inline void ComputeBase(LocalTensor<float>& xf, LocalTensor<float>& tf, int64_t n)
    {
        uint32_t un = static_cast<uint32_t>(n);
        LocalTensor<float> tmpA = bufTmpA.Get<float>();
        LocalTensor<float> tmpB = bufTmpB.Get<float>();
        if (logInput_) {
            // base = exp(x) - t*x
            Mul(tmpA, tf, xf, un);
            Exp(xf, xf, un);
            Sub(xf, xf, tmpA, un);
        } else {
            // base = x - t*ln(x + eps)
            Adds(tmpB, xf, eps_, un);
            Ln(tmpB, tmpB, un);
            Mul(tmpB, tf, tmpB, un);
            Sub(xf, xf, tmpB, un);
        }
        if (full_) {
            // stirling = t*ln(t) - t + 0.5*ln(2*pi*t)，仅 t > 1 生效。
            // t<=1 时 Ln(t) 为 -inf/NaN、0*(-inf)=NaN 等中间量被 Select 掩码丢弃
            int64_t nc = (n + 63) / 64 * 64;
            LocalTensor<uint8_t> mask = bufMask.Get<uint8_t>();
            Duplicate(tmpA, 1.0f, static_cast<uint32_t>(nc));
            Compare(mask, tf, tmpA, CMPMODE::GT, nc);
            Ln(tmpB, tf, un);
            Mul(tmpB, tf, tmpB, un);
            Sub(tmpB, tmpB, tf, un);
            Muls(tmpA, tf, TWO_PI, un);
            Ln(tmpA, tmpA, un);
            Muls(tmpA, tmpA, 0.5f, un);
            Add(tmpB, tmpB, tmpA, un);
            Duplicate(tmpA, 0.0f, static_cast<uint32_t>(nc));
            Select(tmpB, mask, tmpB, tmpA, SELMODE::VSEL_TENSOR_TENSOR_MODE, nc);
            Add(xf, xf, tmpB, un);
        }
    }

    // 核 0 备份槽区（x 缓冲前 coreNum_*32B）原始输入数据：多核时槽区与核 0
    // 数据段重叠，写槽会破坏输入；同 executor 二次执行前须恢复，否则核 0 把
    // 上次部分和当输入。仅多核 sum/mean 路径、读输入前调用。
    __aicore__ inline void BackupSlots()
    {
        LocalTensor<float> ubBackup = bufWsBackup.Get<float>();
        DataCopyExtParams p{1, static_cast<uint32_t>(coreNum_ * WS_SLOT_BYTES), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(ubBackup, inputGMXAcc[0], p, pad);
        event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(ev);
        WaitFlag<HardEvent::MTE2_S>(ev);
    }

    // 部分和写 x 缓冲槽位（槽 i = x + i*WS_SLOT_BYTES 字节，fp32 视图，Init 已按
    // 32B 对齐——DataCopyPad 的 GM 地址要求）。仅多核路径调用：tiling 阈值
    // N >= coreNum^2*(WS_SLOT_BYTES/sizeof(T)) 保证各核(j>=1)数据段起点 >= 槽区
    // 末端，写槽不覆盖其他核未读数据。MTE3 写普通输入内存跨核可见（本环境
    // workspace 区 MTE 不可写，故走输入缓冲）。
    __aicore__ inline void WritePartSum(float acc)
    {
        constexpr int64_t slotStride = WS_SLOT_BYTES / static_cast<int64_t>(sizeof(float));
        LocalTensor<float> ubWs = bufWs.Get<float>();
        ubWs.SetValue(0, acc);
        event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(ev);
        WaitFlag<HardEvent::S_MTE3>(ev);
        DataCopyExtParams p{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(inputGMXAcc[static_cast<int64_t>(GetBlockIdx()) * slotStride], ubWs, p);
    }

    // ffts SyncAll 后 MTE2 读回各核部分和槽（MTE 为 DMA 直接访存，跨核可见），
    // Kahan 合并（mean 乘 1/N）后写 y
    __aicore__ inline void MergeAndWrite()
    {
        constexpr int64_t slotStride = WS_SLOT_BYTES / static_cast<int64_t>(sizeof(float));
        LocalTensor<float> ubWs = bufWs.Get<float>();
        DataCopyExtParams p{1, static_cast<uint32_t>(coreNum_ * WS_SLOT_BYTES), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(ubWs, inputGMXAcc[0], p, pad);
        event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(ev);
        WaitFlag<HardEvent::MTE2_S>(ev);

        float acc = 0;
        float comp = 0;
        for (int64_t i = 0; i < coreNum_; i++) {
            float s = ubWs.GetValue(i * slotStride);
            float tK = s - comp;
            float newY = acc + tK;
            comp = (newY - acc) - tK;
            acc = newY;
        }
        if (reductionMode_ == 2) {
            acc = acc * meanScale_;
        }
        acc_ = acc;
        WriteY();
        // 恢复槽区原始输入（供同 executor 二次执行）：此时所有核已读完输入
        //（第一个 SyncAll 保证），写回不影响任何核
        LocalTensor<float> ubBackup = bufWsBackup.Get<float>();
        DataCopyExtParams pw{1, static_cast<uint32_t>(coreNum_ * WS_SLOT_BYTES), 0, 0, 0};
        event_t ev2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(ev2);
        WaitFlag<HardEvent::S_MTE3>(ev2);
        DataCopyPad(inputGMXAcc[0], ubBackup, pw);
    }

    // 最终结果写 y。fp16 用编译器 half 转换（dot 已验证；注意不可用
    // "fp32 位型直接右移 16 位"的手写截断——那是 bf16 的正确算法，fp16
    // 指数偏移差 112、尾数错位，会得到完全错误的值）；fp32 走 UB 标量写 +
    // S_MTE3 + DataCopyPad（b32 已验证）
    __aicore__ inline void WriteY()
    {
        if constexpr (IsSameType<T, half>::value) {
            outputGMY.SetValue(0, static_cast<half>(acc_));
        } else {
            LocalTensor<float> yOut = outputQueueY.AllocTensor<float>();
            yOut.SetValue(0, acc_);
            event_t ev2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
            SetFlag<HardEvent::S_MTE3>(ev2);
            WaitFlag<HardEvent::S_MTE3>(ev2);
            outputQueueY.EnQue(yOut);
            LocalTensor<float> yRes = outputQueueY.DeQue<float>();
            DataCopyExtParams yParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            DataCopyPad(outputGMY, yRes, yParams);
            // 等 MTE3 写 y 排空后再退出：残留的 MTE3 状态会使下一次 kernel 执行的
            // ffts 同步（SyncAll 走 PIPE_MTE3 发消息）死锁超时
            event_t ev3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
            SetFlag<HardEvent::MTE3_S>(ev3);
            WaitFlag<HardEvent::MTE3_S>(ev3);
            outputQueueY.FreeTensor(yRes);
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueT;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> bufXf;
    TBuf<TPosition::VECCALC> bufTf;
    TBuf<TPosition::VECCALC> bufTmpA;
    TBuf<TPosition::VECCALC> bufTmpB;
    TBuf<TPosition::VECCALC> bufMask;
    TBuf<TPosition::VECCALC> bufReduce;
    TBuf<TPosition::VECCALC> bufWs;
    TBuf<TPosition::VECCALC> bufWsBackup; // 核 0 备份槽区原始输入（合并后写回）

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMT;
    GlobalTensor<float> inputGMXAcc; // x 的 fp32 视图（部分和槽区）
    GlobalTensor<T> outputGMY;
    GlobalTensor<uint16_t> outputGMYBits; // fp16 位转换写入视图

    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 0;
    int64_t ubFactor_ = 0;
    int64_t coreNum_ = 1;
    int64_t startIdx_ = 0;
    int64_t blockLength_ = 0;
    int64_t reductionMode_ = 2;
    int64_t logInput_ = 1;
    int64_t full_ = 0;
    float eps_ = 1e-8f;
    float meanScale_ = 1.0f;
    float acc_ = 0.0f; // sum/mean 部分和（Kahan 主值）
    float comp_ = 0.0f; // Kahan 补偿值
};

} // namespace NsPoissonNllLoss
#endif // POISSONNLLLOSS_H
