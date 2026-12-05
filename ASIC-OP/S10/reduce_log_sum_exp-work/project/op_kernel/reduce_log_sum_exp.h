/*!
 * \file reduce_log_sum_exp.h
 * \brief ReduceLogSumExp 算子 kernel 类定义
 * y[o] = max-shift 的 log-sum-exp：M = max(归约元素)，y = M + ln(Σ exp(x-M))
 * 统一 fp32 域计算（fp16/bf16 先升位，输出降回）。
 * 段结构（host tiling 生成）：rank 维按"是否归约"合并连续同性质段
 *   [K1,R1,...,Km,Rm]，reduceMask 标记归约段，stride 由段长累乘。
 * 连续路径（布局 B：最后段是归约段；或 inner==1）：
 *   每输出 o 对应 rOuterTotal 个连续块（块长 lenRm），块内 ReduceMax/Exp/
 *   ReduceSum + 标量 Kahan 合并到 (M,S,C) 状态，y = M + ln(S+C)。
 * 行路径（布局 A 且 inner>1，最后段是 K_m）：
 *   每 outerK 对应 lenRm*rOuterTotal 条连续行（行宽 inner），按列分块
 *   （chunkCols = min(inner, ubFactor)）逐行向量合并到状态向量
 *   (accMax/accSum/accComp)（向量 Kahan），y[k] = accM + ln(accS+accC)。
 * 多核：0=单核；1=按输出分核（连续路径按 o、行路径按 outerK，各核独立）；
 *   2=reduce 分片槽合并（仅连续路径：各核按外层 R 组合分片核算 partial
 *   (M,S) 写 x 输入缓冲 32B 对齐槽行，核 0 备份/恢复槽区原始输入，双 SyncAll
 *   后合并写 y，保证同 executor 二次执行输入不被槽残留污染）。
 */

#ifndef REDUCELOGSUMEXP_H
#define REDUCELOGSUMEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "reduce_log_sum_exp_tiling_data.h"
#include "reduce_log_sum_exp_tiling_key.h"

namespace NsReduceLogSumExp {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t SLOT_ROW_ALIGN = 32;              // 槽行 32B 对齐（DataCopyPad GM 地址要求）
constexpr int64_t MAX_BLOCK_COUNT = 65535;          // DataCopyExtParams.blockCount 为 uint16
constexpr float NEG_FLT_MAX = -3.402823466e+38f;    // 运行 max 初值（-inf 语义：exp(-inf)=0）

template <typename T>
class ReduceLogSumExp {
public:
    __aicore__ inline ReduceLogSumExp() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR axes, GM_ADDR y,
        const ReduceLogSumExpTilingData* tilingData)
    {
        (void)axes; // axes 值已在 host tiling 解析进 tilingData
        totalNum_ = tilingData->totalNum;
        blockFactor_ = tilingData->blockFactor;
        ubFactor_ = tilingData->ubFactor;
        outerTotal_ = tilingData->outerTotal;
        reduceTotal_ = tilingData->reduceTotal;
        coreNum_ = tilingData->coreNum;
        multiCoreMode_ = tilingData->multiCoreMode;
        inner_ = tilingData->inner;
        lenRm_ = tilingData->lenRm;
        qTotal_ = tilingData->qTotal;
        rOuterTotal_ = tilingData->rOuterTotal;
        layoutB_ = tilingData->layoutB;
        segCount_ = tilingData->segCount;
        reduceMask_ = tilingData->segReduceMask;
        for (int64_t i = 0; i < 8; i++) {
            segLen_[i] = tilingData->segLen[i];
        }
        // 段 stride：段 s 之后所有段长的乘积
        int64_t acc = 1;
        for (int64_t s = segCount_ - 1; s >= 0; s--) {
            stride_[s] = acc;
            acc *= segLen_[s];
        }
        // 最后归约段 rLast_ / 最后 K 段 kLast_
        rLast_ = -1;
        kLast_ = -1;
        for (int64_t s = 0; s < segCount_; s++) {
            if (reduceMask_ & (1LL << s)) {
                rLast_ = s;
            } else {
                kLast_ = s;
            }
        }
        // 归约段总数（>1 即交错/多归约段，行路径公式不成立）
        int64_t reduceSegCount = 0;
        for (int64_t s = 0; s < segCount_; s++) {
            if (reduceMask_ & (1LL << s)) {
                reduceSegCount++;
            }
        }
        // 行/tile 路径适用布局 A（K_m 在 R_m 右侧，inner>1）：读连续 [lenRm×inner] tile 按行归约，
        // 支持任意段序列（含多归约段交错 axes）。布局 B 或 inner==1 走连续路径（R_m 末段连续）。
        rowPath_ = (layoutB_ == 0) && (inner_ > 1);
        rStride_ = 1; // 连续路径 R_m 块内步长恒为 1（布局 B 末段连续；布局 A 走 tile 路径）

        inputGMX.SetGlobalBuffer((__gm__ T*)x, totalNum_);
        // x 的 fp32 视图：模式 2 槽区（槽行 32B 对齐，位于 x 缓冲头部）
        inputGMXAcc.SetGlobalBuffer((__gm__ float*)x,
            totalNum_ * static_cast<int64_t>(sizeof(T)) / static_cast<int64_t>(sizeof(float)));
        outputGMY.SetGlobalBuffer((__gm__ T*)y, outerTotal_);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, ubFactor_ * sizeof(T));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, ubFactor_ * sizeof(T));
        if constexpr (!IsSameType<T, float>::value) {
            pipe.InitBuffer(bufXf, ubFactor_ * sizeof(float));
        }
        pipe.InitBuffer(bufScalar, 64 * sizeof(float)); // 标量 exp 中转（64 对齐）
        if (rowPath_) {
            // 状态/中转缓冲按 ubFactor 分配（inner 可能远大于 UB，列分块用）
            pipe.InitBuffer(bufAccMax, ubFactor_ * sizeof(float));
            pipe.InitBuffer(bufAccSum, ubFactor_ * sizeof(float));
            pipe.InitBuffer(bufAccComp, ubFactor_ * sizeof(float));
            pipe.InitBuffer(bufTmpA, ubFactor_ * sizeof(float));
            pipe.InitBuffer(bufTmpB, ubFactor_ * sizeof(float));
            pipe.InitBuffer(bufReduce, 8 * sizeof(float)); // 行路径不用 Reduce，保持最小
        } else {
            pipe.InitBuffer(bufM, ubFactor_ * sizeof(float));  // 输出 M 收集（分块算 y）
            pipe.InitBuffer(bufS, ubFactor_ * sizeof(float));  // 输出 S+C 收集
            pipe.InitBuffer(bufTmpA, ubFactor_ * sizeof(float));
            // ReduceMax/ReduceSum 的 sharedTmpBuffer 按 count 存中间结果，需 ubFactor 级容量
            pipe.InitBuffer(bufReduce, ubFactor_ * sizeof(float));
        }
        if (multiCoreMode_ == 2) {
            slotRow_ = (outerTotal_ * 8 + SLOT_ROW_ALIGN - 1) / SLOT_ROW_ALIGN * SLOT_ROW_ALIGN; // 字节
            pipe.InitBuffer(bufWs, coreNum_ * slotRow_);
            pipe.InitBuffer(bufWsBackup, coreNum_ * slotRow_);
        }

        // 任务范围（模式 1 按输出/outerK 分核；模式 0/2 全范围）
        int64_t units = rowPath_ ? qTotal_ : outerTotal_;
        if (multiCoreMode_ == 1) {
            int64_t start = static_cast<int64_t>(GetBlockIdx()) * blockFactor_;
            int64_t len = units - start;
            if (len > blockFactor_) {
                len = blockFactor_;
            }
            if (len < 0) {
                len = 0;
            }
            unitStart_ = start;
            unitLen_ = len;
        } else {
            unitStart_ = 0;
            unitLen_ = units;
        }
    }

    __aicore__ inline void Process()
    {
        if (multiCoreMode_ == 2) {
            ProcessSlotMerge();
            return;
        }
        if (unitLen_ <= 0) {
            return;
        }
        if (rowPath_) {
            ProcessRowsRange(unitStart_, unitStart_ + unitLen_);
        } else {
            ProcessContinuousRange(unitStart_, unitStart_ + unitLen_);
        }
    }

private:
    // ---------- 地址计算 ----------
    // 连续路径：输出 o（K 段组合展开）+ 外层 R 组合 r（最后归约段坐标 0）→ 块起始地址
    __aicore__ inline int64_t BlockAddr(int64_t o, int64_t r) const
    {
        int64_t addr = 0;
        int64_t oRem = o;
        int64_t rRem = r;
        for (int64_t s = segCount_ - 1; s >= 0; s--) {
            int64_t len = segLen_[s];
            if (reduceMask_ & (1LL << s)) {
                if (s != rLast_) {
                    addr += (rRem % len) * stride_[s];
                    rRem /= len;
                }
            } else {
                addr += (oRem % len) * stride_[s];
                oRem /= len;
            }
        }
        return addr;
    }

    // 行路径：outerK（除 K_m 外的 K 段组合展开）→ 行区域起始地址
    __aicore__ inline int64_t RowAddr(int64_t outerK) const
    {
        int64_t addr = 0;
        int64_t oRem = outerK;
        for (int64_t s = segCount_ - 1; s >= 0; s--) {
            int64_t len = segLen_[s];
            if (reduceMask_ & (1LL << s)) {
                continue; // 归约段坐标从 0 起（整块行区域）
            }
            if (s != kLast_) {
                addr += (oRem % len) * stride_[s];
                oRem /= len;
            }
        }
        return addr;
    }

    // ---------- 连续路径 ----------
    __aicore__ inline void ProcessContinuousRange(int64_t oStart, int64_t oEnd)
    {
        LocalTensor<float> ubM = bufM.Get<float>();
        LocalTensor<float> ubS = bufS.Get<float>();
        for (int64_t oChunk = oStart; oChunk < oEnd; oChunk += ubFactor_) {
            int64_t oChunkEnd = oChunk + ubFactor_;
            if (oChunkEnd > oEnd) {
                oChunkEnd = oEnd;
            }
            int64_t count = oChunkEnd - oChunk;
            for (int64_t o = oChunk; o < oChunkEnd; o++) {
                float mVal = NEG_FLT_MAX;
                float sVal = 0.0f;
                float cVal = 0.0f;
                for (int64_t r = 0; r < rOuterTotal_; r++) {
                    int64_t base = BlockAddr(o, r);
                    for (int64_t off = 0; off < lenRm_; off += ubFactor_) {
                        int64_t n = lenRm_ - off;
                        if (n > ubFactor_) {
                            n = ubFactor_;
                        }
                        AccumulateBlock(base + off * rStride_, n, mVal, sVal, cVal);
                    }
                }
                ubM.SetValue(o - oChunk, mVal);
                ubS.SetValue(o - oChunk, sVal + cVal);
            }
            // 标量写 → 向量读：S_V 同步
            event_t ev0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(ev0);
            WaitFlag<HardEvent::S_V>(ev0);
            // y = M + ln(S+C)（向量化），转 T 写 y [oChunk, oChunkEnd)
            uint32_t un = static_cast<uint32_t>(count);
            LocalTensor<float> tmp = bufTmpA.Get<float>();
            Ln(tmp, ubS, un);
            Add(tmp, ubM, tmp, un);
            WriteY(oChunk, tmp, un);
        }
    }

    // UB fp32 [un] → 转 T → VECOUT 队列 → DataCopyPad 写 GM [offset, +un)
    __aicore__ inline void WriteY(int64_t offset, LocalTensor<float>& src, uint32_t un)
    {
        LocalTensor<T> yOut = outQueueY.AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            Muls(yOut, src, 1.0f, un);
        } else {
            Cast(yOut, src, RoundMode::CAST_RINT, un);
        }
        outQueueY.EnQue(yOut);
        LocalTensor<T> yRes = outQueueY.DeQue<T>();
        DataCopyExtParams p{1, static_cast<uint32_t>(un * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], yRes, p);
        outQueueY.FreeTensor(yRes);
    }

    // 归约连续块 [gmAddr, +n) 到状态 (M,S,C)：块内 ReduceMax/Exp/ReduceSum，
    // 运行 max 更新时缩放旧和，块和 Kahan 累加。仅布局 B（R_m 末段，连续）使用。
    __aicore__ inline void AccumulateBlock(int64_t gmAddr, int64_t n, float& M, float& S, float& C)
    {
        LocalTensor<T> x = inQueueX.AllocTensor<T>();
        DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(x, inputGMX[gmAddr], p, pad);
        inQueueX.EnQue(x);
        LocalTensor<T> xr = inQueueX.DeQue<T>();
        uint32_t un = static_cast<uint32_t>(n);
        LocalTensor<float> xf;
        if constexpr (IsSameType<T, float>::value) {
            xf = xr;
        } else {
            xf = bufXf.Get<float>();
            Cast(xf, xr, RoundMode::CAST_NONE, un);
        }
        LocalTensor<float> rbuf = bufReduce.Get<float>();
        ReduceMax(rbuf, xf, rbuf, un);
        float bm = rbuf.GetValue(0);
        if (bm > M) {
            float scale = ExpScalar(M - bm); // M=-FLT_MAX 首块时 exp(-inf)=0，旧和归零
            S = S * scale;
            C = C * scale;
            M = bm;
        }
        Adds(xf, xf, -M, un);
        Exp(xf, xf, un);
        ReduceSum(rbuf, xf, rbuf, un);
        float bs = rbuf.GetValue(0);
        inQueueX.FreeTensor(xr);
        // Kahan：S += bs
        float tK = bs - C;
        float newY = S + tK;
        C = (newY - S) - tK;
        S = newY;
    }

    // 标量 exp（UB 1 元素中转，S_V/V_S 双同步）
    __aicore__ inline float ExpScalar(float v)
    {
        LocalTensor<float> t = bufScalar.Get<float>();
        t.SetValue(0, v);
        event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(ev);
        WaitFlag<HardEvent::S_V>(ev);
        Exp(t, t, 1);
        event_t ev2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(ev2);
        WaitFlag<HardEvent::V_S>(ev2);
        return t.GetValue(0);
    }

    // ---------- 行路径（布局 A：K_m 在 R_m 右侧，inner>1）----------
    // 输出 o1（外层 K 段组合）→ y[o1*inner + o3]。归约 over (外层 R 组合 i0, R_m i2)。
    // 逐行读 [inner]（或列分块 [curCols]）直读进对齐 tensor 基址；行地址用 BlockAddr
    // 解码（o3=chunkOff 基址 + i2*inner R_m 跨距），正确处理 rOuterTotal>1 的外层 R 间隙。
    __aicore__ inline void ProcessRowsRange(int64_t kStart, int64_t kEnd)
    {
        LocalTensor<float> accM = bufAccMax.Get<float>();
        LocalTensor<float> accS = bufAccSum.Get<float>();
        LocalTensor<float> accC = bufAccComp.Get<float>();
        LocalTensor<float> tmpA = bufTmpA.Get<float>();
        LocalTensor<float> tmpB = bufTmpB.Get<float>();
        int64_t chunkCols = inner_ < ubFactor_ ? inner_ : ubFactor_;
        int64_t nChunks = (inner_ + chunkCols - 1) / chunkCols;
        for (int64_t k = kStart; k < kEnd; k++) {
            for (int64_t c = 0; c < nChunks; c++) {
                int64_t chunkOff = c * chunkCols;
                int64_t curCols = inner_ - chunkOff;
                if (curCols > chunkCols) {
                    curCols = chunkCols;
                }
                uint32_t un = static_cast<uint32_t>(curCols);
                Duplicate(accM, NEG_FLT_MAX, un);
                Duplicate(accS, 0.0f, un);
                Duplicate(accC, 0.0f, un);
                for (int64_t i0 = 0; i0 < rOuterTotal_; i0++) {
                    int64_t rowBase = BlockAddr(k * inner_ + chunkOff, i0); // o3=chunkOff, 外层 R=i0, R_m=0
                    for (int64_t i2 = 0; i2 < lenRm_; i2++) {
                        LocalTensor<T> x = inQueueX.AllocTensor<T>();
                        DataCopyExtParams p{1, static_cast<uint32_t>(curCols * sizeof(T)), 0, 0, 0};
                        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
                        DataCopyPad(x, inputGMX[rowBase + i2 * inner_], p, pad);
                        inQueueX.EnQue(x);
                        LocalTensor<T> xr = inQueueX.DeQue<T>();
                        LocalTensor<float> xf;
                        if constexpr (IsSameType<T, float>::value) {
                            xf = xr;
                        } else {
                            xf = bufXf.Get<float>();
                            Cast(xf, xr, RoundMode::CAST_NONE, un);
                        }
                        AccumulateRow(accM, accS, accC, tmpA, tmpB, xf, un);
                        inQueueX.FreeTensor(xr);
                    }
                }
                // y[k*inner+chunkOff, +curCols) = accM + ln(accS + accC)
                Add(tmpA, accS, accC, un);
                Ln(tmpA, tmpA, un);
                Add(tmpA, accM, tmpA, un);
                WriteY(k * inner_ + chunkOff, tmpA, un);
            }
        }
    }

    // 行 [row, +inner) 向量合并到状态向量：newM = max(accM, row)，
    // 旧和缩放 exp(accM-newM)，exp(row-newM) 向量 Kahan 累加
    __aicore__ inline void AccumulateRow(LocalTensor<float>& accM, LocalTensor<float>& accS,
        LocalTensor<float>& accC, LocalTensor<float>& tmpA, LocalTensor<float>& tmpB,
        LocalTensor<float> row, uint32_t un)
    {
        Max(tmpA, accM, row, un);                 // tmpA = newM
        Sub(tmpB, accM, tmpA, un);
        Exp(tmpB, tmpB, un);                      // tmpB = exp(accM - newM) 缩放因子
        Mul(accS, accS, tmpB, un);                // 旧和缩放
        Mul(accC, accC, tmpB, un);
        Max(accM, accM, row, un);                 // accM = newM（in-place）
        Sub(tmpB, row, accM, un);
        Exp(tmpB, tmpB, un);                      // tmpB = exp(row - newM)
        Sub(tmpA, tmpB, accC, un);                // tmpA = tK = expRow - accC
        Muls(tmpB, accS, 1.0f, un);               // tmpB = 旧 accS
        Add(accS, accS, tmpA, un);                // accS = newS
        Sub(accC, accS, tmpB, un);                // newS - oldS
        Sub(accC, accC, tmpA, un);                // accC = (newS-oldS) - tK
    }

    // ---------- 模式 2：reduce 分片槽合并 ----------
    __aicore__ inline void ProcessSlotMerge()
    {
        int64_t coreId = static_cast<int64_t>(GetBlockIdx());
        int64_t rStart = coreId * blockFactor_;
        int64_t rLen = rOuterTotal_ - rStart;
        if (rLen > blockFactor_) {
            rLen = blockFactor_;
        }
        if (rLen < 0) {
            rLen = 0;
        }
        if (coreId == 0) {
            // 读输入前备份槽区（x 头部）原始数据，合并后写回（二次执行安全）
            BackupSlots();
        }
        // 各核归约自己的 r 片，partial (M, S+C) 收集到 UB 行缓冲
        LocalTensor<float> ubWs = bufWs.Get<float>();
        for (int64_t o = 0; o < outerTotal_; o++) {
            float mVal = NEG_FLT_MAX;
            float sVal = 0.0f;
            float cVal = 0.0f;
            for (int64_t r = rStart; r < rStart + rLen; r++) {
                int64_t base = BlockAddr(o, r);
                for (int64_t off = 0; off < lenRm_; off += ubFactor_) {
                    int64_t n = lenRm_ - off;
                    if (n > ubFactor_) {
                        n = ubFactor_;
                    }
                    AccumulateBlock(base + off * rStride_, n, mVal, sVal, cVal);
                }
            }
            ubWs.SetValue(o * 2, mVal);
            ubWs.SetValue(o * 2 + 1, sVal + cVal);
        }
        SyncAll(); // 等所有核读完输入，再写槽（槽区覆盖 x 头部）
        event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(ev);
        WaitFlag<HardEvent::S_MTE3>(ev);
        DataCopyExtParams p{1, static_cast<uint32_t>(outerTotal_ * 8), 0, 0, 0};
        DataCopyPad(inputGMXAcc[coreId * (slotRow_ / 4)], ubWs, p);
        SyncAll(); // 等写槽完成
        if (coreId == 0) {
            MergeSlotsAndWrite();
        }
    }

    // 核 0：MTE2 读回所有槽，逐输出合并（M = max_c M_c，S = Σ v_c*exp(M_c-M)
    // Kahan），y = M + ln(S) 批量写，最后恢复槽区原始输入
    __aicore__ inline void MergeSlotsAndWrite()
    {
        LocalTensor<float> ubWs = bufWs.Get<float>();
        DataCopyExtParams p{1, static_cast<uint32_t>(coreNum_ * slotRow_), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(ubWs, inputGMXAcc[0], p, pad);
        event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(ev);
        WaitFlag<HardEvent::MTE2_S>(ev);

        int64_t slotRowFloat = slotRow_ / 4;
        LocalTensor<float> ubM = bufM.Get<float>();
        LocalTensor<float> ubS = bufS.Get<float>();
        for (int64_t oChunk = 0; oChunk < outerTotal_; oChunk += ubFactor_) {
            int64_t oChunkEnd = oChunk + ubFactor_;
            if (oChunkEnd > outerTotal_) {
                oChunkEnd = outerTotal_;
            }
            int64_t count = oChunkEnd - oChunk;
            for (int64_t o = oChunk; o < oChunkEnd; o++) {
                float mVal = NEG_FLT_MAX;
                for (int64_t c = 0; c < coreNum_; c++) {
                    float m = ubWs.GetValue(c * slotRowFloat + o * 2);
                    if (m > mVal) {
                        mVal = m;
                    }
                }
                float sVal = 0.0f;
                float cVal = 0.0f;
                for (int64_t c = 0; c < coreNum_; c++) {
                    float m = ubWs.GetValue(c * slotRowFloat + o * 2);
                    float v = ubWs.GetValue(c * slotRowFloat + o * 2 + 1);
                    float contrib = v * ExpScalar(m - mVal); // 空片 M=-FLT_MAX 时贡献 0
                    float tK = contrib - cVal;
                    float newY = sVal + tK;
                    cVal = (newY - sVal) - tK;
                    sVal = newY;
                }
                ubM.SetValue(o - oChunk, mVal);
                ubS.SetValue(o - oChunk, sVal);
            }
            // 标量写 → 向量读：S_V 同步
            event_t ev0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(ev0);
            WaitFlag<HardEvent::S_V>(ev0);
            uint32_t un = static_cast<uint32_t>(count);
            LocalTensor<float> tmp = bufTmpA.Get<float>();
            Ln(tmp, ubS, un);
            Add(tmp, ubM, tmp, un);
            WriteY(oChunk, tmp, un);
        }
        // 恢复槽区原始输入（供同 executor 二次执行）
        LocalTensor<float> ubBackup = bufWsBackup.Get<float>();
        event_t ev4 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(ev4);
        WaitFlag<HardEvent::S_MTE3>(ev4);
        DataCopyPad(inputGMXAcc[0], ubBackup, p);
        event_t ev5 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
        SetFlag<HardEvent::MTE3_S>(ev5);
        WaitFlag<HardEvent::MTE3_S>(ev5);
    }

    // 核 0 读输入前备份槽区（x 缓冲前 coreNum_*slotRow_ 字节）原始输入
    __aicore__ inline void BackupSlots()
    {
        LocalTensor<float> ubBackup = bufWsBackup.Get<float>();
        DataCopyExtParams p{1, static_cast<uint32_t>(coreNum_ * slotRow_), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(ubBackup, inputGMXAcc[0], p, pad);
        event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(ev);
        WaitFlag<HardEvent::MTE2_S>(ev);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<TPosition::VECCALC> bufXf;
    TBuf<TPosition::VECCALC> bufReduce;
    TBuf<TPosition::VECCALC> bufScalar;
    TBuf<TPosition::VECCALC> bufM;
    TBuf<TPosition::VECCALC> bufS;
    TBuf<TPosition::VECCALC> bufAccMax;
    TBuf<TPosition::VECCALC> bufAccSum;
    TBuf<TPosition::VECCALC> bufAccComp;
    TBuf<TPosition::VECCALC> bufTmpA;
    TBuf<TPosition::VECCALC> bufTmpB;
    TBuf<TPosition::VECCALC> bufWs;
    TBuf<TPosition::VECCALC> bufWsBackup;

    GlobalTensor<T> inputGMX;
    GlobalTensor<float> inputGMXAcc; // x 的 fp32 视图（模式 2 槽区）
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 0;
    int64_t ubFactor_ = 0;
    int64_t outerTotal_ = 0;
    int64_t reduceTotal_ = 0;
    int64_t coreNum_ = 1;
    int64_t multiCoreMode_ = 0;
    int64_t inner_ = 1;
    int64_t lenRm_ = 1;
    int64_t qTotal_ = 1;
    int64_t rOuterTotal_ = 1;
    int64_t layoutB_ = 1;
    int64_t segCount_ = 0;
    int64_t reduceMask_ = 0;
    int64_t segLen_[8] = {0};
    int64_t stride_[8] = {0};
    int64_t rLast_ = -1;
    int64_t kLast_ = -1;
    int64_t slotRow_ = 0;
    bool rowPath_ = false;
    int64_t rStride_ = 1;        // 连续路径 R_m 块内元素步长（布局 A=inner，布局 B=1）
    int64_t unitStart_ = 0;
    int64_t unitLen_ = 0;
};

} // namespace NsReduceLogSumExp
#endif // REDUCELOGSUMEXP_H
