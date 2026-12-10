/*!
 * \file big_int_shift.h
 * \brief BigIntShift 算子 kernel 类定义
 *
 * 批量跨字逻辑移位：每行是一个 32*L 位无符号整数（低字在前）。
 * 整批共享 shift 和 direction，各行独立，不允许比特跨行传递。
 */

#ifndef BIGINTSHIFT_H
#define BIGINTSHIFT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "big_int_shift_tiling_data.h"
#include "big_int_shift_tiling_key.h"

namespace NsBigIntShift {

using namespace AscendC;

constexpr uint32_t ELEMS_PER_BLK = 8; // uint32: 32B / 4B = 8

template <typename DT>
class BigIntShift {
public:
    __aicore__ inline BigIntShift(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const BigIntShiftTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessZeroRow();
    __aicore__ inline void ProcessCopy();
    __aicore__ inline void ProcessShift();

    TPipe pipe;
    TBuf<QuePosition::VECCALC> loadBuf;
    TBuf<QuePosition::VECCALC> yBuf;

    GlobalTensor<DT> inputGMX;
    GlobalTensor<DT> outputGMY;

    const BigIntShiftTilingData* td_ = nullptr;
    int64_t coreId_ = 0;
    int64_t blockLength_ = 0;
};

template <typename DT>
__aicore__ inline void BigIntShift<DT>::Init(GM_ADDR x, GM_ADDR y, const BigIntShiftTilingData* tilingData)
{
    td_ = tilingData;
    coreId_ = GetBlockIdx();
    inputGMX.SetGlobalBuffer((__gm__ DT*)x);
    outputGMY.SetGlobalBuffer((__gm__ DT*)y);

    int64_t totalNum = td_->totalNum;
    int64_t blockFactor = td_->blockFactor;
    int64_t start = coreId_ * blockFactor;
    if (start >= totalNum) {
        blockLength_ = 0;
    } else {
        int64_t end = start + blockFactor;
        if (end > totalNum) end = totalNum;
        blockLength_ = end - start;
    }

    int64_t ubFactor = td_->ubFactor;
    // zeroRow==1（shift>=width）时走 ProcessZeroRow，不做偏移加载；
    // 此时 s32 可能极大（shift 可达 2^31-1），不能按 s32 分配 loadBuf，否则 UB 溢出。
    // zeroRow==0 时 shift<width=32*L，故 s32<L，loadElems 有界。
    int64_t s32eff = (td_->zeroRow == 1) ? 0 : td_->s32;
    int64_t loadElems = ubFactor + s32eff + 2;
    int64_t loadAlign = (loadElems + ELEMS_PER_BLK - 1) / ELEMS_PER_BLK * ELEMS_PER_BLK;
    int64_t yAlign = (ubFactor + ELEMS_PER_BLK - 1) / ELEMS_PER_BLK * ELEMS_PER_BLK;

    pipe.InitBuffer(loadBuf, loadAlign * sizeof(DT));
    pipe.InitBuffer(yBuf, yAlign * sizeof(DT));
}

template <typename DT>
__aicore__ inline void BigIntShift<DT>::ProcessZeroRow()
{
    if (blockLength_ <= 0) return;
    int64_t offset = coreId_ * td_->blockFactor;
    int64_t remaining = blockLength_;
    int64_t progress = 0;
    while (remaining > 0) {
        int64_t cur = remaining > td_->ubFactor ? td_->ubFactor : remaining;
        LocalTensor<DT> yLocal = yBuf.Get<DT>();
        int64_t alignCur = (cur + ELEMS_PER_BLK - 1) / ELEMS_PER_BLK * ELEMS_PER_BLK;
        Duplicate(yLocal, static_cast<DT>(0), static_cast<int32_t>(alignCur));
        PipeBarrier<PIPE_ALL>();
        if (cur % ELEMS_PER_BLK == 0) {
            DataCopy(outputGMY[offset + progress * td_->ubFactor], yLocal, static_cast<uint32_t>(cur));
        } else {
            DataCopyExtParams copyOut{1, static_cast<uint32_t>(cur * sizeof(DT)), 0, 0, 0};
            DataCopyPad(outputGMY[offset + progress * td_->ubFactor], yLocal, copyOut);
        }
        PipeBarrier<PIPE_ALL>();
        remaining -= cur;
        progress++;
    }
}

template <typename DT>
__aicore__ inline void BigIntShift<DT>::ProcessCopy()
{
    if (blockLength_ <= 0) return;
    int64_t offset = coreId_ * td_->blockFactor;
    int64_t remaining = blockLength_;
    int64_t progress = 0;
    while (remaining > 0) {
        int64_t cur = remaining > td_->ubFactor ? td_->ubFactor : remaining;
        LocalTensor<DT> loadLocal = loadBuf.Get<DT>();
        if (cur % ELEMS_PER_BLK == 0) {
            DataCopy(loadLocal, inputGMX[offset + progress * td_->ubFactor], static_cast<uint32_t>(cur));
        } else {
            DataCopyExtParams copyIn{1, static_cast<uint32_t>(cur * sizeof(DT)), 0, 0, 0};
            DataCopyPadExtParams<DT> padIn{true, 0, static_cast<uint8_t>((ELEMS_PER_BLK - cur % ELEMS_PER_BLK) % ELEMS_PER_BLK), static_cast<DT>(0)};
            DataCopyPad(loadLocal, inputGMX[offset + progress * td_->ubFactor], copyIn, padIn);
        }
        PipeBarrier<PIPE_ALL>();
        LocalTensor<DT> yLocal = yBuf.Get<DT>();
        for (int64_t i = 0; i < cur; i++) {
            yLocal.SetValue(static_cast<int32_t>(i), loadLocal.GetValue(static_cast<uint32_t>(i)));
        }
        PipeBarrier<PIPE_ALL>();
        if (cur % ELEMS_PER_BLK == 0) {
            DataCopy(outputGMY[offset + progress * td_->ubFactor], yLocal, static_cast<uint32_t>(cur));
        } else {
            DataCopyExtParams copyOut{1, static_cast<uint32_t>(cur * sizeof(DT)), 0, 0, 0};
            DataCopyPad(outputGMY[offset + progress * td_->ubFactor], yLocal, copyOut);
        }
        PipeBarrier<PIPE_ALL>();
        remaining -= cur;
        progress++;
    }
}

template <typename DT>
__aicore__ inline void BigIntShift<DT>::ProcessShift()
{
    if (blockLength_ <= 0) return;

    const BigIntShiftTilingData* td = td_;
    int64_t L = td->wordLen;
    int64_t s32 = td->s32;
    int64_t sb = td->sb;
    int64_t dir = td->direction;
    int64_t total = td->totalNum;
    int64_t ubFactor = td->ubFactor;
    int64_t blockFactor = td->blockFactor;
    int64_t offset = coreId_ * blockFactor;
    int64_t remaining = blockLength_;
    int64_t progress = 0;

    while (remaining > 0) {
        int64_t cur = remaining > ubFactor ? ubFactor : remaining;
        int64_t tileSize = cur;
        int64_t t0 = offset + progress * ubFactor;

        int64_t gmStart, loadCount, aBase, bBase;
        if (dir == 0) {
            gmStart = t0 - s32 - 1;
            loadCount = tileSize + 1 + s32;
            aBase = 1;
            bBase = 0;
        } else {
            gmStart = t0 + s32;
            loadCount = tileSize + 1;
            aBase = 0;
            bBase = 1;
        }

        int64_t actualGmStart = gmStart < 0 ? 0 : gmStart;
        int64_t prefixZeros = (gmStart < 0) ? (-gmStart) : 0;
        int64_t suffixZeros = (gmStart + loadCount > total) ? (gmStart + loadCount - total) : 0;
        int64_t actualLoad = loadCount - prefixZeros - suffixZeros;
        if (actualLoad < 0) actualLoad = 0;

        int64_t adjABase = aBase - prefixZeros;
        int64_t adjBBase = bBase - prefixZeros;
        int64_t loadEnd = actualLoad;

        LocalTensor<DT> loadLocal = loadBuf.Get<DT>();
        if (actualLoad > 0) {
            if (actualLoad % ELEMS_PER_BLK == 0) {
                DataCopy(loadLocal, inputGMX[actualGmStart], static_cast<uint32_t>(actualLoad));
            } else {
                uint8_t rightPad = static_cast<uint8_t>((ELEMS_PER_BLK - actualLoad % ELEMS_PER_BLK) % ELEMS_PER_BLK);
                DataCopyExtParams copyIn{1, static_cast<uint32_t>(actualLoad * sizeof(DT)), 0, 0, 0};
                DataCopyPadExtParams<DT> padIn{rightPad > 0, 0, rightPad, static_cast<DT>(0)};
                DataCopyPad(loadLocal, inputGMX[actualGmStart], copyIn, padIn);
            }
        }
        PipeBarrier<PIPE_ALL>();

        LocalTensor<DT> yLocal = yBuf.Get<DT>();

        if (sb == 0) {
            for (int64_t j = 0; j < tileSize; j++) {
                int64_t aIdx = j + adjABase;
                DT val = 0;
                bool aOk = aIdx >= 0 && aIdx < loadEnd;
                if (dir == 0) aOk = aOk && (j % L) >= s32;
                else aOk = aOk && (j % L) < (L - s32);
                if (aOk) val = loadLocal.GetValue(static_cast<uint32_t>(aIdx));
                yLocal.SetValue(static_cast<int32_t>(j), val);
            }
        } else {
            int64_t rsb = 32 - sb;
            for (int64_t j = 0; j < tileSize; j++) {
                int64_t aIdx = j + adjABase;
                int64_t bIdx = j + adjBBase;
                DT aVal = 0, bVal = 0;
                bool aOk = aIdx >= 0 && aIdx < loadEnd;
                bool bOk = bIdx >= 0 && bIdx < loadEnd;
                if (dir == 0) {
                    aOk = aOk && (j % L) >= s32;
                    bOk = bOk && (j % L) >= (s32 + 1);
                } else {
                    aOk = aOk && (j % L) < (L - s32);
                    bOk = bOk && (j % L) < (L - s32 - 1);
                }
                if (aOk) aVal = loadLocal.GetValue(static_cast<uint32_t>(aIdx));
                if (bOk) bVal = loadLocal.GetValue(static_cast<uint32_t>(bIdx));
                uint32_t res;
                if (dir == 0) res = (static_cast<uint32_t>(aVal) << sb) | (static_cast<uint32_t>(bVal) >> rsb);
                else res = (static_cast<uint32_t>(aVal) >> sb) | (static_cast<uint32_t>(bVal) << rsb);
                yLocal.SetValue(static_cast<int32_t>(j), static_cast<DT>(res));
            }
        }

        PipeBarrier<PIPE_ALL>();

        if (tileSize % ELEMS_PER_BLK == 0) {
            DataCopy(outputGMY[t0], yLocal, static_cast<uint32_t>(tileSize));
        } else {
            DataCopyExtParams copyOut{1, static_cast<uint32_t>(tileSize * sizeof(DT)), 0, 0, 0};
            DataCopyPad(outputGMY[t0], yLocal, copyOut);
        }
        PipeBarrier<PIPE_ALL>();

        remaining -= cur;
        progress++;
    }
}

template <typename DT>
__aicore__ inline void BigIntShift<DT>::Process()
{
    if (td_->zeroRow == 1) ProcessZeroRow();
    else if (td_->shift == 0) ProcessCopy();
    else ProcessShift();
}

} // namespace NsBigIntShift
#endif // BIGINTSHIFT_H
