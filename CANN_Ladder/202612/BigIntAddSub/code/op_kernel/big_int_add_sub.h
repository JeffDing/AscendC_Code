/*!
 * \file big_int_add_sub.h
 * \brief BigIntAddSub 算子 kernel 类定义
 *
 * 语义（参考 samples/reference.py）：
 *   输入 a, b 为 [B, L] uint32，每行按 little-endian 表示一个 32*L 位有符号整数
 *   （补码，低字在前）。mode="add" 时计算 lhs+rhs，mode="sub" 时计算 lhs-rhs。
 *   输出为 [B, L+1] uint32：把两个输入各自符号扩展一个字（L+1 字）后做无符号
 *   加法（sub 则对被减数取补码 + carry_in=1），逐字进位链得到有符号结果的
 *   L+1 字补码表示。
 *
 * 每行独立：进位在行内从低字向高字传递，行首 carry_in 由 mode 决定
 * （add=0, sub=1），不跨行。
 */

#ifndef BIGINTADDSUB_H
#define BIGINTADDSUB_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "big_int_add_sub_tiling_data.h"
#include "big_int_add_sub_tiling_key.h"

namespace NsBigIntAddSub {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t ELEMS_PER_BLK = 8;  // uint32: 32B / 4B = 8

template <typename DT>
class BigIntAddSub {
public:
    __aicore__ inline BigIntAddSub(){};

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR result,
                                const BigIntAddSubTilingData* tilingData);
    __aicore__ inline void Process();

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> aBuf;
    TBuf<QuePosition::VECCALC> bBuf;
    TBuf<QuePosition::VECCALC> outBuf;

    GlobalTensor<DT> inputGMA;
    GlobalTensor<DT> inputGMB;
    GlobalTensor<DT> outputGM;

    const BigIntAddSubTilingData* td_ = nullptr;
    int64_t coreId_ = 0;
    int64_t blockLength_ = 0;
};

template <typename DT>
__aicore__ inline void BigIntAddSub<DT>::Init(GM_ADDR a, GM_ADDR b, GM_ADDR result,
                                              const BigIntAddSubTilingData* tilingData)
{
    td_ = tilingData;
    coreId_ = GetBlockIdx();
    inputGMA.SetGlobalBuffer((__gm__ DT*)a);
    inputGMB.SetGlobalBuffer((__gm__ DT*)b);
    outputGM.SetGlobalBuffer((__gm__ DT*)result);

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

    int64_t L = td_->wordLen;
    int64_t ubFactor = td_->ubFactor;
    int64_t R = ubFactor / L;                // 每 tile 的行数（ubFactor 是 L 的倍数）
    int64_t outElems = R * (L + 1);          // 满 tile 的输出元素数

    int64_t aAlign = (ubFactor + ELEMS_PER_BLK - 1) / ELEMS_PER_BLK * ELEMS_PER_BLK;
    int64_t bAlign = (ubFactor + ELEMS_PER_BLK - 1) / ELEMS_PER_BLK * ELEMS_PER_BLK;
    int64_t outAlign = (outElems + ELEMS_PER_BLK - 1) / ELEMS_PER_BLK * ELEMS_PER_BLK;

    pipe.InitBuffer(aBuf, aAlign * sizeof(DT));
    pipe.InitBuffer(bBuf, bAlign * sizeof(DT));
    pipe.InitBuffer(outBuf, outAlign * sizeof(DT));
}

template <typename DT>
__aicore__ inline void BigIntAddSub<DT>::Process()
{
    if (blockLength_ <= 0) return;

    // 平台输入固定 uint32（op_def 只允许 DT_UINT32），走大整数路径；
    // 非 uint32 分支（half）不会被 tiling 选中，用 if constexpr 保证模板可解析。
    if constexpr (std::is_same_v<DT, uint32_t>) {
        const int64_t L = td_->wordLen;
        const int64_t outL = L + 1;
        const int64_t mode = td_->mode;       // 0=add, 1=sub
        const int64_t ubFactor = td_->ubFactor;
        const int64_t blockFactor = td_->blockFactor;
        const int64_t totalNum = td_->totalNum;
        const uint32_t carryIn = (mode == 1) ? 1u : 0u;

        const int64_t coreStart = coreId_ * blockFactor;   // 本核输入起始元素偏移
        int64_t consumed = 0;                              // 本核已处理输入元素数

        while (consumed < blockLength_) {
            int64_t remaining = blockLength_ - consumed;
            int64_t cur = (remaining > ubFactor) ? ubFactor : remaining;  // 本 tile 输入元素数
            int64_t R = cur / L;                                           // 本 tile 行数
            int64_t outElems = R * outL;                                   // 本 tile 输出元素数

            int64_t inOff = coreStart + consumed;
            int64_t rowStart = inOff / L;          // 本 tile 起始行（inOff 是 L 的倍数）
            int64_t outOff = rowStart * outL;      // 本 tile 输出起始元素偏移

            // ---- 加载 a / b 到 UB ----
            LocalTensor<DT> aLocal = aBuf.Get<DT>();
            LocalTensor<DT> bLocal = bBuf.Get<DT>();
            if (cur % ELEMS_PER_BLK == 0) {
                DataCopy(aLocal, inputGMA[inOff], static_cast<uint32_t>(cur));
                DataCopy(bLocal, inputGMB[inOff], static_cast<uint32_t>(cur));
            } else {
                uint8_t rightPad = static_cast<uint8_t>((ELEMS_PER_BLK - cur % ELEMS_PER_BLK) % ELEMS_PER_BLK);
                DataCopyExtParams copyIn{1, static_cast<uint32_t>(cur * sizeof(DT)), 0, 0, 0};
                DataCopyPadExtParams<DT> padIn{rightPad > 0, 0, rightPad, static_cast<DT>(0)};
                DataCopyPad(aLocal, inputGMA[inOff], copyIn, padIn);
                DataCopyPad(bLocal, inputGMB[inOff], copyIn, padIn);
            }
            PipeBarrier<PIPE_ALL>();

            // ---- 逐行进位计算 ----
            // 进位检测纯 uint32（t<av 或 sum<t），避免 uint64 与 narrowing cast。
            LocalTensor<DT> outLocal = outBuf.Get<DT>();
            for (int64_t r = 0; r < R; r++) {
                int64_t aRowBase = r * L;
                int64_t outRowBase = r * outL;

                uint32_t aLast = aLocal.GetValue(static_cast<uint32_t>(aRowBase + L - 1));
                uint32_t bLast = bLocal.GetValue(static_cast<uint32_t>(aRowBase + L - 1));
                uint32_t signA = (aLast >> 31) ? 0xFFFFFFFFu : 0u;
                uint32_t signB = (bLast >> 31) ? 0xFFFFFFFFu : 0u;

                uint32_t carry = carryIn;
                for (int64_t j = 0; j < L; j++) {
                    uint32_t av = aLocal.GetValue(static_cast<uint32_t>(aRowBase + j));
                    uint32_t bv;
                    if (mode == 0) {
                        bv = bLocal.GetValue(static_cast<uint32_t>(aRowBase + j));
                    } else {
                        bv = ~bLocal.GetValue(static_cast<uint32_t>(aRowBase + j));
                    }
                    uint32_t t = av + bv;
                    uint32_t sum = t + carry;
                    carry = ((t < av) || (sum < t)) ? 1u : 0u;
                    outLocal.SetValue(static_cast<int32_t>(outRowBase + j), static_cast<DT>(sum));
                }

                // 符号扩展字：a 的符号字 + b 的符号字（sub 取反）+ 进位（丢弃最终进位）
                uint32_t bvTop = (mode == 0) ? signB : (~signB);
                uint32_t tTop = signA + bvTop;
                uint32_t sumTop = tTop + carry;
                outLocal.SetValue(static_cast<int32_t>(outRowBase + L), static_cast<DT>(sumTop));
            }
            PipeBarrier<PIPE_ALL>();

            // ---- 写回输出 ----
            if (outElems % ELEMS_PER_BLK == 0) {
                DataCopy(outputGM[outOff], outLocal, static_cast<uint32_t>(outElems));
            } else {
                DataCopyExtParams copyOut{1, static_cast<uint32_t>(outElems * sizeof(DT)), 0, 0, 0};
                DataCopyPad(outputGM[outOff], outLocal, copyOut);
            }
            PipeBarrier<PIPE_ALL>();

            consumed += cur;
        }
    }
}

}  // namespace NsBigIntAddSub

#endif  // BIGINTADDSUB_H