/*!
 * \file gf2k_mul_square.h
 * \brief Gf2kMulSquare 算子 kernel 类定义
 */

#ifndef GF2KMULSQUARE_H
#define GF2KMULSQUARE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gf2k_mul_square_tiling_data.h"
#include "gf2k_mul_square_tiling_key.h"

namespace NsGf2kMulSquare {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Gf2kMulSquare {
public:
    __aicore__ inline Gf2kMulSquare(){};

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, const Gf2kMulSquareTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    // 本算子数据语义为逐字节（uint8），GM 访问固定按 uint8_t 解释，与模板参数 T 解耦
    // （T 为 half 时 static_cast<uint16_t> 属于浮点到整数的转换，aicore 编译器禁止）
    GlobalTensor<uint8_t> inputGMX;
    GlobalTensor<uint8_t> inputGMB;
    GlobalTensor<uint8_t> outputGMY;

    // 输入/输出经 UB 中转：Compute 从 inputUB 读、写 outputUB，CopyOut 以 MTE3 DataCopy 统一写回 GM。
    // 不能逐字节 SetValue 直写 GM——多核场景下 scalar store 可能停留在 L2 导致主机侧读不到
    // （表现为偶发部分行输出为 0，同一用例多次运行失败行各不相同）。
    TPipe pipe;
    LocalTensor<uint8_t> inputUB;
    LocalTensor<uint8_t> inputBUB;
    LocalTensor<uint8_t> outputUB;
    TBuf<QuePosition::VECCALC> ubBufIn;
    TBuf<QuePosition::VECCALC> ubBufOut;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 0;
    int64_t blockOffset_ = 0;
    int64_t k128_ = 0;
    int64_t square_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void Gf2kMulSquare<T>::Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, const Gf2kMulSquareTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    totalNum_ = tilingData->totalNum;
    blockFactor_ = tilingData->blockFactor;
    // ubFactor 编码：低 62 位 = chunk，bit62 = k128 标志，bit63 = square 标志
    int64_t ubFactor = tilingData->ubFactor;
    k128_ = (ubFactor >> 62) & 1;
    square_ = (ubFactor >> 63) & 1;
    ubLength_ = ubFactor & ((1LL << 62) - 1);
    if (ubLength_ < 1) {
        ubLength_ = 1;
    }
    blockLength_ = ubLength_;

    // 每行的字节数：k=8 时为 1，k=128 时为 16
    int64_t rowBytes = (k128_ != 0) ? 16 : 1;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a), totalNum_ * rowBytes);
    inputGMB.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b), totalNum_ * rowBytes);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(c), totalNum_ * rowBytes);

    // UB 容量按每轮处理的字节数申请：需容纳 a、b 两份输入，单块 32B 对齐
    // square 模式下 b 无需从 GM 读入（直接用 a），但为简化仍按双份申请
    int64_t bytesPerRound = blockLength_ * rowBytes;
    int64_t alignedBytes = ((bytesPerRound + 31) / 32) * 32;
    if (alignedBytes < 32) {
        alignedBytes = 32;
    }
    pipe.InitBuffer(ubBufIn, alignedBytes * 2);
    pipe.InitBuffer(ubBufOut, alignedBytes);
    inputUB = ubBufIn.Get<uint8_t>();
    inputBUB = inputUB[alignedBytes];
    outputUB = ubBufOut.Get<uint8_t>();
}

template <typename T>
__aicore__ inline void Gf2kMulSquare<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    // 将本核负责的行数据以单 block DataCopyPad 连续搬入 inputUB。
    // 单 block 连续搬运是 DataCopyPad 在仿真器与真机上都可靠的用法（多 block 仿真器只搬第一块）。
    int64_t rowBytes = (k128_ != 0) ? 16 : 1;
    int64_t bytes = currentNum * rowBytes;
    if (bytes <= 0) {
        return;
    }
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(bytes);
    params.srcStride = 0;
    params.dstStride = 0;
    params.rsv = 0;
    DataCopyPadExtParams<uint8_t> padParams{false, 0, 0, 0};
    DataCopyPad(inputUB, inputGMX[blockOffset_ * rowBytes], params, padParams);
    // square 模式下 b 不参与运算，跳过其搬运
    if (square_ == 0) {
        DataCopyPad(inputBUB, inputGMB[blockOffset_ * rowBytes], params, padParams);
    }
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
}

template <typename T>
__aicore__ inline void Gf2kMulSquare<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
    int64_t rowBytes = (k128_ != 0) ? 16 : 1;

    if (k128_ == 0) {
        // k=8：不可约多项式 x^8+x^4+x^3+x+1（0x11B），carryless 结果 15 位
        for (int64_t i = 0; i < currentNum; i++) {
            int64_t base = i * rowBytes;
            uint16_t ua = static_cast<uint16_t>(inputUB.GetValue(base));
            uint16_t ub = (square_ != 0) ? ua : static_cast<uint16_t>(inputBUB.GetValue(base));
            uint16_t z = 0;
            for (int32_t s = 0; s < 8; s++) {
                if ((ub >> s) & 1) {
                    z ^= static_cast<uint16_t>(ua << s);
                }
            }
            // 从高位到低位约减
            for (int32_t bit = 15; bit >= 8; bit--) {
                if ((z >> bit) & 1) {
                    z ^= static_cast<uint16_t>(0x11B << (bit - 8));
                }
            }
            outputUB.SetValue(base, static_cast<uint8_t>(z & 0xFF));
        }
    } else {
        // k=128：不可约多项式 x^128+x^7+x^2+x+1（低字节 0x87），128 位拆为 4 个 32 位子平面
        for (int64_t i = 0; i < currentNum; i++) {
            int64_t base = i * rowBytes;
            uint32_t ua[4] = {0, 0, 0, 0};
            uint32_t ub[4] = {0, 0, 0, 0};
            for (int32_t j = 0; j < 4; j++) {
                uint32_t lo = 0;
                uint32_t lb = 0;
                for (int32_t t = 0; t < 4; t++) {
                    lo |= static_cast<uint32_t>(inputUB.GetValue(base + j * 4 + t)) << (8 * t);
                    if (square_ == 0) {
                        lb |= static_cast<uint32_t>(inputBUB.GetValue(base + j * 4 + t)) << (8 * t);
                    }
                }
                ua[j] = lo;
                ub[j] = (square_ != 0) ? lo : lb;
            }

            // carryless 128x128 -> 256
            uint32_t z[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int32_t s = 0; s < 128; s++) {
                int32_t sa = s / 32;
                int32_t sb = s % 32;
                if ((ub[sa] >> sb) & 1) {
                    for (int32_t j = 0; j < 4; j++) {
                        int32_t idx = j + sa;
                        uint32_t shifted = (sb == 0) ? ua[j] : (ua[j] << sb);
                        z[idx] ^= shifted;
                        if (sb != 0 && idx + 1 < 8) {
                            z[idx + 1] ^= (ua[j] >> (32 - sb));
                        }
                    }
                }
            }

            // 从高位到低位约减，2^m 与 0x87<<cb 两部分分别异或
            for (int32_t s = 127; s >= 0; s--) {
                int32_t m = 128 + s;
                int32_t ma = m / 32;
                int32_t mb = m % 32;
                if ((z[ma] >> mb) & 1) {
                    z[ma] ^= (1u << mb);
                    for (int32_t t = 0; t < 8; t++) {
                        if ((0x87 >> t) & 1) {
                            int32_t p = s + t;
                            int32_t pa = p / 32;
                            int32_t pb = p % 32;
                            z[pa] ^= (1u << pb);
                        }
                    }
                }
            }

            for (int32_t j = 0; j < 4; j++) {
                outputUB.SetValue(base + j * 4 + 0, static_cast<uint8_t>(z[j] & 0xFF));
                outputUB.SetValue(base + j * 4 + 1, static_cast<uint8_t>((z[j] >> 8) & 0xFF));
                outputUB.SetValue(base + j * 4 + 2, static_cast<uint8_t>((z[j] >> 16) & 0xFF));
                outputUB.SetValue(base + j * 4 + 3, static_cast<uint8_t>((z[j] >> 24) & 0xFF));
            }
        }
    }
}

template <typename T>
__aicore__ inline void Gf2kMulSquare<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    // 以 MTE3 DataCopyPad（DMA）把 outputUB 整体写回 GM，再用 DataSyncBarrier 保证 GM 可见性。
    // 必须用 DataCopyPad 而非 DataCopy：后者要求 count*sizeof(T) 32B 对齐，
    // 不足 32B 的尾部（如 k=8 且 N 较小时）会被向下取整为 0 而整段丢失。
    int64_t rowBytes = (k128_ != 0) ? 16 : 1;
    int64_t bytes = currentNum * rowBytes;
    if (bytes <= 0) {
        return;
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(bytes);
    params.srcStride = 0;
    params.dstStride = 0;
    params.rsv = 0;
    DataCopyPad(outputGMY[blockOffset_ * rowBytes], outputUB, params);
    DataSyncBarrier<MemDsbT::ALL>();
}

template <typename T>
__aicore__ inline void Gf2kMulSquare<T>::Process()
{
    // TODO: 实现 Process 逻辑
    // 按 blockFactor 切分 totalNum 行得到本核区间 [start, end)，再按 chunk（ubLength_）分轮处理。
    // 每轮行数不得超过 chunk，否则单轮字节数会超出 UB 容量造成越界读写。
    int64_t start = GetBlockIdx() * blockFactor_;
    int64_t end = start + blockFactor_;
    if (end > totalNum_) {
        end = totalNum_;
    }
    if (start >= end) {
        return;
    }
    int64_t chunk = (ubLength_ > 0) ? ubLength_ : 1;
    for (int64_t offset = start; offset < end;) {
        int64_t remain = end - offset;
        int64_t currentNum = (remain < chunk) ? remain : chunk;
        blockOffset_ = offset;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
        offset += currentNum;
    }
}

} // namespace NsGf2kMulSquare
#endif // GF2KMULSQUARE_H
