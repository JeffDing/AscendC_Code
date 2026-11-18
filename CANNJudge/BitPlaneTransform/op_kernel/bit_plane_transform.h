/*!
 * \file bit_plane_transform.h
 * \brief BitPlaneTransform 算子 kernel 类定义
 */

#ifndef BITPLANETRANSFORM_H
#define BITPLANETRANSFORM_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "bit_plane_transform_tiling_data.h"
#include "bit_plane_transform_tiling_key.h"

namespace NsBitPlaneTransform {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

// ---------------------------------------------------------------------------
// 算子语义（与 samples/reference.py 对齐）
//
//   transpose: x[N, C] uint8 -> y[G, 8*C, 4] uint8, G = ceil(N/32)
//   inverse  : y[G, 8*C, 4] -> x[n, C] uint8
//
// 数学本质：两个方向都是 8x8 的「位矩阵转置」。令组内行号 n = b*8 + r
// （b 为子块号 0..3，r 为子块内行号 0..7），则
//
//   y[g, c*8 + bit, b] 的第 r 位 = x[g*32 + b*8 + r, c] 的第 bit 位
//
// 即每个 (g, b, c) 是一个独立的 8x8 位转置：
//   输入 8 个字节（组内 stride = C），输出 8 个字节（组内 stride = 4）。
// 8x8 位转置的逆即其自身，故 inverse 与 transpose 走同一条计算路径，
// 只是 GM 的读/写角色互换。
//
// 补零规则（transpose）：N 不是 32 的倍数时，最后一组尾部行按 0 处理；
// 由 CopyIn 对不足 32 行的组做 UB 清零来保证。
// ---------------------------------------------------------------------------
// Ascend C 实现要点（Ascend910B，实测指令集约束）
//
// 910B 向量核可用：uint16/int16 的 And / Or / ShiftLeft / ShiftRight、
// Duplicate。910B 不支持 uint8 移位，也不支持 uint8 -> uint16 的 Cast，
// 因此位运算统一以 uint16 为载体。
//
// 单个 8x8 位转置分两步：
//   1) 位展开（向量化）：把 8 个输入字节装入 uint16 向量 vec（每 lane 一个
//      字节值），对 k=0..7 计算 row[k] = (vec >> k) & 1，
//      得到 row[k][r] = 输入第 r 字节的第 k 位。
//   2) 位打包（标量）：o[k] = OR_r (row[k][r] << r)，得到 8 个输出字节。
//
// 一次迭代并行处理 2 个子块：vec 的 lane 0..7 承载子块 0，lane 8..15 承载
// 子块 1，位展开时 16 个 lane 一并处理，摊薄 ShiftRight / And 的指令开销。
// ---------------------------------------------------------------------------

static constexpr int32_t BIT_PLANE_GROUP = 32;   // 每组 32 行
static constexpr int32_t BIT_PLANE_SUBBLK = 4;   // 组内 4 个子块，每子块 8 行

template <typename T>
class BitPlaneTransform {
public:
    __aicore__ inline BitPlaneTransform(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const BitPlaneTransformTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

    // 对一对子块做 8x8 位转置。inT/outT 分别为输入与输出缓冲，索引均为组内 offset：
    //   输入 16 字节：inT[inOff + sub1Off + r*inStride], r = 0..7
    //   输出 16 字节：outT[outOff + sub1OutOff + k*outStride], k = 0..7
    // 其中 sub1Off / sub1OutOff 为「子块 1 相对子块 0 的基址偏移」，
    // 按方向分别为 8*stride（b 方向 stride = 8*C）与 1（b 方向 stride = 1）。
    __aicore__ inline void Transpose8x8BitsPair(const LocalTensor<uint8_t>& inT, int64_t inOff,
        int64_t inStride, int64_t sub1Off, const LocalTensor<uint8_t>& outT, int64_t outOff, int64_t outStride,
        int64_t sub1OutOff);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    // GM 张量固定用 uint8 视图：算子数据本质是字节流，与模板参数 T 无关。
    GlobalTensor<uint8_t> inputGMX;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 1;      // 每轮 UB 循环处理的组数（受 UB 容量约束）
    int64_t channel_ = 1;      // C
    int64_t groupTotal_ = 0;   // G
    int64_t validBytes_ = 0;   // 有效字节数上界（transpose 为 N*C，inverse 为 n*C）
    int64_t paddedBytes_ = 0;  // 按组补齐后的字节数 G * 32 * C
    // 实际搬运量（GM 侧）：
    //   transpose：输入 N*C（读），输出 G*32*C（写）
    //   inverse  ：输入 G*32*C（读），输出 n*C（写）
    int64_t inBytes_ = 0;
    int64_t outBytes_ = 0;
    bool isInverse_ = false;   // true 为 inverse 方向（GM 布局与 transpose 互换）

    // 位运算工作区（在 Init 中一次性分配，TPipe buffer 数量上限 64）
    TBuf<TPosition::VECCALC> oneBuf_;
    TBuf<TPosition::VECCALC> vecBuf_;
    TBuf<TPosition::VECCALC> rowBuf_;
    LocalTensor<uint16_t> oneLocal_;
    LocalTensor<uint16_t> vecLocal_;
    LocalTensor<uint16_t> rowLocal_;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void BitPlaneTransform<T>::Init(GM_ADDR x, GM_ADDR y, const BitPlaneTransformTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    // TilingData 语义（结构不可改，3 个 int64 字段）：
    //   totalNum    = 带符号的有效元素数：transpose 记 +N*C，inverse 记 -n*C，
    //                 符号用于区分两个方向的 GM 布局
    //   blockFactor = 每核分到的组数
    //   ubFactor    = 通道数 C
    // 由此推导组数 G = ceil(|totalNum| / (32 * C))。
    this->blockLength_ = tilingData->blockFactor;
    // ubFactor 承载通道数 C，合法取值为 1/4/8/16/32；异常值回退为 1，
    // 保证 kernel 在任意 tiling 输入下都能规整推进。
    int64_t channel = tilingData->ubFactor;
    if (channel != 1 && channel != 4 && channel != 8 && channel != 16 && channel != 32) {
        channel = 1;
    }
    this->channel_ = channel;
    // totalNum 的符号即方向标记：正为 transpose，负为 inverse。
    const int64_t signedNum = tilingData->totalNum;
    this->isInverse_ = (signedNum < 0);
    const int64_t validNum = this->isInverse_ ? -signedNum : signedNum;
    this->groupTotal_ = (validNum + BIT_PLANE_GROUP * this->channel_ - 1) / (BIT_PLANE_GROUP * this->channel_);
    if (this->groupTotal_ < 1) {
        this->groupTotal_ = 1;
    }
    // 有效字节数上界：transpose 为 N*C，inverse 为 n*C。
    // GM 输入/输出缓冲均按该尺寸分配，搬运时不得越界。
    this->validBytes_ = (validNum > 0) ? validNum : 0;
    // 待搬运字节按「组」对齐到 32*C；UB 缓冲按该尺寸申请。
    this->paddedBytes_ = this->groupTotal_ * BIT_PLANE_GROUP * this->channel_;
    // 两个方向的实际搬运量不同：transpose 读 N*C 写 G*32*C；inverse 反之。
    if (this->isInverse_) {
        this->inBytes_ = this->paddedBytes_;
        this->outBytes_ = this->validBytes_;
    } else {
        this->inBytes_ = this->validBytes_;
        this->outBytes_ = this->paddedBytes_;
    }
    if (this->blockLength_ < 1) {
        this->blockLength_ = 1;
    }
    // 每轮处理的组数，受 UB 容量约束。Ascend910B 的 UB 约 192KB，双缓冲占 2 份，
    // 另需留出位运算工作区，故单轮字节数按 32KB 预算反推组数上限。
    this->ubLength_ = this->blockLength_;
    const int64_t maxGroupsPerRound = 32 * 1024 / (BIT_PLANE_GROUP * this->channel_);
    if (maxGroupsPerRound < 1) {
        this->ubLength_ = 1;
    } else if (this->ubLength_ > maxGroupsPerRound) {
        this->ubLength_ = maxGroupsPerRound;
    }

    // 输入/输出均按 uint8 语义寻址；一组占 32*C 字节。
    // 注意：GM 张量固定用 uint8 视图（与模板参数 T 无关，算子数据本就是字节），
    // 否则 T=half 时 PrimType 为 half 会导致 SetGlobalBuffer 类型不匹配。
    // 显式给出 bufferSize，避免单参数版遗留的 size=0 元数据。
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x), static_cast<uint64_t>(this->inBytes_));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y), static_cast<uint64_t>(this->outBytes_));

    // UB 缓冲按「每轮 ubFactor 个组」申请，而非全部组。
    // UB 容量有限（Ascend910B 约 192KB），若按全部组申请会在大 N/C 时溢出，
    // 因此 Process 内必须按轮循环推进，每轮只处理 ubLength_ 个组。
    const uint32_t roundBytes = static_cast<uint32_t>(ubLength_ * BIT_PLANE_GROUP * channel_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, roundBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, roundBytes);

    // 位运算工作区一次性分配：常量 1 掩码、uint16 输入载体、位展开行各 32B。
    // TPipe 管理的 buffer 数量上限为 64，故不能在逐块循环中反复 InitBuffer。
    pipe.InitBuffer(oneBuf_, 32);
    pipe.InitBuffer(vecBuf_, 32);
    pipe.InitBuffer(rowBuf_, 32);
    oneLocal_ = oneBuf_.Get<uint16_t>();
    vecLocal_ = vecBuf_.Get<uint16_t>();
    rowLocal_ = rowBuf_.Get<uint16_t>();
    Duplicate<uint16_t>(oneLocal_, static_cast<uint16_t>(1), 16);
}

template <typename T>
__aicore__ inline void BitPlaneTransform<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    // 按组对齐搬运；对超出有效字节数的尾部做清零，模拟 transpose 的补零语义。
    // DMA（DataCopyPad）按 32B 块整数搬运，不足一块的尾部用标量读入，
    // 二者合计恰好覆盖本方向输入字节数 inBytes_ 内的全部有效字节。
    const int64_t copyBytes = currentNum * BIT_PLANE_GROUP * channel_;
    LocalTensor<uint8_t> xLocal = inputQueueX.AllocTensor<uint8_t>();
    // 清零采用逐字节标量写。虽然 Duplicate<uint16_t> 更快，但其入参要求
    // LocalTensor<uint16_t>，需对 xLocal 做类型视图转换；而 ReinterpretCast 后的
    // dataLen 元数据与元素宽度不匹配（真机上可能触发 UB 边界检查异常），
    // reinterpret_cast 引用更是未定义行为。标量清零慢但语义确定。
    for (int64_t i = 0; i < copyBytes; ++i) {
        xLocal.SetValue(static_cast<uint32_t>(i), static_cast<uint8_t>(0));
    }
    PipeBarrier<PIPE_ALL>();

    const int64_t gmBase = progress * BIT_PLANE_GROUP * channel_;
    const int64_t remainBytes = this->inBytes_ - gmBase;
    const int64_t actualBytes = (remainBytes < copyBytes) ? remainBytes : copyBytes;
    if (actualBytes > 0) {
        const int64_t fullBlocks = actualBytes / BIT_PLANE_GROUP;
        if (fullBlocks > 0) {
            // DataCopyExtParams 的 blockLen 单位是**字节**（不同于 DataCopyParams
            // 的 32B 块），故用单 block、长度 = fullBlocks * 32 连续搬移。
            const uint32_t dmaBytes = static_cast<uint32_t>(fullBlocks * BIT_PLANE_GROUP);
            DataCopyExtParams extParams{1, dmaBytes, 0, 0, 0};
            DataCopyPadExtParams<uint8_t> padParams{false, 0, 0, static_cast<uint8_t>(0)};
            DataCopyPad(xLocal, inputGMX[gmBase], extParams, padParams);
        }
        // 尾部不足一个 32B 块的部分用标量读入，避免 DMA 越界读 GM。
        const int64_t tailStart = fullBlocks * BIT_PLANE_GROUP;
        for (int64_t i = tailStart; i < actualBytes; ++i) {
            xLocal.SetValue(static_cast<uint32_t>(i), inputGMX.GetValue(static_cast<uint64_t>(gmBase + i)));
        }
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void BitPlaneTransform<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    // 输出尺寸按本方向的实际输出字节数 outBytes_ 写出（transpose 为 G*32*C，
    // inverse 为 n*C）；同样用 DMA 整块 + 标量尾部。
    const int64_t gmBase = progress * BIT_PLANE_GROUP * channel_;
    const int64_t remainBytes = this->outBytes_ - gmBase;
    const int64_t wantBytes = currentNum * BIT_PLANE_GROUP * channel_;
    const int64_t actualBytes = (remainBytes < wantBytes) ? remainBytes : wantBytes;
    if (actualBytes <= 0) {
        LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
        outputQueueY.FreeTensor(yLocal);
        return;
    }
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    // UB -> GM：整块走 DMA（DataCopyParams 的 blockCount/blockLen 单位为 32B 块），
    // 不足一块的尾部走标量写。两者目标区间不相交（DMA 覆盖 [0, fullBlocks*32)，
    // 标量覆盖 [fullBlocks*32, actualBytes)），故无写覆盖竞态。
    const int64_t fullBlocks = actualBytes / BIT_PLANE_GROUP;
    if (fullBlocks > 0) {
        DataCopyParams copyParams{static_cast<uint16_t>(fullBlocks), 1, 0, 0};
        DataCopy(outputGMY[gmBase], yLocal, copyParams);
    }
    const int64_t tailStart = fullBlocks * BIT_PLANE_GROUP;
    for (int64_t i = tailStart; i < actualBytes; ++i) {
        outputGMY.SetValue(static_cast<uint64_t>(gmBase + i), yLocal.GetValue(static_cast<uint32_t>(i)));
    }
    // MTE3 与 Scalar 混排，入队前做全流水同步，确保 GM 写全部完成。
    PipeBarrier<PIPE_ALL>();
    outputQueueY.FreeTensor(yLocal);
}

// 对一对子块做 8x8 位转置，两个子块合并到同一次位展开中。
// inT / outT 分别为输入与输出缓冲，索引均为组内 offset：
//   输入 16 字节：inT[inOff + sub1Off + r*inStride], r = 0..7
//   输出 16 字节：outT[outOff + sub1OutOff + k*outStride], k = 0..7
// 其中 sub1Off / sub1OutOff 为「子块 1 相对子块 0 的基址偏移」：
//   transpose：输入侧 b 方向 stride = 8*C（sub1Off = 8*inStride），
//              输出侧 b 方向 stride = 1（sub1OutOff = 1）；
//   inverse  ：两者互换。
// 工作区（one/vec/row）在 Init 中一次性分配，避免 TPipe buffer 数量超限。
template <typename T>
__aicore__ inline void BitPlaneTransform<T>::Transpose8x8BitsPair(const LocalTensor<uint8_t>& inT, int64_t inOff,
    int64_t inStride, int64_t sub1Off, const LocalTensor<uint8_t>& outT, int64_t outOff, int64_t outStride,
    int64_t sub1OutOff)
{
    const LocalTensor<uint16_t>& one = oneLocal_;
    LocalTensor<uint16_t> vec = vecLocal_;
    LocalTensor<uint16_t> row = rowLocal_;

    // 步骤 1：把 16 个输入字节（两个子块各 8 个）装入 uint16 载体。
    //   lane 0..7 承载子块 0，lane 8..15 承载子块 1。
    //   此处的 SetValue 走 Scalar 流水，需与后续 Vector 指令全流水同步。
    for (int32_t lane = 0; lane < 8; ++lane) {
        vec.SetValue(lane, static_cast<uint16_t>(inT.GetValue(inOff + lane * inStride)));
        vec.SetValue(lane + 8, static_cast<uint16_t>(inT.GetValue(inOff + sub1Off + lane * inStride)));
    }
    PipeBarrier<PIPE_ALL>();

    // 步骤 2：位展开。row[r] = (vec[r] >> k) & 1，
    //   即 row 的 lane 0..7   = 子块 0 的 8 个输入字节的第 k 位
    //      row 的 lane 8..15  = 子块 1 的 8 个输入字节的第 k 位
    // 步骤 3：位打包。o[k] = OR_r (row[r] << r)，16 个 lane 一并处理。
    // 同步说明：ShiftRight / And 走 Vector 流水（PIPE_V），GetValue / SetValue 走
    // Scalar 流水（PIPE_S）。必须用 PipeBarrier<PIPE_ALL> 做全流水同步，
    // 仅 PIPE_V 无法保证标量读在向量写完成之后执行（真机偶发读到旧值）。
    for (int32_t k = 0; k < 8; ++k) {
        ShiftRight<uint16_t>(row, vec, static_cast<uint16_t>(k), 16);
        And<uint16_t>(row, row, one, 16);
        PipeBarrier<PIPE_ALL>();

        uint16_t acc0 = 0;
        uint16_t acc1 = 0;
        for (int32_t r = 0; r < 8; ++r) {
            acc0 = static_cast<uint16_t>(acc0 | static_cast<uint16_t>(row.GetValue(r) << r));
            acc1 = static_cast<uint16_t>(acc1 | static_cast<uint16_t>(row.GetValue(r + 8) << r));
        }
        // 子块 0 输出第 k 字节（b = b0）与子块 1 输出第 k 字节（b = b0+1）。
        // 输出侧 bit/r 方向 stride = outStride，子块 1 的基址偏移为 sub1OutOff。
        outT.SetValue(outOff + k * outStride, static_cast<uint8_t>(acc0));
        outT.SetValue(outOff + sub1OutOff + k * outStride, static_cast<uint8_t>(acc1));
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline void BitPlaneTransform<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
    LocalTensor<uint8_t> xLocal = inputQueueX.DeQue<uint8_t>();
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();

    // 逐组处理。组内两种方向的布局互为镜像，只需交换「输入/输出的 stride 与基址」：
    //   transpose：输入 [32, C] 行主序，r 方向 stride = C；输出 [8*C, 4] 行主序，
    //              bit 方向 stride = 4。
    //   inverse  ：输入 [8*C, 4] 行主序，bit 方向 stride = 4；输出 [n, C] 行主序，
    //              r 方向 stride = C。
    // 8x8 位转置的逆即其自身，故两次调用同一个 Transpose8x8BitsPair。
    // 输入区与输出区各自独立（xLocal 读、yLocal 写），无原地覆盖风险。
    const int64_t groupBytes = BIT_PLANE_GROUP * channel_;
    const int64_t strideByte = 4;   // [8*C, 4] 布局的 bit 方向 stride
    const int64_t strideChan = channel_; // [32, C] / [n, C] 布局的 r 方向 stride
    for (int64_t grp = 0; grp < currentNum; ++grp) {
        const int64_t grpBase = grp * groupBytes;
        for (int32_t c = 0; c < channel_; ++c) {
            for (int32_t bPair = 0; bPair < BIT_PLANE_SUBBLK / 2; ++bPair) {
                const int32_t b0 = bPair * 2;
                int64_t inOff;
                int64_t outOff;
                int64_t inStride;
                int64_t outStride;
                int64_t sub1Off;
                int64_t sub1OutOff;
                if (!this->isInverse_) {
                    // transpose：输入第 c 列 16 行（stride C），输出第 c 列 8 bit（stride 4）。
                    // 输入侧 b 方向 stride = 8*C，输出侧 b 方向 stride = 1。
                    inOff = grpBase + (b0 * 8) * channel_ + c;
                    outOff = grpBase + (c * 8) * strideByte + b0;
                    inStride = strideChan;
                    outStride = strideByte;
                    sub1Off = 8 * strideChan;
                    sub1OutOff = 1;
                } else {
                    // inverse：输入第 c 列 8 bit（stride 4），输出第 c 列 16 行（stride C）。
                    // 输入侧 b 方向 stride = 1，输出侧 b 方向 stride = 8*C。
                    inOff = grpBase + (c * 8) * strideByte + b0;
                    outOff = grpBase + (b0 * 8) * channel_ + c;
                    inStride = strideByte;
                    outStride = strideChan;
                    sub1Off = 1;
                    sub1OutOff = 8 * strideChan;
                }
                Transpose8x8BitsPair(xLocal, inOff, inStride, sub1Off, yLocal, outOff, outStride, sub1OutOff);
            }
        }
    }

    // 入队前做全流水同步：上面的 outT.SetValue 走 Scalar 流水，
    // 而 CopyOut 的 DataCopy(UB->GM) 走 MTE3，必须确保标量写已全部完成。
    PipeBarrier<PIPE_ALL>();
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void BitPlaneTransform<T>::Process()
{
    // TODO: 实现 Process 逻辑
    // 按 blockFactor 均分到各核；对最后一核按剩余组数修正，避免越界。
    // 核内按 ubLength_ 个组/轮循环推进，使每轮 UB 占用恒定且受控。
    const int64_t blockIdx = GetBlockIdx();
    const int64_t groupStart = blockIdx * blockLength_;
    int64_t remain = blockLength_;
    const int64_t groupTail = groupTotal_ - groupStart;
    if (remain > groupTail) {
        remain = groupTail;
    }
    int64_t offset = 0;
    while (remain > 0) {
        const int64_t cur = (remain < ubLength_) ? remain : ubLength_;
        CopyIn(groupStart + offset, cur);
        Compute(cur);
        CopyOut(groupStart + offset, cur);
        offset += cur;
        remain -= cur;
    }
}

} // namespace NsBitPlaneTransform
#endif // BITPLANETRANSFORM_H
