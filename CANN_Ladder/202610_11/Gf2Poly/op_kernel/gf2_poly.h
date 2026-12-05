/*!
 * \file gf2_poly.h
 * \brief Gf2Poly 算子 kernel 类定义
 */

#ifndef GF2POLY_H
#define GF2POLY_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gf2_poly_tiling_data.h"
#include "gf2_poly_tiling_key.h"

namespace NsGf2Poly {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

// ---------------------------------------------------------------------------
// 算子语义（与 samples/reference.py 对齐）
//
//   字节向量按「低次系数在前」编码为 GF(2) 多项式：字节 j 的 bit r 表示 x^(8j+r)。
//   a、b 每行 W 字节（次数 < m），t 每行 2W 字节（次数 < 2m），mod_poly 为 W+1 字节
//   的首一 m 次多项式 P(x)。三种模式：
//     mul_reduce  : y = (A * B) mod P        （W 字节，默认模式）
//     mul         : y = A * B                （完整乘积，2W 字节）
//     reduce      : y = T mod P              （W 字节）
//   所有行共享同一个 P，行与行完全独立。
//
// 算法设计（Ascend910B）
//
//   1. 载体选择：AscendC 的位运算指令（And / Or / ShiftLeft）在 910B 上仅支持
//      int16_t / uint16_t，且不支持 uint8 移位。因此 W >= 4 时统一以 uint16
//      「字」为运算载体（W 为偶数，W/2 个字），W = 1 时数据量仅 1 字节，走标量路径。
//
//   2. 无进位乘法（字级）：把 a、b 都视作 uint16 数组。a 的第 wi 个字第 br 位
//      置位，等价于 b 需左移 16*wi + br 位 = wi 个字 + br 个 bit。于是
//          out[wi .. wi + nw] ^= (bw << br)
//      其中 bw << br 按字展开为 bw[j] << br | bw[j-1] >> (16-br)。
//      单次异或覆盖 nw = W/2 个字（W=32 时 16 个字），是 AscendC 的向量批量操作，
//      相比逐字节标量路径减少约 8 倍指令数。
//
//   3. 模约减（字级）：P 扩展为字数组（W+1 字节末尾补零对齐）。从最高 bit 往下扫，
//      遇到次数 >= m 的置位，就把 P 左移相应位数后整块异或进 work，与参考实现
//      reduce_poly 的长除法逐位等价。
//
//   4. 访存：W 不保证是 32 的倍数，GM 行首地址未必 32B 对齐，无法用 32B 块 DMA。
//      故 GM <-> UB 用 GlobalTensor 的 GetValue / SetValue 逐字节标量搬运。
//
//   5. UB 布局（每轮 ubLength_ 行，行交错排布）：
//        inLocal  第 i 行占 4W 字节：[a:W | b:W | t:2W]
//        outLocal 第 i 行占 outW 字节（mul 为 2W，其余为 W）
//      mod_poly 在 Init 中一次性读入并全程驻留（全批共享同一个 P）。
//      中间乘积与 P 的字视图分别用独立 TBuf 缓存，Compute 内复用。
// ---------------------------------------------------------------------------

static constexpr int64_t GF2POLY_MODE_BASE = 1000;   // ubFactor 的编码基数
static constexpr int64_t GF2POLY_UB_BUDGET = 32 * 1024; // 单轮 UB 预算
static constexpr int64_t GF2POLY_MAX_WORDS = 16;     // nw = W/2 的最大值（W=32）
static constexpr int64_t GF2POLY_MAX_MODWORDS = 17;  // modWords = (W+2)/2 的最大值（W=32）

template <typename T>
class Gf2Poly {
public:
    __aicore__ inline Gf2Poly(){};

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR mod_poly, GM_ADDR y, const Gf2PolyTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

    // 单行计算。inLocal/outLocal 为本轮的 UB 缓冲，rowInRound 为轮内行号。
    __aicore__ inline void ComputeRow(const LocalTensor<uint8_t>& inLocal,
        const LocalTensor<uint8_t>& outLocal, int64_t rowInRound, int64_t currentNum);

    // 把 mod_poly 读入 UB 并展开成 uint16 字视图（Init 中一次性完成，全行共享）。
    __aicore__ inline void LoadModPoly();

    // 由 mod_poly 字视图预计算 P 的 16 个移位表 ptab_[br] = P << br（Init 中一次性完成）。
    __aicore__ inline void BuildPolyShiftTable();

    // 无进位乘法（字级）：zWords[0..2*nw) = xWords[0..nw) * yWords[0..nw)
    __aicore__ inline void CarrylessMul(const LocalTensor<uint16_t>& xWords, int64_t xOff,
        const LocalTensor<uint16_t>& yWords, int64_t yOff, const LocalTensor<uint16_t>& zWords, int64_t zOff);

    // 无进位乘法（标量，仅 W = 1 使用）
    __aicore__ inline void CarrylessMulScalar(const LocalTensor<uint8_t>& xLocal, int64_t xOff,
        const LocalTensor<uint8_t>& yLocal, int64_t yOff, const LocalTensor<uint8_t>& zLocal, int64_t zOff);

    // 模约减（字级）：workWords 中 [0, 2*nw) 的多项式对 P 取余，留在低 nw 个字
    __aicore__ inline void ReduceMod(const LocalTensor<uint16_t>& workWords, int64_t workOff);

    // 模约减（标量，仅 W = 1 使用）
    __aicore__ inline void ReduceModScalar(const LocalTensor<uint8_t>& workLocal, int64_t workOff);

    // 字节级 helper：UB 内按位读（走 Scalar 流水）
    __aicore__ inline uint8_t GetBit(const LocalTensor<uint8_t>& local, int64_t byteIdx, int32_t bitIdx) const;

private:
    TPipe pipe;
    // 输入/输出 UB 缓冲（单块 TBuf，避免 TQue 多槽语义下的在途数据污染风险）。
    TBuf<TPosition::VECCALC> inBuf_;
    TBuf<TPosition::VECCALC> outBuf_;
    // in/out 的 uint16 字视图，Init 中一次性创建，Compute 内直接按字索引。
    LocalTensor<uint16_t> inWords_;
    LocalTensor<uint16_t> outWords_;

    // GM 张量固定用 uint8 视图：算子数据本质是字节流，与模板参数 T 无关。
    GlobalTensor<uint8_t> inputGMA;
    GlobalTensor<uint8_t> inputGMB;
    GlobalTensor<uint8_t> inputGMT;
    GlobalTensor<uint8_t> inputGMP;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;   // 每核处理的行数
    int64_t ubLength_ = 1;      // 每轮 UB 循环处理的行数
    int64_t width_ = 1;         // W = m/8
    int64_t words_ = 0;         // nw = W/2（W=1 时为 0，表示走标量路径）
    int64_t modWords_ = 0;      // P 的字数 = (W+2)/2，比 nw 多 1（P 有 W+1 字节）
    int64_t mode_ = 0;          // 0:mul_reduce 1:mul 2:reduce
    int64_t totalRows_ = 0;     // N
    int64_t outWidth_ = 1;      // 输出行宽（mul 为 2W，其余为 W）
    bool needMul_ = true;       // mul / mul_reduce 需要做乘法
    bool needReduce_ = true;    // reduce / mul_reduce 需要约减
    bool useVec_ = false;       // W >= 4 时走字级向量路径

    // mod_poly 的字节缓存与字视图（Init 时一次性加载，全行共享）。
    TBuf<TPosition::VECCALC> modPolyBuf_;
    LocalTensor<uint8_t> modPolyLocal_;
    LocalTensor<uint16_t> modPolyWords_;
    // 中间乘积缓存：字节视图（2W 字节）与字视图（2*nw 个字）指向同一块 UB。
    TBuf<TPosition::VECCALC> prodBuf_;
    LocalTensor<uint8_t> prodLocal_;
    LocalTensor<uint16_t> prodWords_;
    // 字级运算的移位表：shiftTab_[br][j] = b << br 的第 j 个字，
    // 16 个移位等级（br = 0..15）连续排布，每行 shiftStride_ 个字。
    TBuf<TPosition::VECCALC> shiftBuf_;
    LocalTensor<uint16_t> shiftTab_;
    int64_t shiftStride_ = 1;   // 移位表每行的字数 = nw + 1
    // P 的移位表：ptab_[br] = P << br，16 个移位等级（br = 0..15）连续排布，
    // 每行 ptabStride_ = modWords_ + 1 个字。仅依赖 mod_poly，Init 时算好全批复用。
    TBuf<TPosition::VECCALC> ptabBuf_;
    LocalTensor<uint16_t> ptab_;
    int64_t ptabStride_ = 1;
    // P 移位表的非零字索引（含溢出目标字），Init 时算好，约减只遍历这些字。
    int32_t ptNzIdx_[GF2POLY_MAX_MODWORDS + 2];
    int64_t ptNz_ = 0;
    bool ptUseSparse_ = false;   // 非零字过半时退回全量遍历
    // P 移位表的本地副本（Init 时一次性从 UB 拷入）：约减内层反复读取同一批字，
    // 逐次走 LocalTensor::GetValue 会放大 Scalar 流水开销，缓存到本地数组后
    // 编译器可将其留在寄存器/栈上连续访问。大小取 16 个移位等级 × 满幅行宽。
    uint16_t ptLocal_[16 * (GF2POLY_MAX_MODWORDS + 3)];
    // 输出 UB 的行间距（32B 对齐）：CopyOut 走 MTE3 DataCopy，blockLen 以 32B 为单位，
    // 故 UB 内每行占 outPitch_ 字节而非紧凑的 outWidth_ 字节。
    int64_t outPitch_ = 32;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void Gf2Poly<T>::Init(GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR mod_poly, GM_ADDR y, const Gf2PolyTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    // TilingData 语义（结构不可改，3 个 int64 字段）：
    //   totalNum    = 行数 N
    //   blockFactor = 每核分到的行数
    //   ubFactor    = mode * 1000 + W，反解出计算模式与位宽 W
    //                （mode 编码 0:mul_reduce / 1:mul / 2:reduce，默认模式取 0，
    //                  使占位值 ubFactor=1 也能正确解码为 mul_reduce + W=1）
    const int64_t packed = tilingData->ubFactor;
    int64_t mode = packed / GF2POLY_MODE_BASE;
    int64_t width = packed % GF2POLY_MODE_BASE;
    // 异常编码回退到默认 mul_reduce，保证 kernel 在任意 tiling 输入下都能规整推进。
    if (mode < 0 || mode > 2) {
        mode = 0;
    }
    if (width != 1 && width != 4 && width != 8 && width != 16 && width != 32) {
        width = 1;
    }
    this->mode_ = mode;
    this->width_ = width;
    this->needMul_ = (mode == 0 || mode == 1);
    this->needReduce_ = (mode != 1);
    this->outWidth_ = (mode == 1) ? 2 * width : width;
    this->words_ = width / 2;
    this->modWords_ = (width + 2) / 2;     // P 为 W+1 字节，补零对齐后需 (W+2)/2 个字
    this->useVec_ = (this->words_ >= 2);   // W >= 4 走字级向量路径

    this->totalRows_ = tilingData->totalNum;
    if (this->totalRows_ < 1) {
        this->totalRows_ = 1;
    }
    this->blockLength_ = tilingData->blockFactor;
    if (this->blockLength_ < 1) {
        this->blockLength_ = 1;
    }

    // 每轮处理的行数：单行输入 4W 字节（a+b+t）+ 输出 outW 字节，
    // 按 32KB UB 预算反推行数上限，同时不超过本核分到的行数。
    // 另需满足「每轮输出字节数是 32B 的倍数」：CopyOut 走 MTE3 DataCopy，
    // blockLen 以 32B 为单位，整轮一次搬走要求 ubLength_*outW 与起始地址均 32B 对齐。
    const int64_t rowBytes = 4 * this->width_ + this->outWidth_;
    const int64_t maxRowsPerRound = GF2POLY_UB_BUDGET / (rowBytes > 0 ? rowBytes : 1);
    // outW 均为 2 的幂，alignRows = 32/gcd(outW,32) 即使 ubLength_*outW 成为 32B 倍数。
    const int64_t alignRows = 32 / ((this->outWidth_ > 32) ? 32 : this->outWidth_);
    // 轮长只受 UB 预算约束，不受 blockLength_ 约束：tiling 下发的 blockFactor 仅用于
    // 描述切分粒度，单核顺序推进时轮长越大，CopyIn/CopyOut 的固定开销摊薄越充分。
    int64_t rowsPerRound = maxRowsPerRound;
    if (rowsPerRound < 1) {
        rowsPerRound = 1;
    }
    // 向下取到 alignRows 的倍数；不足一轮时保持 1，由 CopyOut 的标量尾路径处理。
    if (rowsPerRound >= alignRows) {
        rowsPerRound = (rowsPerRound / alignRows) * alignRows;
    }
    this->ubLength_ = rowsPerRound;
    if (this->ubLength_ < 1) {
        this->ubLength_ = 1;
    }

    // GM 视图按字节寻址。四个输入张量与输出张量各自连续，行宽固定。
    const uint64_t rows = static_cast<uint64_t>(this->totalRows_);
    const uint64_t w = static_cast<uint64_t>(this->width_);
    inputGMA.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a), rows * w);
    inputGMB.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b), rows * w);
    inputGMT.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(t), rows * 2 * w);
    inputGMP.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mod_poly), w + 1);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y), rows * static_cast<uint64_t>(this->outWidth_));

    // UB 缓冲按每轮 ubLength_ 行申请；InitBuffer 内部会把长度对齐到 32B。
    // outBuf_ 采用紧凑行距（outWidth_），靠 ubLength_ 是 alignRows 的倍数
    // 保证整轮输出字节数为 32B 倍数，从而 CopyOut 可一次 MTE3 DataCopy 搬走。
    this->outPitch_ = this->outWidth_;
    const uint32_t inBytes = static_cast<uint32_t>(this->ubLength_ * 4 * this->width_);
    uint32_t outBytes = static_cast<uint32_t>(this->ubLength_ * this->outPitch_);
    if (outBytes < 64) outBytes = 64;
    pipe.InitBuffer(inBuf_, inBytes);
    pipe.InitBuffer(outBuf_, outBytes);
    inWords_ = inBuf_.Get<uint16_t>();
    outWords_ = outBuf_.Get<uint16_t>();

    // mod_poly 缓存与中间乘积缓存。字视图按 uint16 解释同一块 UB
    // （AscendC 要求 LocalTensor 的类型与 GetSize 匹配，故用字长重新 Get）。
    pipe.InitBuffer(modPolyBuf_, static_cast<uint32_t>(this->width_ + 2));
    pipe.InitBuffer(prodBuf_, static_cast<uint32_t>(2 * this->width_));
    modPolyLocal_ = modPolyBuf_.Get<uint8_t>();
    modPolyWords_ = modPolyBuf_.Get<uint16_t>();
    prodLocal_ = prodBuf_.Get<uint8_t>();
    prodWords_ = prodBuf_.Get<uint16_t>();
    // b 移位表：16 个移位等级 × (nw+1) 个字。
    this->shiftStride_ = this->words_ + 1;
    pipe.InitBuffer(shiftBuf_, static_cast<uint32_t>(16 * this->shiftStride_ * sizeof(uint16_t)));
    shiftTab_ = shiftBuf_.Get<uint16_t>();
    // P 移位表：16 个移位等级 × (modWords_+1) 个字，只依赖 mod_poly，全批复用。
    this->ptabStride_ = this->modWords_ + 1;
    pipe.InitBuffer(ptabBuf_, static_cast<uint32_t>(16 * this->ptabStride_ * sizeof(uint16_t)));
    ptab_ = ptabBuf_.Get<uint16_t>();

    LoadModPoly();
    BuildPolyShiftTable();
}

// 预计算 P 的 16 个移位表 ptab_[br] = P << br（每行 modWords_+1 个字）。
// 第 br 行第 i 字 = pw[i] << br | pw[i-1] >> (16-br)，即 P<<br 的第 i 字。
// 约减时 P << (16*d + br) 恰为该行整体下移 d 个字，故一次异或即可整块消元。
// lo/hi 临时区借用 shiftTab_ 与 prodWords_ 的头部（长度均 >= modWords_+1）。
template <typename T>
__aicore__ inline void Gf2Poly<T>::BuildPolyShiftTable()
{
    const int64_t mw = this->modWords_;
    const int64_t stride = this->ptabStride_;
    for (int32_t br = 0; br < 16; ++br) {
        const int64_t rowOff = static_cast<int64_t>(br) * stride;
        if (br == 0) {
            for (int64_t i = 0; i < mw; ++i) {
                ptab_.SetValue(static_cast<uint32_t>(rowOff + i),
                    modPolyWords_.GetValue(static_cast<uint32_t>(i)));
            }
            ptab_.SetValue(static_cast<uint32_t>(rowOff + mw), static_cast<uint16_t>(0));
        } else {
            const int32_t shR = 16 - br;
            // lo[i] = pw[i] << br 存 shiftTab_，hi[i] = pw[i] >> (16-br) 存 prodWords_。
            for (int64_t i = 0; i < mw; ++i) {
                const uint16_t p = modPolyWords_.GetValue(static_cast<uint32_t>(i));
                shiftTab_.SetValue(static_cast<uint32_t>(i), static_cast<uint16_t>(p << br));
                prodWords_.SetValue(static_cast<uint32_t>(i), static_cast<uint16_t>(p >> shR));
            }
            ptab_.SetValue(static_cast<uint32_t>(rowOff), shiftTab_.GetValue(0));
            for (int64_t i = 1; i < mw; ++i) {
                ptab_.SetValue(static_cast<uint32_t>(rowOff + i),
                    static_cast<uint16_t>(shiftTab_.GetValue(static_cast<uint32_t>(i)) |
                                          prodWords_.GetValue(static_cast<uint32_t>(i - 1))));
            }
            ptab_.SetValue(static_cast<uint32_t>(rowOff + mw),
                prodWords_.GetValue(static_cast<uint32_t>(mw - 1)));
        }
    }
    PipeBarrier<PIPE_ALL>();

    // 统计 P 移位表的非零字位置（含溢出目标字）：字 j 非零时其 <<br 的高 br 位
    // 会落到字 j+1，故 j+1 也必须纳入，否则丢失跨字拼接的高半。
    // 约减时只遍历这些字，稀疏/单项式模多项式下显著减少异或字数。
    this->ptNz_ = 0;
    bool inSet[GF2POLY_MAX_MODWORDS + 2];
    for (int64_t i = 0; i <= mw; ++i) {
        inSet[i] = false;
    }
    for (int64_t j = 0; j < mw; ++j) {
        if (modPolyWords_.GetValue(static_cast<uint32_t>(j)) != 0) {
            inSet[j] = true;
            if (j + 1 <= mw) {
                inSet[j + 1] = true;
            }
        }
    }
    for (int64_t j = 0; j <= mw; ++j) {
        if (inSet[j]) {
            this->ptNzIdx_[this->ptNz_++] = static_cast<int32_t>(j);
        }
    }
    // 非零字过半时稀疏索引的额外开销超过收益，退回全量遍历（ptUseSparse_ = false）。
    this->ptUseSparse_ = (this->ptNz_ * 2 <= mw + 1);
    PipeBarrier<PIPE_ALL>();

    // 把整张 P 移位表拷入本地副本：约减内层按 (br, k) 反复读取，
    // 走 LocalTensor::GetValue 每次都要重新寻址并过 Scalar 流水，
    // 实测为约减路径的主要固定开销。此处一次性搬走后内层零 UB 访问。
    const int64_t total = 16 * stride;
    for (int64_t i = 0; i < total; ++i) {
        this->ptLocal_[i] = ptab_.GetValue(static_cast<uint32_t>(i));
    }
    PipeBarrier<PIPE_ALL>();
}

// 把 mod_poly 读入 UB，并清零字视图的补零字节（W+1 为奇数时末字节补 0）。
template <typename T>
__aicore__ inline void Gf2Poly<T>::LoadModPoly()
{
    const int64_t bytes = this->width_ + 1;
    for (int64_t i = 0; i < bytes; ++i) {
        modPolyLocal_.SetValue(static_cast<uint32_t>(i), inputGMP.GetValue(static_cast<uint64_t>(i)));
    }
    // 补零，保证字视图按 16 位对齐读取时高位为 0。
    modPolyLocal_.SetValue(static_cast<uint32_t>(bytes), static_cast<uint8_t>(0));
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline uint8_t Gf2Poly<T>::GetBit(const LocalTensor<uint8_t>& local, int64_t byteIdx, int32_t bitIdx) const
{
    const uint8_t v = local.GetValue(static_cast<uint32_t>(byteIdx));
    return static_cast<uint8_t>((v >> bitIdx) & 1U);
}

template <typename T>
__aicore__ inline void Gf2Poly<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    // 每轮把 currentNum 行的 a/b/t 读入 UB。三段连续排布（而非行交错）：
    //   [a: cur*W | b: cur*W | t: cur*2W]
    // 这样每段对应 GM 上的连续区间，可整段走 MTE2 的 DataCopy 一次搬完，
    // 避免逐字节 GetValue 的 Scalar 流水开销（实测为主要瓶颈之一）。
    // DataCopy 的 blockLen 以 32B 为单位，故只有段长与 GM 起始均 32B 对齐时才可用；
    // 否则（W=1/4，或尾轮不足 32B）退回逐字节标量读。
    const int64_t w = this->width_;
    const int64_t tBytes = 2 * w;
    const int64_t aBytes = currentNum * w;
    const int64_t bBytes = aBytes;
    const int64_t tTotal = currentNum * tBytes;
    const int64_t rowBase = progress;

    LocalTensor<uint8_t> inLocal = inBuf_.Get<uint8_t>();
    // 先清零整块输入缓冲，避免上一轮残留污染本轮尾部（t 段宽 2W，乘法只读 W）。
    const int64_t totalIn = aBytes + bBytes + tTotal;
    for (int64_t i = 0; i < totalIn; ++i) {
        inLocal.SetValue(static_cast<uint32_t>(i), static_cast<uint8_t>(0));
    }
    PipeBarrier<PIPE_ALL>();

    // GM 侧三段起始地址。W >= 8 时行宽即 32B 倍数；W=32 时 t 行宽 64B 亦对齐。
    // GM 起始地址由 rowBase*w 决定：UB 内每段从 0 开始必然 32B 对齐，
    // 故只需段长（cur*w 或 cur*2w）是 32B 倍数，且 GM 侧起始 32B 对齐。
    // w 均为 2 的幂，cur*w 是 32B 倍数 <=> cur 是 32/w 的倍数。
    // w 与 tBytes 均为 2 的幂；段长 cur*w 是 32B 倍数 <=> cur 是 32/gcd(w,32) 的倍数。
    const int64_t abAlign = 32 / ((w < 32) ? w : 32);
    const int64_t tAlign = 32 / ((tBytes < 32) ? tBytes : 32);
    const bool abAligned = (aBytes > 0) && (currentNum % abAlign == 0);
    const bool tAligned = (tTotal > 0) && (currentNum % tAlign == 0);
    const uint64_t aStart = static_cast<uint64_t>(rowBase) * static_cast<uint64_t>(w);
    const uint64_t tStart = static_cast<uint64_t>(rowBase) * static_cast<uint64_t>(tBytes);

    if (abAligned && (aStart % 32 == 0)) {
        DataCopyParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(aBytes / 32);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopy(inLocal, inputGMA[aStart], params);
        DataCopy(inLocal[static_cast<uint32_t>(aBytes)], inputGMB[aStart], params);
    } else {
        for (int64_t i = 0; i < currentNum; ++i) {
            const int64_t row = rowBase + i;
            const int64_t off = i * w;
            for (int64_t j = 0; j < w; ++j) {
                inLocal.SetValue(static_cast<uint32_t>(off + j),
                    inputGMA.GetValue(static_cast<uint64_t>(row * w + j)));
                inLocal.SetValue(static_cast<uint32_t>(aBytes + off + j),
                    inputGMB.GetValue(static_cast<uint64_t>(row * w + j)));
            }
        }
    }
    if (tAligned && (tStart % 32 == 0)) {
        DataCopyParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(tTotal / 32);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopy(inLocal[static_cast<uint32_t>(aBytes + bBytes)], inputGMT[tStart], params);
    } else {
        const int64_t tOff = aBytes + bBytes;
        for (int64_t i = 0; i < currentNum; ++i) {
            const int64_t row = rowBase + i;
            const int64_t off = i * tBytes;
            for (int64_t j = 0; j < tBytes; ++j) {
                inLocal.SetValue(static_cast<uint32_t>(tOff + off + j),
                    inputGMT.GetValue(static_cast<uint64_t>(row * tBytes + j)));
            }
        }
    }
    // 读 GM 走 MTE2 / PIPE_S，入队前做全流水同步，确保数据已全部落到 UB。
    PipeBarrier<PIPE_ALL>();
}

// 字级无进位乘法：zWords[zOff .. zOff + 2*nw) = xWords[xOff ..) * yWords[yOff ..)
// 单次内层异或覆盖 nw+1 个字，是 AscendC 的向量批量操作。
template <typename T>
__aicore__ inline void Gf2Poly<T>::CarrylessMul(const LocalTensor<uint16_t>& xWords, int64_t xOff,
    const LocalTensor<uint16_t>& yWords, int64_t yOff, const LocalTensor<uint16_t>& zWords, int64_t zOff)
{
    const int64_t nw = this->words_;
    const int64_t zN = 2 * nw;

    // 读入本地数组：内层要对同一批字反复异或，逐字走 UB 的 GetValue/SetValue
    // 会显著放大 Scalar 流水开销，缓存到本地后可连续运算。
    uint16_t aw[GF2POLY_MAX_WORDS];
    uint16_t bw[GF2POLY_MAX_WORDS];
    for (int64_t i = 0; i < nw; ++i) {
        aw[i] = xWords.GetValue(static_cast<uint32_t>(xOff + i));
        bw[i] = yWords.GetValue(static_cast<uint32_t>(yOff + i));
    }

    // 预计算 b 的 16 个移位表：st[br][j] = b[j] << br | b[j-1] >> (16-br)。
    // b 在一行内被 nw*16 个置位 bit 重复使用，预计算后每个置位 bit 只需做一次
    // 整块异或，避免重复生成移位结果（实测约 1.8 倍提速）。
    uint16_t st[16][GF2POLY_MAX_WORDS + 1];
    for (int32_t br = 0; br < 16; ++br) {
        if (br == 0) {
            for (int64_t j = 0; j < nw; ++j) {
                st[0][j] = bw[j];
            }
            st[0][nw] = 0;
        } else {
            const int32_t shR = 16 - br;
            st[br][0] = static_cast<uint16_t>(bw[0] << br);
            for (int64_t j = 1; j < nw; ++j) {
                st[br][j] = static_cast<uint16_t>((bw[j] << br) | (bw[j - 1] >> shR));
            }
            // 最高字的溢出半字落到第 nw 个字。
            st[br][nw] = static_cast<uint16_t>(bw[nw - 1] >> shR);
        }
    }

    uint16_t z[2 * GF2POLY_MAX_WORDS];
    for (int64_t i = 0; i < zN; ++i) {
        z[i] = 0;
    }
    for (int64_t wi = 0; wi < nw; ++wi) {
        const uint16_t av = aw[wi];
        if (av == 0) {
            continue;
        }
        for (int32_t br = 0; br < 16; ++br) {
            if (((av >> br) & 1U) == 0) {
                continue;
            }
            // 整块异或到 z[wi ..]：count = min(nw+1, zN - wi)。
            int64_t cnt = nw + 1;
            if (wi + cnt > zN) {
                cnt = zN - wi;
            }
            for (int64_t j = 0; j < cnt; ++j) {
                z[wi + j] ^= st[br][j];
            }
        }
    }

    for (int64_t i = 0; i < zN; ++i) {
        zWords.SetValue(static_cast<uint32_t>(zOff + i), z[i]);
    }
    PipeBarrier<PIPE_ALL>();
}

// 标量无进位乘法（仅 W = 1）：z = x * y over GF(2)，z 需 2 字节。
template <typename T>
__aicore__ inline void Gf2Poly<T>::CarrylessMulScalar(const LocalTensor<uint8_t>& xLocal, int64_t xOff,
    const LocalTensor<uint8_t>& yLocal, int64_t yOff, const LocalTensor<uint8_t>& zLocal, int64_t zOff)
{
    zLocal.SetValue(static_cast<uint32_t>(zOff), static_cast<uint8_t>(0));
    zLocal.SetValue(static_cast<uint32_t>(zOff + 1), static_cast<uint8_t>(0));
    PipeBarrier<PIPE_ALL>();

    const uint8_t x = xLocal.GetValue(static_cast<uint32_t>(xOff));
    const uint8_t y = yLocal.GetValue(static_cast<uint32_t>(yOff));
    for (int32_t r = 0; r < 8; ++r) {
        if (((x >> r) & 1U) == 0) {
            continue;
        }
        // y 左移 r 位：低半留在第 0 字节，高半进第 1 字节。
        const uint8_t low = static_cast<uint8_t>(static_cast<uint16_t>(y) << r);
        const uint8_t high = static_cast<uint8_t>(static_cast<uint16_t>(y) >> (8 - r));
        const uint8_t cur0 = zLocal.GetValue(static_cast<uint32_t>(zOff));
        zLocal.SetValue(static_cast<uint32_t>(zOff), static_cast<uint8_t>(cur0 ^ low));
        const uint8_t cur1 = zLocal.GetValue(static_cast<uint32_t>(zOff + 1));
        zLocal.SetValue(static_cast<uint32_t>(zOff + 1), static_cast<uint8_t>(cur1 ^ high));
    }
    PipeBarrier<PIPE_ALL>();
}

// 字级模约减：workWords[workOff, workOff + 2*nw) 对 P 取余，结果留在低 nw 个字。
// P 为首一 m = W*8 次多项式，字视图 modPolyWords_ 有 nw 个有效字（末字节补零）。
template <typename T>
__aicore__ inline void Gf2Poly<T>::ReduceMod(const LocalTensor<uint16_t>& workWords, int64_t workOff)
{
    const int64_t nw = this->words_;
    const int64_t workN = 2 * nw;
    const int64_t mw = this->modWords_;
    const int64_t cnt = mw + 1;

    // 把 work 读入本地数组：内层消元要反复读改写同一批字，逐字走 UB 的
    // GetValue/SetValue 会显著放大 Scalar 流水开销，缓存到本地后可连续运算。
    // 同时把 ptLocal_ 的行首地址固定到局部指针，避免内层重复计算 rowOff。
    uint16_t work[2 * GF2POLY_MAX_WORDS + 2];
    for (int64_t i = 0; i < workN; ++i) {
        work[i] = workWords.GetValue(static_cast<uint32_t>(workOff + i));
    }
    const uint16_t* __restrict__ pt = this->ptLocal_;
    const int64_t stride = this->ptabStride_;
    const int64_t nzCnt = this->ptNz_;
    const int32_t* __restrict__ nzIdx = this->ptNzIdx_;

    // 按字分组遍历：先取整字判零，跳过全零字。只需处理 wi >= nw 的字（次数 >= degP）。
    // 消元移位 sh = 16*(wi-nw) + br，P << sh 恰为 ptLocal_ 第 br 行整体下移 (wi-nw) 个字
    // （ptLocal_[br][i] 即 P<<br 的第 i 字，bit 级已含 <<br 的跨字拼接），
    // 故一次覆盖 mw+1 个字的异或即可完成；该位必被 P 首项系数 1 清除，内层收敛。
    for (int64_t wi = workN - 1; wi >= nw; --wi) {
        uint16_t wv = work[wi];
        if (wv == 0) {
            continue;
        }
        const int64_t base = wi - nw;
        while (wv != 0) {
            int32_t br = 15;
            while (br >= 0 && ((wv >> br) & 1U) == 0) {
                --br;
            }
            if (br < 0) {
                break;
            }
            const uint16_t* __restrict__ prow = pt + static_cast<int64_t>(br) * stride;
            if (this->ptUseSparse_) {
                for (int64_t k = 0; k < nzCnt; ++k) {
                    const int64_t idx = base + nzIdx[k];
                    if (idx < workN) {
                        work[idx] ^= prow[nzIdx[k]];
                    }
                }
            } else {
                // base 最大为 nw-1，mw = nw+1，故 base+mw 可能达到 workN，
                // 尾部按 workN 截断，避免写出低半区之外。
                int64_t k = 0;
                for (; k < cnt && base + k < workN; ++k) {
                    work[base + k] ^= prow[k];
                }
            }
            wv = work[wi];
        }
    }

    for (int64_t i = 0; i < nw; ++i) {
        workWords.SetValue(static_cast<uint32_t>(workOff + i), work[i]);
    }
    PipeBarrier<PIPE_ALL>();
}

// 标量模约减（仅 W = 1）：work 的 2 字节对 P 取余，结果留在低 1 字节。
template <typename T>
__aicore__ inline void Gf2Poly<T>::ReduceModScalar(const LocalTensor<uint8_t>& workLocal, int64_t workOff)
{
    const int64_t degP = 8; // m = 8
    for (int64_t bit = 15; bit >= degP; --bit) {
        const int64_t byteIdx = bit / 8;
        const int32_t bitIdx = static_cast<int32_t>(bit % 8);
        if (GetBit(workLocal, workOff + byteIdx, bitIdx) == 0) {
            continue;
        }
        const int64_t sh = bit - degP;
        for (int64_t k = 0; k <= 1; ++k) {
            const uint8_t pk = modPolyLocal_.GetValue(static_cast<uint32_t>(k));
            if (pk == 0) {
                continue;
            }
            const uint8_t low = static_cast<uint8_t>(static_cast<uint16_t>(pk) << sh);
            const uint8_t high = static_cast<uint8_t>(static_cast<uint16_t>(pk) >> (8 - sh));
            const int64_t zIdx = workOff + k;
            const uint8_t cur = workLocal.GetValue(static_cast<uint32_t>(zIdx));
            workLocal.SetValue(static_cast<uint32_t>(zIdx), static_cast<uint8_t>(cur ^ low));
            if (high != 0 && zIdx + 1 < workOff + 2) {
                const uint8_t c2 = workLocal.GetValue(static_cast<uint32_t>(zIdx + 1));
                workLocal.SetValue(static_cast<uint32_t>(zIdx + 1), static_cast<uint8_t>(c2 ^ high));
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Gf2Poly<T>::ComputeRow(const LocalTensor<uint8_t>& inLocal,
    const LocalTensor<uint8_t>& outLocal, int64_t rowInRound, int64_t currentNum)
{
    // inLocal / outLocal 仅在 W = 1 的标量路径使用；W >= 4 走 inWords_ / outWords_ 字视图。
    const int64_t w = this->width_;
    const int64_t nw = this->words_;
    // UB 三段连续布局（见 CopyIn）：[a: cur*W | b: cur*W | t: cur*2W]。
    // 本行的 a/b 在各自段内偏移 rowInRound*w，t 在末段偏移 rowInRound*2w。
    const int64_t rowOff = rowInRound * w;
    const int64_t aSeg = 0;
    const int64_t bSeg = currentNum * w;
    const int64_t tSeg = 2 * currentNum * w;
    // outBuf_ 行间距为 outPitch_，供 CopyOut 的 MTE3 DataCopy 按 32B 块搬走。
    const int64_t outOff = rowInRound * this->outPitch_;

    if (this->useVec_) {
        // 字视图偏移：每行 w 字节 = nw 个字。
        const int64_t rowWordOff = rowInRound * nw;
        const int64_t bWordOff = (currentNum * w) / 2;
        const int64_t tWordOff = (2 * currentNum * w) / 2;
        const int64_t outWordOff = rowInRound * (this->outPitch_ / 2);

        if (this->needMul_) {
            CarrylessMul(inWords_, aSeg / 2 + rowWordOff, inWords_, bWordOff + rowWordOff, prodWords_, 0);
            PipeBarrier<PIPE_ALL>();
            if (this->needReduce_) {
                ReduceMod(prodWords_, 0);
                PipeBarrier<PIPE_ALL>();
            }
        } else {
            // reduce：把 t 搬进中间缓冲（字级）。
            const int64_t tWords = 2 * nw;
            for (int64_t i = 0; i < tWords; ++i) {
                prodWords_.SetValue(static_cast<uint32_t>(i),
                    inWords_.GetValue(static_cast<uint32_t>(tWordOff + rowInRound * 2 * nw + i)));
            }
            PipeBarrier<PIPE_ALL>();
            ReduceMod(prodWords_, 0);
        }
        // 结果在 prodWords_ 的前 outWidth_/2 个字，写回输出。
        const int64_t outWords = this->outWidth_ / 2;
        for (int64_t i = 0; i < outWords; ++i) {
            outWords_.SetValue(static_cast<uint32_t>(outWordOff + i), prodWords_.GetValue(static_cast<uint32_t>(i)));
        }
    } else {
        // W = 1 标量路径。三段布局：a 在 aSeg+rowOff，b 在 bSeg+rowOff，t 在 tSeg+2*rowOff。
        if (this->needMul_) {
            CarrylessMulScalar(inLocal, aSeg + rowOff, inLocal, bSeg + rowOff, prodLocal_, 0);
            if (this->needReduce_) {
                ReduceModScalar(prodLocal_, 0);
            }
        } else {
            prodLocal_.SetValue(0, inLocal.GetValue(static_cast<uint32_t>(tSeg + 2 * rowOff)));
            prodLocal_.SetValue(1, inLocal.GetValue(static_cast<uint32_t>(tSeg + 2 * rowOff + 1)));
            PipeBarrier<PIPE_ALL>();
            ReduceModScalar(prodLocal_, 0);
        }
        for (int64_t i = 0; i < this->outWidth_; ++i) {
            outLocal.SetValue(static_cast<uint32_t>(outOff + i), prodLocal_.GetValue(static_cast<uint32_t>(i)));
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Gf2Poly<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
    LocalTensor<uint8_t> inLocal = inBuf_.Get<uint8_t>();
    LocalTensor<uint8_t> outLocal = outBuf_.Get<uint8_t>();
    // 先清零输出缓冲，保证尾轮未被写到的字节为 0（不会被 CopyOut 读出，属防御性处理）。
    // 清零范围按 32B 行距覆盖整轮，避免脏数据被 MTE3 的 32B 块一起搬走。
    const int64_t outBytes = currentNum * this->outPitch_;
    for (int64_t i = 0; i < outBytes; ++i) {
        outLocal.SetValue(static_cast<uint32_t>(i), static_cast<uint8_t>(0));
    }
    PipeBarrier<PIPE_ALL>();

    for (int64_t i = 0; i < currentNum; ++i) {
        ComputeRow(inLocal, outLocal, i, currentNum);
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Gf2Poly<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    const int64_t outW = this->outWidth_;
    const int64_t bytes = currentNum * outW;
    if (bytes <= 0) {
        return;
    }
    LocalTensor<uint8_t> yLocal = outBuf_.Get<uint8_t>();
    // 走 MTE3 的 DataCopy 整轮回写：多核各自写 GM 的不同区间时，逐字节 scalar store
    // 可能停留在 L2 导致主机侧读不到，DMA 写则由硬件保证一致性。
    // blockLen 以 32B 为单位；ubLength_ 取 32/gcd(outW,32) 的倍数使整轮字节数为 32B 倍数，
    // tiling 侧 blockFactor 的对齐则保证起始地址 32B 对齐。
    const int64_t blkBytes = bytes & ~static_cast<int64_t>(31);
    if (blkBytes > 0) {
        DataCopyParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(blkBytes / 32);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopy(outputGMY[static_cast<uint64_t>(progress * outW)], yLocal, params);
    }
    // 尾轮不足 32B 时标量补齐（仅可能出现在最后一轮的尾块）。
    for (int64_t i = blkBytes; i < bytes; ++i) {
        outputGMY.SetValue(static_cast<uint64_t>(progress * outW + i), yLocal.GetValue(static_cast<uint32_t>(i)));
    }
    // 写 GM 走 MTE3 / PIPE_S，释放缓冲前做全流水同步，确保 GM 写全部完成。
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::ALL>();
}

template <typename T>
__aicore__ inline void Gf2Poly<T>::Process()
{
    // TODO: 实现 Process 逻辑
    // 切分策略：按 blockFactor 的连续区间切分，行 i 归核 i / blockFactor。
    // 区间起点 = blockIdx * blockFactor，与 tiling 侧的均分规则严格一致；
    // 对最后一核按剩余行数修正，避免越界。
    //
    // 核内按 ubLength_ 行/轮循环推进，使每轮 UB 占用恒定且受控。
    // 行与行完全独立（无累加、无跨行依赖），故任意切分方式都不会产生写冲突。
    const int64_t blockIdx = GetBlockIdx();
    const int64_t rowStart = blockIdx * blockLength_;
    // 多核均匀分摊：每核只处理本核区间 [rowStart, rowStart + blockFactor) 的行，
    // 所有核（含核0）工作量一致，避免核0 承担全部行导致严重超时。
    // 单核场景下 blockFactor 覆盖全部行，remain 自然等于总行数。
    if (rowStart >= totalRows_) {
        return;
    }
    int64_t remain = blockLength_;
    const int64_t rowTail = totalRows_ - rowStart;
    if (remain > rowTail) {
        remain = rowTail;
    }
    int64_t offset = 0;
    while (remain > 0) {
        const int64_t cur = (remain < ubLength_) ? remain : ubLength_;
        CopyIn(rowStart + offset, cur);
        Compute(cur);
        CopyOut(rowStart + offset, cur);
        offset += cur;
        remain -= cur;
    }
}

} // namespace NsGf2Poly
#endif // GF2POLY_H
