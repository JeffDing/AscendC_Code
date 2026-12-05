/*!
 * \file bessel_i0e.h
 * \brief BesselI0e 算子 kernel 类定义
 *
 * BesselI0e: y = e^{-|x|} * I0(x)，统一在 fp32 域计算（half/bfloat16_t 先升位）。
 * 分段逼近（|x|=3.75 处连续，A&S 9.8）：
 *   段 1（|x| <= 3.75）：I0 的 t^2 偶多项式（6 系数，绝对误差 <= 1.6e-7）乘 e^{-|x|}
 *   段 2（|x| >  3.75）：y = h(t) * rsqrt(2*pi*|x|)，t = 3.75/|x|
 *       h(t) 为 7 阶拟合多项式（最大相对误差 ~7e-7），h(0)=1
 *       rsqrt 加一次 Newton 迭代（r = r*(3 - v*r^2)/2），消除查表近似误差
 * 特殊值行为：
 *   x=0/-0.0: Abs=0，段 1，poly(0)=1，输出 1.0
 *   x=+inf/-inf: a 钳制为 1e30，t=0，h(0)=1，rsqrt(6.28e30)≈4e-16，输出≈0
 *   x=NaN: Compare(NaN>3.75)=false 走段 1，poly(NaN)=NaN，输出 NaN
 *   次正规数: a≈0，输出≈1.0
 */

#ifndef BESSELI0E_H
#define BESSELI0E_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "bessel_i0e_tiling_data.h"
#include "bessel_i0e_tiling_key.h"

namespace NsBesselI0e {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

// 段 1：I0 的偶多项式系数（A&S 9.8.1，s = t^2, t = a/3.75）
// I0 = 1 + s*(3.5156229 + s*(3.0899421 + s*(1.2067492 + s*(0.2659732 + s*(0.0360768 + s*0.0045813)))))
constexpr float I0_C0 = 0.0045813f;
constexpr float I0_C1 = 0.0360768f;
constexpr float I0_C2 = 0.2659732f;
constexpr float I0_C3 = 1.2067492f;
constexpr float I0_C4 = 3.0899421f;
constexpr float I0_C5 = 3.5156229f;

// 段 2：h(t) 拟合系数（deg 7），y = h(t) * rsqrt(2*pi*a)，t = 3.75/a
constexpr float H_C0 = -0.00156841509f;
constexpr float H_C1 = 0.000417204603f;
constexpr float H_C2 = 0.00545081962f;
constexpr float H_C3 = -0.00487801246f;
constexpr float H_C4 = 0.00359864999f;
constexpr float H_C5 = 0.00460780645f;
constexpr float H_C6 = 0.0333601236f;
constexpr float H_C7 = 0.999999583f;

constexpr float SPLIT = 3.75f;
constexpr float INV_SPLIT = 1.0f / 3.75f;   // 0.26666668f
constexpr float TWO_PI = 6.2831855f;
constexpr float A_CLAMP = 1e30f;            // 防 inf 的 Newton NaN

// 输入升位到 fp32：half/bfloat16_t 用 Cast
template <typename T>
__aicore__ inline void UpCast(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t n)
{
    Cast(dst, src, RoundMode::CAST_NONE, static_cast<uint32_t>(n));
}

// float 特化：Muls 按位复制（保留 -0/NaN/Inf 语义）
template <>
__aicore__ inline void UpCast<float>(const LocalTensor<float>& dst, const LocalTensor<float>& src, int64_t n)
{
    Muls(dst, src, 1.0f, static_cast<uint32_t>(n));
}

// 结果写回：fp32 直接按位复制（保留 -0/NaN/Inf 语义）
template <typename T>
__aicore__ inline void WriteResult(const LocalTensor<T>& yLocal, const LocalTensor<float>& yFp32, int64_t n)
{
    Cast(yLocal, yFp32, RoundMode::CAST_RINT, static_cast<uint32_t>(n));
}

template <>
__aicore__ inline void WriteResult<float>(const LocalTensor<float>& yLocal, const LocalTensor<float>& yFp32, int64_t n)
{
    Muls(yLocal, yFp32, 1.0f, static_cast<uint32_t>(n));
}

template <typename T>
class BesselI0e {
public:
    __aicore__ inline BesselI0e(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const BesselI0eTilingData* tilingData);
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

    // fp32 域计算临时缓冲
    TBuf<TPosition::VECCALC> xOrigBuf;  // 原始输入（fp32），段 2 复用为 Newton 临时
    TBuf<TPosition::VECCALC> aBuf;      // |x|（段 2 复用为 2*pi*|x|）
    TBuf<TPosition::VECCALC> w1Buf;     // 段 1: t -> I0 -> y1（保留）
    TBuf<TPosition::VECCALC> w2Buf;     // 段 1: s -> e^-a；段 2: t -> h -> y2（保留）
    TBuf<TPosition::VECCALC> w3Buf;     // 段 2: t -> rsqrt/Newton
    TBuf<TPosition::VECCALC> cSplitBuf; // 常量 3.75（全填充）
    TBuf<TPosition::VECCALC> cClampBuf; // 常量 1e30（全填充）
    TBuf<TPosition::VECCALC> cmpMaskBuf; // Compare 输出 uint8 mask

    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 0;
    int64_t ubFactor_ = 0;
};

template <typename T>
__aicore__ inline void BesselI0e<T>::Init(GM_ADDR x, GM_ADDR y, const BesselI0eTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockFactor_ = tilingData->blockFactor;
    ubFactor_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer((__gm__ T*)x);
    outputGMY.SetGlobalBuffer((__gm__ T*)y);

    // Compare/Select 的 count 需 64 对齐（256B），缓冲按 max(ubFactor, 64) 分配保证不越界
    int64_t calcNum = ubFactor_ < 64 ? 64 : ubFactor_;

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe.InitBuffer(xOrigBuf, calcNum * sizeof(float));
    pipe.InitBuffer(aBuf, calcNum * sizeof(float));
    pipe.InitBuffer(w1Buf, calcNum * sizeof(float));
    pipe.InitBuffer(w2Buf, calcNum * sizeof(float));
    pipe.InitBuffer(w3Buf, calcNum * sizeof(float));
    pipe.InitBuffer(cSplitBuf, calcNum * sizeof(float));
    pipe.InitBuffer(cClampBuf, calcNum * sizeof(float));
    pipe.InitBuffer(cmpMaskBuf, calcNum * sizeof(uint8_t));
}

template <typename T>
__aicore__ inline void BesselI0e<T>::Process()
{
    int64_t startIdx = static_cast<int64_t>(GetBlockIdx()) * blockFactor_;
    if (startIdx >= totalNum_) {
        return;
    }
    // 常量一次性填充，循环内复用（填满整个缓冲，避免对齐区域读未初始化）
    int64_t calcNum = ubFactor_ < 64 ? 64 : ubFactor_;
    LocalTensor<float> cSplit = cSplitBuf.Get<float>();
    LocalTensor<float> cClamp = cClampBuf.Get<float>();
    Duplicate(cSplit, SPLIT, static_cast<uint32_t>(calcNum));
    Duplicate(cClamp, A_CLAMP, static_cast<uint32_t>(calcNum));
    int64_t realNum = blockFactor_;
    if (startIdx + realNum > totalNum_) {
        realNum = totalNum_ - startIdx;
    }
    for (int64_t offset = 0; offset < realNum; offset += ubFactor_) {
        int64_t currentNum = (realNum - offset < ubFactor_) ? (realNum - offset) : ubFactor_;
        CopyIn(startIdx + offset, currentNum);
        Compute(currentNum);
        CopyOut(startIdx + offset, currentNum);
    }
}

template <typename T>
__aicore__ inline void BesselI0e<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[progress], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void BesselI0e<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> xOrig = xOrigBuf.Get<float>();
    LocalTensor<float> a = aBuf.Get<float>();
    LocalTensor<float> w1 = w1Buf.Get<float>();
    LocalTensor<float> w2 = w2Buf.Get<float>();
    LocalTensor<float> w3 = w3Buf.Get<float>();
    LocalTensor<float> cSplit = cSplitBuf.Get<float>();
    LocalTensor<float> cClamp = cClampBuf.Get<float>();
    LocalTensor<uint8_t> cmpMask = cmpMaskBuf.Get<uint8_t>();
    uint32_t n = static_cast<uint32_t>(currentNum);
    // Compare 要求 256B 对齐（64 元素）
    uint32_t nc = static_cast<uint32_t>(((currentNum + 63) / 64) * 64);

    UpCast(xOrig, xLocal, currentNum);  // xOrig = fp32(x)
    Abs(a, xOrig, n);                   // a = |x|
    Min(a, a, cClamp, n);               // a = min(a, 1e30)（防 inf 的 Newton NaN）
    // mask = (a > 3.75)
    Compare(cmpMask, a, cSplit, CMPMODE::GT, nc);

    // ---- 段 1（a <= 3.75）：y1 = e^{-a} * I0(a) ----
    Muls(w1, a, INV_SPLIT, n);          // t = a/3.75
    Mul(w2, w1, w1, n);                 // s = t^2
    Muls(w1, w2, I0_C0, n);             // r = C0*s
    Adds(w1, w1, I0_C1, n);
    Mul(w1, w1, w2, n);
    Adds(w1, w1, I0_C2, n);
    Mul(w1, w1, w2, n);
    Adds(w1, w1, I0_C3, n);
    Mul(w1, w1, w2, n);
    Adds(w1, w1, I0_C4, n);
    Mul(w1, w1, w2, n);
    Adds(w1, w1, I0_C5, n);
    Mul(w1, w1, w2, n);
    Adds(w1, w1, 1.0f, n);              // I0(a)（w1）
    Muls(w2, a, -1.0f, n);              // -a
    Exp(w2, w2, n);                     // e^{-a}
    Mul(w1, w1, w2, n);                 // y1 = I0 * e^{-a}（w1，保留）

    // ---- 段 2（a > 3.75）：y2 = h(t) * rsqrt(2*pi*a)，t = 3.75/a ----
    Div(w3, cSplit, a, n);              // t = 3.75/a（w3）
    Muls(w2, w3, H_C0, n);              // h 的 Horner（乘数 w3）
    Adds(w2, w2, H_C1, n);
    Mul(w2, w2, w3, n);
    Adds(w2, w2, H_C2, n);
    Mul(w2, w2, w3, n);
    Adds(w2, w2, H_C3, n);
    Mul(w2, w2, w3, n);
    Adds(w2, w2, H_C4, n);
    Mul(w2, w2, w3, n);
    Adds(w2, w2, H_C5, n);
    Mul(w2, w2, w3, n);
    Adds(w2, w2, H_C6, n);
    Mul(w2, w2, w3, n);
    Adds(w2, w2, H_C7, n);              // h(t)（w2）
    Muls(a, a, TWO_PI, n);              // v = 2*pi*a（aBuf 复用）
    Rsqrt(w3, a, n);                    // r = 1/sqrt(v)（w3，t 已死可覆盖）
    // Newton: r = r*(3 - v*r^2)/2
    Mul(xOrig, w3, w3, n);              // r^2
    Mul(xOrig, xOrig, a, n);            // v*r^2
    Muls(xOrig, xOrig, -0.5f, n);
    Adds(xOrig, xOrig, 1.5f, n);        // (3 - v*r^2)/2
    Mul(w3, w3, xOrig, n);              // r（w3）
    Mul(w2, w2, w3, n);                 // y2 = h * r（w2，保留）

    // ---- 选择：mask=1（a>3.75）选 y2，mask=0 选 y1 ----
    Select(w3, cmpMask, w2, w1, SELMODE::VSEL_TENSOR_TENSOR_MODE, nc);
    WriteResult(yLocal, w3, currentNum);

    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue<T>(yLocal);
}

template <typename T>
__aicore__ inline void BesselI0e<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

} // namespace NsBesselI0e
#endif // BESSELI0E_H
