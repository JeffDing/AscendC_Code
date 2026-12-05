/*!
 * \file gf2_poly_infershape.cpp
 * \brief Gf2Poly 算子形状推导实现
 */

#include <cstring>

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

// 算子语义（与 samples/reference.py 对齐）：
//   a、b 为 [N, W]，t 为 [N, 2W]，mod_poly 为 [W+1]，y 为 [N, W] 或 [N, 2W]
// 其中 W = m / 8，m ∈ {8, 32, 64, 128, 256} 即 W ∈ {1, 4, 8, 16, 32}。
// 输出宽度由 mode 决定：mul 输出完整乘积 2W 字节，reduce / mul_reduce 输出约减后的 W 字节。
static constexpr int64_t GF2POLY_MAX_N = 1LL << 20; // N 的上限 2^20

static const gert::Shape g_vec_1_shape = {1};

// 动态 shape 场景下 dim0 可能为 -1（未知），推导时无法参与合法性校验，统一折叠为 1。
static inline const gert::Shape& EnsureNotScalarInfer(const gert::Shape* in_shape)
{
    if (in_shape == nullptr || in_shape->GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return *in_shape;
}

// 校验 W 是否为题目规定的合法位宽（m/8），同时给出 a 输入的第二维。
static bool IsValidWidth(int64_t w)
{
    return w == 1 || w == 4 || w == 8 || w == 16 || w == 32;
}

// 从属性表读取 m 与 mode；属性未实例化时返回 nullptr，由调用方按默认值处理。
static const int64_t* GetMAttr(const gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return nullptr;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() < 1) {
        return nullptr;
    }
    return attrs->GetInt(0);
}

static const char* GetModeAttr(const gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return nullptr;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() < 2) {
        return nullptr;
    }
    return attrs->GetStr(1);
}

static ge::graphStatus InferShapeGf2Poly(gert::InferShapeContext* context)
{
    // TODO: 实现形状推导逻辑
    const gert::Shape* input_shape = (1 > 0) ? context->GetInputShape(0) : nullptr;
    // 注意：无输入算子时 input_shape 为 nullptr，需在此处手动设置输出 shape
    if (input_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // a、b、t 三个输入形状一致（同为 [N, w] 或 t 为 [N, 2w]），任取 a 的 shape 即可。
    const gert::Shape& a_shape = EnsureNotScalarInfer(input_shape);
    if (a_shape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* output_shape = context->GetOutputShape(0);
    if (output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const int64_t* mPtr = GetMAttr(context);
    if (mPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t m = *mPtr;
    const int64_t w = m / 8;
    if (!IsValidWidth(w)) {
        return ge::GRAPH_FAILED;
    }

    const char* mode = GetModeAttr(context);
    if (mode == nullptr) {
        mode = "mul_reduce";
    }
    // mul 输出完整乘积 2W 字节，其余两种模式输出约减后的 W 字节。
    int64_t outW = w;
    if (strcmp(mode, "mul") == 0) {
        outW = 2 * w;
    } else if (strcmp(mode, "reduce") != 0 && strcmp(mode, "mul_reduce") != 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t n = a_shape.GetDim(0);
    if (n < 1 || n > GF2POLY_MAX_N) {
        return ge::GRAPH_FAILED;
    }
    if (a_shape.GetDim(1) != w) {
        return ge::GRAPH_FAILED;
    }

    output_shape->SetDimNum(2);
    output_shape->SetDim(0, n);
    output_shape->SetDim(1, outW);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Gf2Poly).InferShape(InferShapeGf2Poly);

} // namespace ops
