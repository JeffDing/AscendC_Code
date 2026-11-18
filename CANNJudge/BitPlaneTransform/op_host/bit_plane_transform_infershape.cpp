/*!
 * \file bit_plane_transform_infershape.cpp
 * \brief BitPlaneTransform 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

// 位平面变换的语义（与 samples/reference.py 对齐）：
//   1) direction == "transpose"：输入 x 为 [N, C]，输出 y 为 [G, 8*C, 4]，
//      其中 G = ceil(N/32)，C ∈ {1, 4, 8, 16, 32}，n 必须为 -1。
//   2) direction == "inverse"：输入 x 为 [G, 8*C, 4]，输出 y 为 [n, C]，
//      其中 n 必须满足 1 <= n <= 2^20 且 G = ceil(n/32)，C = (8*C)/8。
// 输出 shape 只依赖输入 shape 与两个标量属性 direction / n，无需访存。
static const int64_t BIT_PLANE_MAX_N = 1LL << 20; // N 与 n 的上限 2^20
static const int64_t BIT_PLANE_GROUP = 32;        // 每组固定 32 行

// 从属性表中读取 direction（字符串）与 n（整型）。attr 未实例化或缺失时返回 nullptr。
static const char* GetDirectionAttr(const gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return nullptr;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() < 1) {
        return nullptr;
    }
    return attrs->GetStr(0);
}

static const int64_t* GetNAttr(const gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return nullptr;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() < 2) {
        return nullptr;
    }
    return attrs->GetInt(1);
}

static bool IsValidChannel(int64_t c)
{
    return c == 1 || c == 4 || c == 8 || c == 16 || c == 32;
}

static ge::graphStatus InferShapeBitPlaneTransform(gert::InferShapeContext* context)
{
    // TODO: 实现形状推导逻辑
    const gert::Shape* input_shape = (1 > 0) ? context->GetInputShape(0) : nullptr;
    // 注意：无输入算子时 input_shape 为 nullptr，需在此处手动设置输出 shape
    if (input_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* output_shape = context->GetOutputShape(0);
    if (output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 读取属性；缺失时按算子定义默认值 direction="transpose"、n=-1 处理。
    const char* direction = GetDirectionAttr(context);
    if (direction == nullptr) {
        direction = "transpose";
    }
    const int64_t* nPtr = GetNAttr(context);
    const int64_t n = (nPtr == nullptr) ? -1 : *nPtr;

    if (input_shape->GetDimNum() == 2 && strcmp(direction, "transpose") == 0) {
        // transpose: [N, C] -> [ceil(N/32), 8*C, 4]
        const int64_t N = input_shape->GetDim(0);
        const int64_t C = input_shape->GetDim(1);
        if (n != -1 || N < 1 || N > BIT_PLANE_MAX_N || !IsValidChannel(C)) {
            return ge::GRAPH_FAILED;
        }
        const int64_t G = (N + BIT_PLANE_GROUP - 1) / BIT_PLANE_GROUP;
        output_shape->SetDimNum(3);
        output_shape->SetDim(0, G);
        output_shape->SetDim(1, 8 * C);
        output_shape->SetDim(2, 4);
        return ge::GRAPH_SUCCESS;
    }

    if (input_shape->GetDimNum() == 3 && strcmp(direction, "inverse") == 0) {
        // inverse: [G, 8*C, 4] -> [n, C]
        const int64_t G = input_shape->GetDim(0);
        const int64_t Q = input_shape->GetDim(1);
        const int64_t four = input_shape->GetDim(2);
        if (four != 4 || (Q % 8) != 0) {
            return ge::GRAPH_FAILED;
        }
        const int64_t C = Q / 8;
        if (!IsValidChannel(C)) {
            return ge::GRAPH_FAILED;
        }
        if (n < 1 || n > BIT_PLANE_MAX_N || G != (n + BIT_PLANE_GROUP - 1) / BIT_PLANE_GROUP) {
            return ge::GRAPH_FAILED;
        }
        output_shape->SetDimNum(2);
        output_shape->SetDim(0, n);
        output_shape->SetDim(1, C);
        return ge::GRAPH_SUCCESS;
    }

    return ge::GRAPH_FAILED;
}

IMPL_OP_INFERSHAPE(BitPlaneTransform).InferShape(InferShapeBitPlaneTransform);

} // namespace ops
