/*!
 * \file clip_by_value_infershape.cpp
 * \brief ClipByValue 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* context)
{
    // TODO: 实现形状推导逻辑
    // 输出 y 的形状与输入 x 的形状一致（逐元素裁剪，clip_value_min/clip_value_max 广播到 x 的形状）
    const gert::Shape* input_shape = context->GetInputShape(0);
    // 注意：无输入算子时 input_shape 为 nullptr，需在此处手动设置输出 shape

    gert::Shape* output_shape = context->GetOutputShape(0);
    if (output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (input_shape != nullptr) {
        *output_shape = *input_shape;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);

} // namespace ops