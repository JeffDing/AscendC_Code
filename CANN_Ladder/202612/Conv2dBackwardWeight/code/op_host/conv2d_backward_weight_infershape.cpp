/*!
 * \file conv2d_backward_weight_infershape.cpp
 * \brief Conv2dBackwardWeight 算子形状推导实现
 *
 * 输出 grad_weight 形状 = (C_out, C_in, kernel_h, kernel_w)：
 *   C_out     = grad_output 的第 1 维
 *   C_in      = x 的第 1 维
 *   kernel_h  = 属性 kernel_h
 *   kernel_w  = 属性 kernel_w
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeConv2dBackwardWeight(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* goShape = context->GetInputShape(1);
    if (xShape == nullptr || goShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    int64_t C_in = (xShape->GetDimNum() >= 2) ? xShape->GetDim(1) : 1;
    int64_t C_out = (goShape->GetDimNum() >= 2) ? goShape->GetDim(1) : 1;

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    int64_t kernel_h = 1, kernel_w = 1;
    if (attrs != nullptr) {
        const int64_t* pH = attrs->GetInt(0);
        const int64_t* pW = attrs->GetInt(1);
        if (pH != nullptr) kernel_h = *pH;
        if (pW != nullptr) kernel_w = *pW;
    }
    if (kernel_h <= 0) kernel_h = 1;
    if (kernel_w <= 0) kernel_w = 1;

    gert::Shape outShape = {C_out, C_in, kernel_h, kernel_w};

    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = outShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Conv2dBackwardWeight).InferShape(InferShapeConv2dBackwardWeight);

}  // namespace ops