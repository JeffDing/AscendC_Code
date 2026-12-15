/*!
 * \file fused_matmul_sigmoid_mul_infershape.cpp
 * \brief FusedMatmulSigmoidMul 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeFusedMatmulSigmoidMul(gert::InferShapeContext* context)
{
    // y 与 attention 形状完全一致：(M, N, D)
    const gert::Shape* attentionShape = context->GetInputShape(2);
    if (attentionShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = *attentionShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedMatmulSigmoidMul).InferShape(InferShapeFusedMatmulSigmoidMul);

} // namespace ops
