/*!
 * \file poisson_nll_loss_infershape.cpp
 * \brief PoissonNllLoss 算子形状推导实现
 */

#include <cstring>

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/runtime_attrs.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapePoissonNllLoss(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // reduction 属性决定输出 shape：none 同输入；sum/mean 为 [1]（默认 mean）
    const char* reduction = "mean";
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const char* p = attrs->GetStr(3);
        if (p != nullptr) {
            reduction = p;
        }
    }
    if (std::strcmp(reduction, "none") == 0) {
        *outputShape = *inputShape;
    } else {
        *outputShape = gert::Shape({1});
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(PoissonNllLoss).InferShape(InferShapePoissonNllLoss);

} // namespace ops
