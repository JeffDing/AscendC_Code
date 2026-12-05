/*!
 * \file dot_infershape.cpp
 * \brief Dot 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeDot(gert::InferShapeContext* context)
{
    // 点积输出为标量：shape [1]
    for (size_t i = 0; i < 1; i++) {
        gert::Shape* output_shape = context->GetOutputShape(i);
        if (output_shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *output_shape = gert::Shape({1});
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Dot).InferShape(InferShapeDot);

} // namespace ops
