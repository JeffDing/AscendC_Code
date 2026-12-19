/*!
 * \file big_int_add_sub_infershape.cpp
 * \brief BigIntAddSub 算子形状推导实现
 *
 * 输出比输入多一个字：最后一维 L -> L+1，用于容纳有符号和/差的符号扩展与进位。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeBigIntAddSub(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape outShape = *inputShape;
    int64_t dimNum = outShape.GetDimNum();
    if (dimNum == 0) {
        outShape = gert::Shape({2});
    } else {
        outShape.SetDim(dimNum - 1, outShape.GetDim(dimNum - 1) + 1);
    }

    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = outShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BigIntAddSub).InferShape(InferShapeBigIntAddSub);

}  // namespace ops