/*!
 * \file less_equal_infershape.cpp
 * \brief LessEqual 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

// 两个输入逐元素比较，输出 shape 为两者广播后的 shape
static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    const gert::Shape* x1Shape = context->GetInputShape(0);
    const gert::Shape* x2Shape = context->GetInputShape(1);
    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (x1Shape == nullptr || x2Shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    size_t x1DimNum = x1Shape->GetDimNum();
    size_t x2DimNum = x2Shape->GetDimNum();
    size_t outDimNum = (x1DimNum > x2DimNum) ? x1DimNum : x2DimNum;
    yShape->SetDimNum(outDimNum);

    for (size_t i = 0; i < outDimNum; i++) {
        int64_t x1Dim = 1;
        int64_t x2Dim = 1;
        if (i >= outDimNum - x1DimNum) {
            x1Dim = x1Shape->GetDim(i - (outDimNum - x1DimNum));
        }
        if (i >= outDimNum - x2DimNum) {
            x2Dim = x2Shape->GetDim(i - (outDimNum - x2DimNum));
        }
        if (x1Dim != x2Dim && x1Dim != 1 && x2Dim != 1) {
            return ge::GRAPH_FAILED;
        }
        int64_t outDim = (x1Dim > x2Dim) ? x1Dim : x2Dim;
        yShape->SetDim(i, outDim);
    }

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);

} // namespace ops
