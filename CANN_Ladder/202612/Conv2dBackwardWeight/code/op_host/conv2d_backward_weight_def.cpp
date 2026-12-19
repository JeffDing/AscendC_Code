/*!
 * \file conv2d_backward_weight_def.cpp
 * \brief Conv2dBackwardWeight 算子定义
 */
#include "register/op_def_registry.h"

namespace ops {
class Conv2dBackwardWeight : public OpDef {
public:
    explicit Conv2dBackwardWeight(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("grad_output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("grad_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("kernel_h")
            .Int();
        this->Attr("kernel_w")
            .Int();
        this->Attr("stride")
            .AttrType(OPTIONAL)
            .Int(1);
        this->Attr("padding")
            .AttrType(OPTIONAL)
            .Int(0);
        this->Attr("dilation")
            .AttrType(OPTIONAL)
            .Int(1);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(Conv2dBackwardWeight);
} // namespace ops
