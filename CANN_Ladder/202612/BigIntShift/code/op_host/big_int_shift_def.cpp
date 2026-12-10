/*!
 * \file big_int_shift_def.cpp
 * \brief BigIntShift 算子定义
 */
#include "register/op_def_registry.h"

namespace ops {
class BigIntShift : public OpDef {
public:
    explicit BigIntShift(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("shift")
            .Int();
        this->Attr("direction")
            .AttrType(OPTIONAL)
            .String("left");
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(BigIntShift);
} // namespace ops
