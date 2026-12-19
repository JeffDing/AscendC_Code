#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "conv2d_backward_weight_tiling_data.h"

namespace Conv2dBackwardWeightUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Conv2dBackwardWeight";

struct Conv2dBackwardWeightTestParam {
    std::string caseName;
    std::initializer_list<int64_t> xShape;
    ge::DataType xDtype;
    ge::Format xFormat;
    std::initializer_list<int64_t> grad_outputShape;
    ge::DataType grad_outputDtype;
    ge::Format grad_outputFormat;
    std::initializer_list<int64_t> grad_weightShape;
    ge::DataType grad_weightDtype;
    ge::Format grad_weightFormat;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// TODO: 以下期望值基于初始模板实现，修改 tiling 逻辑后请更新：
//   expectTilingKey:  参考 op_kernel/conv2d_backward_weight_tiling_key.h 和 op_host/conv2d_backward_weight_tiling.cpp 中 tilingKey 的逻辑
//   expectTilingData: 参考 op_host/conv2d_backward_weight_tiling.cpp 中 TilingData 各字段的赋值
//   expectWorkspaces: 参考 op_host/conv2d_backward_weight_tiling.cpp 中 GetWorkspaceSize 的逻辑
static Conv2dBackwardWeightTestParam testCases[] = {
    {"conv2d_backward_weight_0", {1, 4, 8, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {1, 4, 6, 6}, ge::DT_FLOAT, ge::FORMAT_ND, {4, 4, 3, 3}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class Conv2dBackwardWeightTilingTest : public testing::TestWithParam<Conv2dBackwardWeightTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "Conv2dBackwardWeightTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "Conv2dBackwardWeightTilingTest TearDown." << std::endl;
    }
};

struct Conv2dBackwardWeightCompileInfo {} compileInfo;

static void TestOneParamCase(const Conv2dBackwardWeightTestParam &param)
{
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape grad_outputShape = {param.grad_outputShape, param.grad_outputShape};
    gert::StorageShape grad_weightShape = {param.grad_weightShape, param.grad_weightShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat},
        {grad_outputShape, param.grad_outputDtype, param.grad_outputFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{grad_weightShape, param.grad_weightDtype, param.grad_weightFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("kernel_h", Ops::Math::AnyValue::CreateFrom<int64_t>(3)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("kernel_w", Ops::Math::AnyValue::CreateFrom<int64_t>(3)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("padding", Ops::Math::AnyValue::CreateFrom<int64_t>(0)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("dilation", Ops::Math::AnyValue::CreateFrom<int64_t>(1)));
    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        param.maxAIVNum,
        param.ubSize,
        param.tilingDataMaxSize);
    ExecuteTestCase(tilingContextPara, param.status, param.expectTilingKey,
                    param.expectTilingData, param.expectWorkspaces);
}

TEST_P(Conv2dBackwardWeightTilingTest, tiling_test)
{
    const Conv2dBackwardWeightTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    Conv2dBackwardWeightTilingTests,
    Conv2dBackwardWeightTilingTest,
    testing::ValuesIn(testCases));

}
