#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "addcmul_tiling_data.h"

namespace AddcmulUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Addcmul";

struct AddcmulTestParam {
    std::string caseName;
    std::initializer_list<int64_t> inputShape;
    ge::DataType inputDtype;
    ge::Format inputFormat;
    std::initializer_list<int64_t> x1Shape;
    ge::DataType x1Dtype;
    ge::Format x1Format;
    std::initializer_list<int64_t> x2Shape;
    ge::DataType x2Dtype;
    ge::Format x2Format;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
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
//   expectTilingKey:  参考 op_kernel/addcmul_tiling_key.h 和 op_host/addcmul_tiling.cpp 中 tilingKey 的逻辑
//   expectTilingData: 参考 op_host/addcmul_tiling.cpp 中 TilingData 各字段的赋值
//   expectWorkspaces: 参考 op_host/addcmul_tiling.cpp 中 GetWorkspaceSize 的逻辑
static AddcmulTestParam testCases[] = {
    {"addcmul_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class AddcmulTilingTest : public testing::TestWithParam<AddcmulTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "AddcmulTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "AddcmulTilingTest TearDown." << std::endl;
    }
};

struct AddcmulCompileInfo {} compileInfo;

static void TestOneParamCase(const AddcmulTestParam &param)
{
    gert::StorageShape inputShape = {param.inputShape, param.inputShape};
    gert::StorageShape x1Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape x2Shape = {param.x2Shape, param.x2Shape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{inputShape, param.inputDtype, param.inputFormat},
        {x1Shape, param.x1Dtype, param.x1Format},
        {x2Shape, param.x2Dtype, param.x2Format}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("value", Ops::Math::AnyValue::CreateFrom<float>(0.5)));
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

TEST_P(AddcmulTilingTest, tiling_test)
{
    const AddcmulTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    AddcmulTilingTests,
    AddcmulTilingTest,
    testing::ValuesIn(testCases));

}
