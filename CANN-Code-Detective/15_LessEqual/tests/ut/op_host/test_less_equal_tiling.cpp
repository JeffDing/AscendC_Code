#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "less_equal_tiling_data.h"

namespace LessEqualUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "LessEqual";

struct LessEqualTestParam {
    std::string caseName;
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
//   expectTilingKey:  参考 op_kernel/less_equal_tiling_key.h 和 op_host/less_equal_tiling.cpp 中 tilingKey 的逻辑
//   expectTilingData: 参考 op_host/less_equal_tiling.cpp 中 TilingData 各字段的赋值
//   expectWorkspaces: 参考 op_host/less_equal_tiling.cpp 中 GetWorkspaceSize 的逻辑
static LessEqualTestParam testCases[] = {
    {"less_equal_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_BOOL, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class LessEqualTilingTest : public testing::TestWithParam<LessEqualTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "LessEqualTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "LessEqualTilingTest TearDown." << std::endl;
    }
};

struct LessEqualCompileInfo {} compileInfo;

static void TestOneParamCase(const LessEqualTestParam &param)
{
    gert::StorageShape x1Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape x2Shape = {param.x2Shape, param.x2Shape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{x1Shape, param.x1Dtype, param.x1Format},
        {x2Shape, param.x2Dtype, param.x2Format}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;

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

TEST_P(LessEqualTilingTest, tiling_test)
{
    const LessEqualTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    LessEqualTilingTests,
    LessEqualTilingTest,
    testing::ValuesIn(testCases));

}
