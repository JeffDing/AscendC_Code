#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "poisson_nll_loss_tiling_data.h"

namespace PoissonNllLossUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "PoissonNllLoss";

struct PoissonNllLossTestParam {
    std::string caseName;
    std::initializer_list<int64_t> input_xShape;
    ge::DataType input_xDtype;
    ge::Format input_xFormat;
    std::initializer_list<int64_t> targetShape;
    ge::DataType targetDtype;
    ge::Format targetFormat;
    std::initializer_list<int64_t> lossShape;
    ge::DataType lossDtype;
    ge::Format lossFormat;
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
//   expectTilingKey:  参考 op_kernel/poisson_nll_loss_tiling_key.h 和 op_host/poisson_nll_loss_tiling.cpp 中 tilingKey 的逻辑
//   expectTilingData: 参考 op_host/poisson_nll_loss_tiling.cpp 中 TilingData 各字段的赋值
//   expectWorkspaces: 参考 op_host/poisson_nll_loss_tiling.cpp 中 GetWorkspaceSize 的逻辑
static PoissonNllLossTestParam testCases[] = {
    {"poisson_nll_loss_0", {4}, ge::DT_FLOAT16, ge::FORMAT_ND, {4}, ge::DT_FLOAT16, ge::FORMAT_ND, {4}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class PoissonNllLossTilingTest : public testing::TestWithParam<PoissonNllLossTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "PoissonNllLossTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "PoissonNllLossTilingTest TearDown." << std::endl;
    }
};

struct PoissonNllLossCompileInfo {} compileInfo;

static void TestOneParamCase(const PoissonNllLossTestParam &param)
{
    gert::StorageShape input_xShape = {param.input_xShape, param.input_xShape};
    gert::StorageShape targetShape = {param.targetShape, param.targetShape};
    gert::StorageShape lossShape = {param.lossShape, param.lossShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{input_xShape, param.input_xDtype, param.input_xFormat},
        {targetShape, param.targetDtype, param.targetFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{lossShape, param.lossDtype, param.lossFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("log_input", Ops::Math::AnyValue::CreateFrom<bool>(false)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("full", Ops::Math::AnyValue::CreateFrom<bool>(false)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("eps", Ops::Math::AnyValue::CreateFrom<float>(1e-06f)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("reduction", Ops::Math::AnyValue::CreateFrom<std::string>("none")));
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

TEST_P(PoissonNllLossTilingTest, tiling_test)
{
    const PoissonNllLossTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    PoissonNllLossTilingTests,
    PoissonNllLossTilingTest,
    testing::ValuesIn(testCases));

}
