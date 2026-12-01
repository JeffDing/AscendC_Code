#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "clip_by_value_tiling_data.h"

namespace ClipByValueUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "ClipByValue";

struct ClipByValueTestParam {
    std::string caseName;
    std::initializer_list<int64_t> xShape;
    ge::DataType xDtype;
    ge::Format xFormat;
    std::initializer_list<int64_t> clip_value_minShape;
    ge::DataType clip_value_minDtype;
    ge::Format clip_value_minFormat;
    std::initializer_list<int64_t> clip_value_maxShape;
    ge::DataType clip_value_maxDtype;
    ge::Format clip_value_maxFormat;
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
//   expectTilingKey:  参考 op_kernel/clip_by_value_tiling_key.h 和 op_host/clip_by_value_tiling.cpp 中 tilingKey 的逻辑
//   expectTilingData: 参考 op_host/clip_by_value_tiling.cpp 中 TilingData 各字段的赋值
//   expectWorkspaces: 参考 op_host/clip_by_value_tiling.cpp 中 GetWorkspaceSize 的逻辑
static ClipByValueTestParam testCases[] = {
    {"clip_by_value_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 256 256 ", {0}, 64, 262144, 4096},
};

class ClipByValueTilingTest : public testing::TestWithParam<ClipByValueTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "ClipByValueTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "ClipByValueTilingTest TearDown." << std::endl;
    }
};

struct ClipByValueCompileInfo {} compileInfo;

static void TestOneParamCase(const ClipByValueTestParam &param)
{
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape clip_value_minShape = {param.clip_value_minShape, param.clip_value_minShape};
    gert::StorageShape clip_value_maxShape = {param.clip_value_maxShape, param.clip_value_maxShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat},
        {clip_value_minShape, param.clip_value_minDtype, param.clip_value_minFormat},
        {clip_value_maxShape, param.clip_value_maxDtype, param.clip_value_maxFormat}});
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

TEST_P(ClipByValueTilingTest, tiling_test)
{
    const ClipByValueTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    ClipByValueTilingTests,
    ClipByValueTilingTest,
    testing::ValuesIn(testCases));

}
