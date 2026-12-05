/*!
 * \file test_poisson_nll_loss.cpp
 * \brief PoissonNllLoss 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "poisson_nll_loss_tiling.h"
#include "../../../op_kernel/poisson_nll_loss.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

class PoissonNllLossKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "PoissonNllLossKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "PoissonNllLossKernelTest TearDown" << endl;
    }
};

TEST_F(PoissonNllLossKernelTest, test_kernel_run)
{
    constexpr size_t size = 4;
    constexpr size_t tilingDataSize = sizeof(PoissonNllLossTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t input_xByteSize = 4 * 2;
    constexpr size_t targetByteSize = 4 * 2;
    constexpr size_t lossByteSize = 4 * 2;
    std::vector<uint8_t> input_xHost(input_xByteSize);
    std::vector<uint8_t> targetHost(targetByteSize);
    std::vector<uint8_t> lossHost(lossByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* input_x = (uint8_t*)AscendC::GmAlloc(input_xByteSize);
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(targetByteSize);
    uint8_t* loss = (uint8_t*)AscendC::GmAlloc(lossByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    { std::ifstream f(root + "/input/input_x.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(input_x), 8); ASSERT_EQ(f.gcount(), 8); }
    { std::ifstream f(root + "/input/target.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(target), 8); ASSERT_EQ(f.gcount(), 8); }
    
    // TODO: 以下 tilingData 字段基于初始模板的 TilingData 结构。
    //       修改 TilingData 结构后请更新字段名和赋值：
    //         参考 op_kernel/poisson_nll_loss_tiling_data.h 中的字段定义
    //         参考 op_host/poisson_nll_loss_tiling.cpp 中的 tiling 计算逻辑
    PoissonNllLossTilingData* tilingData = reinterpret_cast<PoissonNllLossTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    
    // TODO: tilingKey 应与 op_host/poisson_nll_loss_tiling.cpp 中 SetTilingKey 设置的值一致
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((poisson_nll_loss<0>), numBlocks, input_x, target, loss, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(lossHost.data(), loss, lossByteSize);
    { std::ofstream _ofs((root + "/output/loss.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(lossHost.data()), lossByteSize); }
    
    AscendC::GmFree(input_x);
    AscendC::GmFree(target);
    AscendC::GmFree(loss);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
