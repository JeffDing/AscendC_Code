#include "sample_support.h"
#include "aclnn_fused_matmul_sigmoid_mul.h"

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        {
            Tensor input_0_0({1, 2048}, ACL_BF16, 4096, "x.bin", true, false, root);
            Tensor input_1_0({6, 2048}, ACL_BF16, 24576, "weight.bin", true, false, root);
            Tensor input_2_0({1, 6, 128}, ACL_BF16, 1536, "attention.bin", true, false, root);
            Tensor output_0_0({1, 6, 128}, ACL_BF16, 1536, "y.bin", false, false, root);
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnFusedMatmulSigmoidMulGetWorkspaceSize(
                input_0_0.tensor,
                input_1_0.tensor,
                input_2_0.tensor,
                output_0_0.tensor,
                &size,
                &executor));
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclnnFusedMatmulSigmoidMul(workspace, size, executor, stream));
            check(aclrtSynchronizeStream(stream));
            output_0_0.save(root);
            if (workspace)
                check(aclrtFree(workspace));
        }
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
