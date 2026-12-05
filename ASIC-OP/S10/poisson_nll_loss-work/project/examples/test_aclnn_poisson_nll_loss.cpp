#include "sample_support.h"
#include "aclnn_poisson_nll_loss.h"

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        {
            Tensor input_0_0({4}, ACL_FLOAT16, 8, "input_x.bin", true, false, root);
            Tensor input_1_0({4}, ACL_FLOAT16, 8, "target.bin", true, false, root);
            Tensor output_0_0({4}, ACL_FLOAT16, 8, "loss.bin", false, false, root);
            bool attr_0 = false;
            bool attr_1 = false;
            double attr_2 = static_cast<double>(1e-06);
            char attr_3[] = "none";
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnPoissonNllLossGetWorkspaceSize(
                input_0_0.tensor,
                input_1_0.tensor,
                attr_0,
                attr_1,
                attr_2,
                attr_3,
                output_0_0.tensor,
                &size,
                &executor));
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclnnPoissonNllLoss(workspace, size, executor, stream));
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
