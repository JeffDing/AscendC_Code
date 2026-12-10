#include "sample_support.h"
#include "aclnn_big_int_shift.h"

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        {
            Tensor input_0_0({3, 2}, ACL_UINT32, 24, "x.bin", true, false, root);
            Tensor output_0_0({3, 2}, ACL_UINT32, 24, "y.bin", false, false, root);
            int64_t attr_0 = 1LL;
            char attr_1[] = "left";
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnBigIntShiftGetWorkspaceSize(
                input_0_0.tensor,
                attr_0,
                attr_1,
                output_0_0.tensor,
                &size,
                &executor));
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclnnBigIntShift(workspace, size, executor, stream));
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
