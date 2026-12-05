// judge-like aclnn driver: reads case dir (x.bin/axes.bin/x_shape.txt/y_shape.txt/dtype.txt/keep_dims.txt), runs aclnn, dumps y.bin
#include "sample_support.h"
#include "aclnn_reduce_log_sum_exp.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

static std::vector<int64_t> ReadShape(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss; ss << f.rdbuf();
    std::vector<int64_t> v;
    std::string tok;
    while (ss >> tok) v.push_back(std::stoll(tok));
    return v;
}

static std::string ReadWord(const std::string& path) {
    std::ifstream f(path);
    std::string s;
    f >> s;
    return s;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s case_dir out_dir\n", argv[0]); return 1; }
    std::string root = argv[1];
    std::string outdir = argv[2];
    try {
        check(aclInit(nullptr));
        check(aclrtSetDevice(0));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));

        auto xShape = ReadShape(root + "/x_shape.txt");
        auto yShape = ReadShape(root + "/y_shape.txt");
        std::string dt = ReadWord(root + "/dtype.txt");
        aclDataType xdt = (dt == "bf16") ? ACL_BF16 : ((dt == "fp16") ? ACL_FLOAT16 : ACL_FLOAT);
        size_t esize = (xdt == ACL_BF16) ? 2 : ((xdt == ACL_FLOAT16) ? 2 : 4);
        size_t xBytes = esize;
        for (auto d : xShape) xBytes *= (size_t)d;
        size_t yBytes = esize;
        for (auto d : yShape) yBytes *= (size_t)d;
        if (yShape.empty()) yBytes = esize; // 0-dim scalar

        auto axesShape = ReadShape(root + "/axes_shape.txt");
        std::string adt = ReadWord(root + "/axes_dt.txt");
        aclDataType axesDt = (adt == "int64") ? ACL_INT64 : ACL_INT32;
        size_t asize = (axesDt == ACL_INT64) ? 8 : 4;
        size_t axesBytes = axesShape.empty() ? 0 : asize;
        for (auto d : axesShape) axesBytes *= (size_t)d;

        Tensor x(xShape, xdt, xBytes, "x.bin", true, false, root);
        Tensor axes(axesShape, axesDt, axesBytes, "axes.bin", true, false, root);
        Tensor y(yShape, xdt, yBytes, "y.bin", false, false, root);
        bool keepDims = (ReadWord(root + "/keep_dims.txt") == "true");
        uint64_t size = 0;
        aclOpExecutor* executor = nullptr;
        check(aclnnReduceLogSumExpGetWorkspaceSize(x.tensor, axes.tensor, keepDims, y.tensor, &size, &executor));
        void* workspace = nullptr;
        if (size) check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
        check(aclnnReduceLogSumExp(workspace, size, executor, stream));
        check(aclrtSynchronizeStream(stream));
        y.save(outdir);
        if (workspace) check(aclrtFree(workspace));
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(0));
        check(aclFinalize());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
