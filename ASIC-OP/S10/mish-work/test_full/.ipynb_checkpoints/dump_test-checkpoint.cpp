// dump 小数据组，眼见为实定位错乱模式
#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include "aclnn_mish.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <vector>

static void check(int rc) {
    if (rc) throw std::runtime_error("ACL error " + std::to_string(rc));
}

int main(int argc, char** argv) {
    int device = argc > 1 ? std::stoi(argv[1]) : 0;
    check(aclInit(nullptr));
    check(aclrtSetDevice(device));
    aclrtStream stream;
    check(aclrtCreateStream(&stream));

    const int N = 32;
    float xin[N] = {0.0f,        0.1f,        -0.1f,       0.5f,
                    -0.5f,       1.0f,        -1.0f,       1.5f,
                    -1.5f,       2.0f,        -2.0f,       2.5f,
                    -2.5f,       3.0f,        -3.0f,       10.0f,
                    -10.0f,      20.0f,       -20.0f,      50.0f,
                    -50.0f,      88.0f,       -88.0f,      89.0f,
                    -89.0f,      90.0f,       -90.0f,      INFINITY,
                    -INFINITY,   NAN,         1e30f,       -1e30f};
    float yout[N] = {0};

    void *in_dev = nullptr, *out_dev = nullptr;
    check(aclrtMalloc(&in_dev, N * 4, ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMalloc(&out_dev, N * 4, ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMemcpy(in_dev, N * 4, xin, N * 4, ACL_MEMCPY_HOST_TO_DEVICE));

    std::vector<int64_t> shape = {N};
    std::vector<int64_t> strides = {1};
    aclTensor* in_t = aclCreateTensor(shape.data(), 1, ACL_FLOAT, strides.data(), 0,
                                      ACL_FORMAT_ND, shape.data(), 1, in_dev);
    aclTensor* out_t = aclCreateTensor(shape.data(), 1, ACL_FLOAT, strides.data(), 0,
                                       ACL_FORMAT_ND, shape.data(), 1, out_dev);
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    check(aclnnMishGetWorkspaceSize(in_t, out_t, &ws_size, &executor));
    void* ws = nullptr;
    if (ws_size) check(aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclnnMish(ws, ws_size, executor, stream));
    check(aclrtSynchronizeStream(stream));
    check(aclrtMemcpy(yout, N * 4, out_dev, N * 4, ACL_MEMCPY_DEVICE_TO_HOST));

    std::cout << std::scientific << std::setprecision(6);
    for (int i = 0; i < N; i++) {
        double x = xin[i];
        double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
        double g = x * std::tanh(sp);
        std::cout << "x=" << std::setw(12) << x << "  out=" << std::setw(14) << yout[i]
                  << "  ref=" << std::setw(14) << g
                  << "  diff=" << std::setw(14) << (yout[i] - g) << std::endl;
    }
    std::cout << "ws_size=" << ws_size << std::endl;
    return 0;
}
