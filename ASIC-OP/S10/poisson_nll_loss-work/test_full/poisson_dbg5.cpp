// dbg5: 多维 shape 复现（poisson_full 的 dim8_f32_mean 用 8 维 shape）
#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include "aclnn_poisson_nll_loss.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>
#include <random>

static void check(int rc) { if (rc) { printf("ACL error %d\n", rc); exit(2); } }

static void run_case(const char* name, const std::vector<int64_t>& shape, const char* reduction,
                     bool log_input, bool full, double* got_out, double* golden_out) {
    int64_t N = 1;
    for (int64_t d : shape) N *= d;
    size_t bytes = (size_t)N * 4;
    void *xd = nullptr, *td = nullptr, *od = nullptr;
    check(aclrtMalloc(&xd, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMalloc(&td, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMalloc(&od, 4, ACL_MEM_MALLOC_HUGE_FIRST));

    std::mt19937 rng(9999);
    std::uniform_real_distribution<double> dx(-2.0, 3.0), dtv(0.0, 20.0);
    std::vector<float> xf(N), tf(N);
    for (int64_t i = 0; i < N; i++) { xf[i] = (float)dx(rng); tf[i] = (float)dtv(rng); }
    check(aclrtMemcpy(xd, bytes, xf.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    check(aclrtMemcpy(td, bytes, tf.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t strides[8];
    {
        int64_t acc = 1;
        for (int i = (int)shape.size() - 1; i >= 0; i--) { strides[i] = acc; acc *= shape[i]; }
    }
    int64_t odims[1] = {1};
    aclTensor* x_t = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides, 0, ACL_FORMAT_ND, shape.data(), shape.size(), xd);
    aclTensor* t_t = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides, 0, ACL_FORMAT_ND, shape.data(), shape.size(), td);
    aclTensor* o_t = aclCreateTensor(odims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, odims, 1, od);

    double eps = 1e-6;
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    int rc = aclnnPoissonNllLossGetWorkspaceSize(x_t, t_t, log_input, full, eps, (char*)reduction, o_t, &ws_size, &executor);
    if (rc) { printf("GetWorkspaceSize rc=%d\n", rc); exit(2); }
    void* ws = nullptr;
    if (ws_size) check(aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST));

    aclrtStream stream;
    check(aclrtCreateStream(&stream));
    rc = aclnnPoissonNllLoss(ws, ws_size, executor, stream);
    if (rc) { printf("execute rc=%d\n", rc); exit(2); }
    check(aclrtSynchronizeStream(stream));
    check(aclrtDestroyStream(stream));

    float g;
    check(aclrtMemcpy(&g, 4, od, 4, ACL_MEMCPY_DEVICE_TO_HOST));
    *got_out = g;

    double acc = 0, comp = 0;
    for (int64_t i = 0; i < N; i++) {
        double xv = xf[i], tv = tf[i];
        double loss = log_input ? (std::exp(xv) - tv * xv) : (xv - tv * std::log(xv + eps));
        if (full && tv > 1.0) loss += tv * std::log(tv) - tv + 0.5 * std::log(2.0 * M_PI * tv);
        double tk = loss - comp;
        double ny = acc + tk;
        comp = (ny - acc) - tk;
        acc = ny;
    }
    if (strcmp(reduction, "mean") == 0) acc /= N;
    *golden_out = acc;

    printf("%-18s N=%-7d got=%-14.6g golden=%-14.6g %s\n", name, (int)N, *got_out, *golden_out,
           std::fabs(*got_out - *golden_out) <= 1.53e-5 + 9.77e-4 * std::fabs(*golden_out) ? "OK" : "BAD");

    if (ws) check(aclrtFree(ws));
    aclDestroyTensor(x_t);
    aclDestroyTensor(t_t);
    aclDestroyTensor(o_t);
    check(aclrtFree(xd));
    check(aclrtFree(td));
    check(aclrtFree(od));
}

int main() {
    check(aclInit(nullptr));
    check(aclrtSetDevice(0));
    double got, golden;
    run_case("dim8_1d", {362880}, "mean", true, false, &got, &golden);
    run_case("dim8_8d", {2, 3, 4, 5, 6, 7, 8, 9}, "mean", true, false, &got, &golden);
    run_case("dim3_100x100x36", {100, 100, 36}, "mean", true, false, &got, &golden);
    run_case("dim8_8d_sum", {2, 3, 4, 5, 6, 7, 8, 9}, "sum", true, false, &got, &golden);
    run_case("dim2_600x600", {600, 600}, "mean", true, false, &got, &golden);
    return 0;
}
