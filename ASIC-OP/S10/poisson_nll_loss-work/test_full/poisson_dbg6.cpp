// dbg6: 定位多核 workspace 槽崩溃点（dim8_f32_mean 单场景，分步打印）
#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include "aclnn_poisson_nll_loss.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>

static void check(int rc, const char* where) { if (rc) { printf("ACL error %d at %s\n", rc, where); exit(2); } }

int main() {
    check(aclInit(nullptr), "aclInit");
    check(aclrtSetDevice(0), "SetDevice");

    std::vector<int64_t> shape = {2, 3, 4, 5, 6, 7, 8, 9};
    int64_t N = 1;
    for (int64_t d : shape) N *= d;
    size_t bytes = (size_t)N * 4;
    void *xd = nullptr, *td = nullptr, *od = nullptr;
    check(aclrtMalloc(&xd, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    check(aclrtMalloc(&td, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc t");
    check(aclrtMalloc(&od, 4, ACL_MEM_MALLOC_HUGE_FIRST), "malloc o");

    std::mt19937 rng(9999);
    std::uniform_real_distribution<double> dx(-2.0, 3.0), dtv(0.0, 20.0);
    std::vector<float> xf(N), tf(N);
    for (int64_t i = 0; i < N; i++) { xf[i] = (float)dx(rng); tf[i] = (float)dtv(rng); }
    check(aclrtMemcpy(xd, bytes, xf.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D x");
    check(aclrtMemcpy(td, bytes, tf.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D t");

    int64_t strides[8];
    { int64_t acc = 1; for (int i = (int)shape.size() - 1; i >= 0; i--) { strides[i] = acc; acc *= shape[i]; } }
    int64_t odims[1] = {1};
    aclTensor* x_t = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides, 0, ACL_FORMAT_ND, shape.data(), shape.size(), xd);
    aclTensor* t_t = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides, 0, ACL_FORMAT_ND, shape.data(), shape.size(), td);
    aclTensor* o_t = aclCreateTensor(odims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, odims, 1, od);
    printf("tensors created\n");

    double eps = 1e-6;
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    int rc = aclnnPoissonNllLossGetWorkspaceSize(x_t, t_t, true, false, eps, "mean", o_t, &ws_size, &executor);
    check(rc, "GetWorkspaceSize");
    printf("ws_size=%llu\n", (unsigned long long)ws_size);

    void* ws = nullptr;
    if (ws_size) { check(aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST), "malloc ws"); printf("ws=%p\n", ws); }

    aclrtStream stream;
    check(aclrtCreateStream(&stream), "create stream");
    printf("calling execute...\n"); fflush(stdout);
    rc = aclnnPoissonNllLoss(ws, ws_size, executor, stream);
    check(rc, "execute");
    printf("execute done, syncing...\n"); fflush(stdout);
    check(aclrtSynchronizeStream(stream), "sync");
    printf("sync done\n");

    float g;
    check(aclrtMemcpy(&g, 4, od, 4, ACL_MEMCPY_DEVICE_TO_HOST), "D2H");
    double acc = 0, comp = 0;
    for (int64_t i = 0; i < N; i++) {
        double xv = xf[i], tv = tf[i];
        double loss = std::exp(xv) - tv * xv;
        double tk = loss - comp;
        double ny = acc + tk;
        comp = (ny - acc) - tk;
        acc = ny;
    }
    acc /= N;
    printf("got=%.6f golden=%.6f %s\n", g, acc,
           std::fabs(g - acc) <= 1.53e-5 + 9.77e-4 * std::fabs(acc) ? "OK" : "BAD");
    return 0;
}
