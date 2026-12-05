// V17: reduceBuf 8 个 partial 探针（kernel 把 ReduceSum 输出经 V 管道写到 y）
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

static float half_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else { exp = 113; while (!(man & 0x400u)) { man <<= 1; exp--; } man &= 0x3ffu; bits = sign | (exp << 23) | (man << 13); }
    } else if (exp == 0x1f) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((exp + 112) << 23) | (man << 13);
    float f; memcpy(&f, &bits, 4); return f;
}
static uint16_t f32_to_half(float f) {
    uint32_t bits; memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp = (bits >> 23) & 0xffu;
    uint32_t man = bits & 0x7fffffu;
    if (exp == 0xff) return (uint16_t)(sign | 0x7c00u | (man ? 0x200u : 0));
    int e = (int)exp - 112;
    if (e >= 0x1f) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)(sign);
        man |= 0x800000u;
        uint32_t shift = (uint32_t)(13 - e);
        uint32_t h = man >> shift;
        uint32_t rem = man & ((1u << shift) - 1);
        uint32_t hp = 1u << (shift - 1);
        if (rem > hp || (rem == hp && (h & 1))) h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (man >> 13);
    uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;
    return (uint16_t)(sign | h);
}

// 跑一个 fp16 场景；got_out 指向 8 个 uint16（y 的前 16B）
static void run_case(int N, const char* reduction, bool log_input, bool full,
                     uint16_t* xh, uint16_t* th, uint16_t* got_out, double* golden_out, double* golden_x_out) {
    void *xd = nullptr, *td = nullptr, *od = nullptr;
    size_t bytes = (size_t)N * 2;
    check(aclrtMalloc(&xd, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMalloc(&td, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    size_t odBytes = (size_t)N * 2 < 16 ? 16 : (size_t)N * 2;
    check(aclrtMalloc(&od, odBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMemcpy(xd, bytes, xh, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    check(aclrtMemcpy(td, bytes, th, bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t dims[1] = {N};
    int64_t strides[1] = {1};
    int64_t odims[1] = {1};
    aclTensor* x_t = aclCreateTensor(dims, 1, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND, dims, 1, xd);
    aclTensor* t_t = aclCreateTensor(dims, 1, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND, dims, 1, td);
    aclTensor* o_t = aclCreateTensor(odims, 1, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND, odims, 1, od);

    double eps = 1e-6;
    char red[16];
    snprintf(red, sizeof(red), "%s", reduction);
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    int rc = aclnnPoissonNllLossGetWorkspaceSize(x_t, t_t, log_input, full, eps, red, o_t, &ws_size, &executor);
    if (rc) { printf("GetWorkspaceSize rc=%d\n", rc); exit(2); }
    void* ws = nullptr;
    if (ws_size) check(aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST));

    aclrtStream stream;
    check(aclrtCreateStream(&stream));
    rc = aclnnPoissonNllLoss(ws, ws_size, executor, stream);
    if (rc) { printf("execute rc=%d\n", rc); exit(2); }
    check(aclrtSynchronizeStream(stream));
    check(aclrtDestroyStream(stream));

    uint16_t got[8] = {0};
    check(aclrtMemcpy(got, 16, od, 16, ACL_MEMCPY_DEVICE_TO_HOST));
    for (int k = 0; k < 8; k++) got_out[k] = got[k];

    // golden: fp64 Kahan（Σloss 与 Σx 两个对照）
    double acc = 0, comp = 0, accX = 0, compX = 0;
    for (int i = 0; i < N; i++) {
        double xv = half_to_f32(xh[i]);
        double tv = half_to_f32(th[i]);
        double loss = log_input ? (std::exp(xv) - tv * xv) : (xv - tv * std::log(xv + eps));
        if (full && tv > 1.0) loss += tv * std::log(tv) - tv + 0.5 * std::log(2.0 * M_PI * tv);
        double tk = loss - comp;
        double ny = acc + tk;
        comp = (ny - acc) - tk;
        acc = ny;
        double tkx = xv - compX;
        double nyx = accX + tkx;
        compX = (nyx - accX) - tkx;
        accX = nyx;
    }
    if (strcmp(reduction, "mean") == 0) { acc /= N; accX /= N; }
    *golden_out = acc;
    *golden_x_out = accX;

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

    std::mt19937 rng(777);
    std::uniform_real_distribution<double> dx(-2.0, 3.0), dt(0.0, 20.0);

    int Ns[] = {1, 63, 64, 65, 128, 997, 1024};
    for (int N : Ns) {
        std::vector<uint16_t> xh(N), th(N);
        for (int i = 0; i < N; i++) {
            xh[i] = f32_to_half((float)dx(rng));
            th[i] = f32_to_half((float)dt(rng));
        }
        uint16_t got[8];
        double golden, goldenX;
        run_case(N, "sum", true, false, xh.data(), th.data(), got, &golden, &goldenX);
        double g = half_to_f32(got[0]);
        if (N == 1) {
            double xv = half_to_f32(xh[0]), tv = half_to_f32(th[0]);
            printf("  [N=1 detail] x=%.6g t=%.6g exp(x)=%.6g t*x=%.6g loss=%.6g\n",
                   xv, tv, std::exp(xv), tv * xv, std::exp(xv) - tv * xv);
        }
        printf("N=%-5d sum   got=%.6g golden=%.6g goldenSumX=%.6g %s\n", N, g, golden, goldenX,
               std::fabs(g - golden) <= 1.95e-3 + 1.95e-3 * std::fabs(golden) ? "OK" : "BAD");
    }
    // N=1 mean full
    {
        std::vector<uint16_t> xh(1), th(1);
        xh[0] = f32_to_half(0.5f);
        th[0] = f32_to_half(2.0f);
        uint16_t got[8];
        double golden, goldenX;
        run_case(1, "mean", true, true, xh.data(), th.data(), got, &golden, &goldenX);
        double g = half_to_f32(got[0]);
        printf("N=1     mean+full got=%.6g golden=%.6g goldenSumX=%.6g %s\n", g, golden, goldenX,
               std::fabs(g - golden) <= 1.95e-3 + 1.95e-3 * std::fabs(golden) ? "OK" : "BAD");
    }
    // V17 探针：N=4，读 reduceBuf[0..7]
    {
        int N = 4;
        float xs[4] = {1.23242f, -0.5f, 2.0f, 0.25f};
        float ts[4] = {4.01562f, 3.0f, 1.0f, 7.5f};
        std::vector<uint16_t> xh(N), th(N);
        for (int i = 0; i < N; i++) { xh[i] = f32_to_half(xs[i]); th[i] = f32_to_half(ts[i]); }
        uint16_t got[8];
        double golden, goldenX;
        run_case(N, "sum", true, false, xh.data(), th.data(), got, &golden, &goldenX);
        printf("PROBE N=4:\n");
        for (int i = 0; i < N; i++) {
            printf("  x[%d]=%.6g t[%d]=%.6g loss=%.6g\n", i, xs[i], i, ts[i], std::exp(xs[i]) - ts[i] * xs[i]);
        }
        for (int k = 0; k < 8; k++) {
            printf("  reduceBuf[%d] = %.6g\n", k, half_to_f32(got[k]));
        }
        printf("  (expect sum=%.6g)\n", golden);
    }
    return 0;
}
