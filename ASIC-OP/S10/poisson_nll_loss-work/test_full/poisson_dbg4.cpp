// dbg4: 多核路径单次/二次执行分离测试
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

// 跑一个场景：repeat=1 单次 / repeat=2 同 executor 二次；返回 got 与 golden
static void run_case(int64_t N, aclDataType dt, const char* reduction, bool log_input, bool full,
                     int repeat, double* got_out, double* golden_out) {
    size_t esz = (dt == ACL_FLOAT) ? 4 : 2;
    void *xd = nullptr, *td = nullptr, *od = nullptr;
    size_t bytes = (size_t)N * esz;
    check(aclrtMalloc(&xd, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMalloc(&td, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMalloc(&od, esz, ACL_MEM_MALLOC_HUGE_FIRST));

    std::mt19937 rng(4242);
    std::uniform_real_distribution<double> dx(-2.0, 3.0), dtv(0.0, 20.0);
    std::vector<float> xf(N), tf(N);
    std::vector<uint16_t> xh(N), th(N);
    for (int64_t i = 0; i < N; i++) {
        float x = (float)dx(rng), t = (float)dtv(rng);
        if (dt == ACL_FLOAT) { xf[i] = x; tf[i] = t; }
        else {
            // fp16 位转换（RNE）
            uint32_t bits; memcpy(&bits, &x, 4);
            uint32_t sign = (bits >> 16) & 0x8000u; uint32_t e = (bits >> 23) & 0xffu; uint32_t man = bits & 0x7fffffu;
            uint16_t h;
            if (e == 0xff) h = (uint16_t)(sign | 0x7c00u | (man ? 0x200u : 0));
            else { int ee = (int)e - 112; if (ee >= 0x1f) h = (uint16_t)(sign | 0x7c00u);
                   else if (ee <= 0) { if (ee < -10) h = (uint16_t)(sign); else { man |= 0x800000u; uint32_t sh = (uint32_t)(13 - ee); uint32_t v = man >> sh; uint32_t rem = man & ((1u << sh) - 1); if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (v & 1))) v++; h = (uint16_t)(sign | v); } }
                   else { uint32_t v = ((uint32_t)ee << 10) | (man >> 13); uint32_t rem = man & 0x1fffu; if (rem > 0x1000u || (rem == 0x1000u && (v & 1))) v++; h = (uint16_t)(sign | v); } }
            xh[i] = h;
            memcpy(&bits, &t, 4);
            sign = (bits >> 16) & 0x8000u; e = (bits >> 23) & 0xffu; man = bits & 0x7fffffu;
            if (e == 0xff) h = (uint16_t)(sign | 0x7c00u | (man ? 0x200u : 0));
            else { int ee = (int)e - 112; if (ee >= 0x1f) h = (uint16_t)(sign | 0x7c00u);
                   else if (ee <= 0) { if (ee < -10) h = (uint16_t)(sign); else { man |= 0x800000u; uint32_t sh = (uint32_t)(13 - ee); uint32_t v = man >> sh; uint32_t rem = man & ((1u << sh) - 1); if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (v & 1))) v++; h = (uint16_t)(sign | v); } }
                   else { uint32_t v = ((uint32_t)ee << 10) | (man >> 13); uint32_t rem = man & 0x1fffu; if (rem > 0x1000u || (rem == 0x1000u && (v & 1))) v++; h = (uint16_t)(sign | v); } }
            th[i] = h;
        }
    }
    if (dt == ACL_FLOAT) { check(aclrtMemcpy(xd, bytes, xf.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE)); check(aclrtMemcpy(td, bytes, tf.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE)); }
    else { check(aclrtMemcpy(xd, bytes, xh.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE)); check(aclrtMemcpy(td, bytes, th.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE)); }

    int64_t dims[1] = {N};
    int64_t strides[1] = {1};
    int64_t odims[1] = {1};
    aclTensor* x_t = aclCreateTensor(dims, 1, dt, strides, 0, ACL_FORMAT_ND, dims, 1, xd);
    aclTensor* t_t = aclCreateTensor(dims, 1, dt, strides, 0, ACL_FORMAT_ND, dims, 1, td);
    aclTensor* o_t = aclCreateTensor(odims, 1, dt, strides, 0, ACL_FORMAT_ND, odims, 1, od);

    double eps = 1e-6;
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    int rc = aclnnPoissonNllLossGetWorkspaceSize(x_t, t_t, log_input, full, eps, (char*)reduction, o_t, &ws_size, &executor);
    if (rc) { printf("GetWorkspaceSize rc=%d\n", rc); exit(2); }
    void* ws = nullptr;
    if (ws_size) check(aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST));

    aclrtStream stream;
    check(aclrtCreateStream(&stream));
    for (int w = 0; w < repeat; w++) {
        rc = aclnnPoissonNllLoss(ws, ws_size, executor, stream);
        if (rc) { printf("execute rc=%d\n", rc); exit(2); }
    }
    check(aclrtSynchronizeStream(stream));
    check(aclrtDestroyStream(stream));

    if (dt == ACL_FLOAT) { float g; check(aclrtMemcpy(&g, 4, od, 4, ACL_MEMCPY_DEVICE_TO_HOST)); *got_out = g; }
    else { uint16_t h; check(aclrtMemcpy(&h, 2, od, 2, ACL_MEMCPY_DEVICE_TO_HOST));
           uint32_t sign = (uint32_t)(h & 0x8000u) << 16; uint32_t e = (h >> 10) & 0x1fu; uint32_t man = h & 0x3ffu; uint32_t b;
           if (e == 0) { if (man == 0) b = sign; else { e = 113; while (!(man & 0x400u)) { man <<= 1; e--; } man &= 0x3ffu; b = sign | (e << 23) | (man << 13); } }
           else if (e == 0x1f) b = sign | 0x7f800000u | (man << 13);
           else b = sign | ((e + 112) << 23) | (man << 13);
           float f; memcpy(&f, &b, 4); *got_out = f; }

    // golden: fp64 Kahan
    double acc = 0, comp = 0;
    for (int64_t i = 0; i < N; i++) {
        double xv = (dt == ACL_FLOAT) ? xf[i] : 0; double tv = (dt == ACL_FLOAT) ? tf[i] : 0;
        if (dt != ACL_FLOAT) {
            uint32_t b = xh[i]; uint32_t sign = (uint32_t)(b & 0x8000u) << 16; uint32_t e = (b >> 10) & 0x1fu; uint32_t man = b & 0x3ffu; uint32_t bb;
            if (e == 0) { if (man == 0) bb = sign; else { e = 113; while (!(man & 0x400u)) { man <<= 1; e--; } man &= 0x3ffu; bb = sign | (e << 23) | (man << 13); } }
            else if (e == 0x1f) bb = sign | 0x7f800000u | (man << 13);
            else bb = sign | ((e + 112) << 23) | (man << 13);
            memcpy(&xv, &bb, 4);
            b = th[i]; sign = (uint32_t)(b & 0x8000u) << 16; e = (b >> 10) & 0x1fu; man = b & 0x3ffu;
            if (e == 0) { if (man == 0) bb = sign; else { e = 113; while (!(man & 0x400u)) { man <<= 1; e--; } man &= 0x3ffu; bb = sign | (e << 23) | (man << 13); } }
            else if (e == 0x1f) bb = sign | 0x7f800000u | (man << 13);
            else bb = sign | ((e + 112) << 23) | (man << 13);
            memcpy(&tv, &bb, 4);
        }
        double loss = log_input ? (std::exp(xv) - tv * xv) : (xv - tv * std::log(xv + eps));
        if (full && tv > 1.0) loss += tv * std::log(tv) - tv + 0.5 * std::log(2.0 * M_PI * tv);
        double tk = loss - comp;
        double ny = acc + tk;
        comp = (ny - acc) - tk;
        acc = ny;
    }
    if (strcmp(reduction, "mean") == 0) acc /= N;
    *golden_out = acc;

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

    struct C { const char* name; int64_t N; aclDataType dt; const char* red; bool li; bool fu; int repeat; };
    C cases[] = {
        {"N20000_f32_sum_x1",  20000, ACL_FLOAT,  "sum",  true, false, 1},
        {"N20000_f32_mean_x1", 20000, ACL_FLOAT,  "mean", true, false, 1},
        {"N20000_f16_sum_x1",  20000, ACL_FLOAT16, "sum",  true, false, 1},
        {"N20000_f32_sum_x2",  20000, ACL_FLOAT,  "sum",  true, false, 2},
        {"N20000_f32_sum_x3",  20000, ACL_FLOAT,  "sum",  true, false, 3},
        {"dim8_f32_mean_x1",   362880, ACL_FLOAT, "mean", true, false, 1},
    };
    for (auto& c : cases) {
        double got, golden;
        run_case(c.N, c.dt, c.red, c.li, c.fu, c.repeat, &got, &golden);
        double tol = (c.dt == ACL_FLOAT) ? (1.53e-5 + 9.77e-4 * std::fabs(golden)) : (1.95e-3 + 1.95e-3 * std::fabs(golden));
        printf("%-22s got=%-14.6g golden=%-14.6g %s\n", c.name, got, golden,
               std::fabs(got - golden) <= tol || (std::isnan(got) && std::isnan(golden)) ? "OK" : "BAD");
    }
    return 0;
}
