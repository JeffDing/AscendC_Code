// 复现 test_dot_full 的 rand_big_f16 崩溃：同进程前序用例后跑 f16 8M
// 用法: dot_repro <scenario: solo|after_f32|after_spec|after_bf16>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <cmath>
#include <chrono>
#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include "aclnn_dot.h"

static int g_dev = 0;
#define CHECK(x) do { int _rc = (x); if (_rc) { printf("acl err %d @%d\n", _rc, __LINE__); return -1; } } while (0)

static int run_dot(const std::vector<char>& x1h, const std::vector<char>& x2h,
                   aclDataType dt, int64_t n, int perf_iters) {
    size_t esz = (dt == ACL_FLOAT || dt == ACL_INT32) ? 4 : 2;
    size_t bytes = (size_t)n * esz;
    CHECK(aclrtSetDevice(g_dev));
    aclrtStream stream;
    CHECK(aclrtCreateStream(&stream));
    void *d1 = nullptr, *d2 = nullptr, *doo = nullptr;
    CHECK(aclrtMalloc(&d1, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&d2, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&doo, esz, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(d1, bytes, x1h.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(d2, bytes, x2h.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    int64_t dims[1] = {n}, dims1[1] = {1}, strides[1] = {1};
    aclTensor* t1 = aclCreateTensor(dims, 1, dt, strides, 0, ACL_FORMAT_ND, dims, 1, d1);
    aclTensor* t2 = aclCreateTensor(dims, 1, dt, strides, 0, ACL_FORMAT_ND, dims, 1, d2);
    aclTensor* to = aclCreateTensor(dims1, 1, dt, strides, 0, ACL_FORMAT_ND, dims1, 1, doo);
    uint64_t ws_size = 0;
    aclOpExecutor* exec = nullptr;
    CHECK(aclnnDotGetWorkspaceSize(t1, t2, to, &ws_size, &exec));
    void* ws = nullptr;
    if (ws_size) CHECK(aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST));
    if (ws) {
        char wbuf[64] = {0};
        CHECK(aclrtMemcpy(wbuf, 64, ws, 64, ACL_MEMCPY_DEVICE_TO_HOST));
        printf("  [wsinit] first 64B:", 0);
        for (int i = 0; i < 64; i += 8) {
            uint64_t v; memcpy(&v, wbuf + i, 8);
            printf(" %016llx", (unsigned long long)v);
        }
        printf("\n");
    }
    printf("  [pre] dt=%s n=%lld d1=%p d2=%p ws=%p(%llu)\n",
           (dt == ACL_FLOAT) ? "f32" : (dt == ACL_FLOAT16) ? "f16" : (dt == ACL_BF16) ? "bf16" : "i32",
           (long long)n, d1, d2, ws, (unsigned long long)ws_size);
    CHECK(aclnnDot(ws, ws_size, exec, stream));
    CHECK(aclrtSynchronizeStream(stream));
    // 第 1 次执行后 dump barrier 槽区（usrWs 偏移 16MB + 1536 处，48 个 int32）
    if (ws && getenv("DUMP_FLAGS")) {
        char fbuf[2048] = {0};
        CHECK(aclrtMemcpy(fbuf, 2048, (char*)ws + 0x1000000, 2048, ACL_MEMCPY_DEVICE_TO_HOST));
        printf("  [usrWs] first 32B as f32:");
        for (int i = 0; i < 32; i += 4) { float v; memcpy(&v, fbuf + i, 4); printf(" %g", v); }
        printf("\n  [flags] @+1536:");
        for (int i = 0; i < 48; i++) { int v; memcpy(&v, fbuf + 1536 + i * 4, 4); printf(" %d", v); }
        printf("\n");
    }
    for (int it = 0; it < perf_iters; it++) {
        int rc2 = aclnnDot(ws, ws_size, exec, stream);
        int rc3 = aclrtSynchronizeStream(stream);
        printf("  [iter %d] dot=%d sync=%d\n", it, rc2, rc3);
        if (rc2 || rc3) break;
    }
    char out[4];
    CHECK(aclrtMemcpy(out, esz, doo, esz, ACL_MEMCPY_DEVICE_TO_HOST));
    uint16_t h; memcpy(&h, out, 2);
    printf("  x1_dev=%p n=%lld done y_bits=0x%04x\n", d1, (long long)n, h);
    if (ws) CHECK(aclrtFree(ws));
    aclDestroyTensor(t1); aclDestroyTensor(t2); aclDestroyTensor(to);
    CHECK(aclrtFree(d1)); CHECK(aclrtFree(d2)); CHECK(aclrtFree(doo));
    CHECK(aclrtDestroyStream(stream));
    return 0;
}

static std::vector<char> rand_f16(size_t n, uint32_t seed) {
    std::vector<char> buf(n * 2);
    srand(seed);
    for (size_t i = 0; i < n; i++) {
        float v = (float)((rand() % 20001) - 10000) / 1000.0f; // [-10,10]
        // float -> half (RNE) 简化：用 bits 截断 + 舍入
        uint32_t u; memcpy(&u, &v, 4);
        uint32_t rounding = 0x7FFFU + ((u >> 16) & 1U);
        uint16_t h = (uint16_t)((u + rounding) >> 16);
        memcpy(buf.data() + i * 2, &h, 2);
    }
    return buf;
}

static std::vector<char> rand_f32(size_t n, uint32_t seed) {
    std::vector<char> buf(n * 4);
    srand(seed);
    for (size_t i = 0; i < n; i++) {
        float v = (float)((rand() % 20001) - 10000) / 1000.0f;
        memcpy(buf.data() + i * 4, &v, 4);
    }
    return buf;
}

static std::vector<char> spec_bf16() {
    const double vals[] = {0.0, -0.0, 1e-30, -1e-30, 1e-10, -1e-10, 0.1, -0.1,
                           0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0,
                           10.0, -10.0, 100.0, -100.0, 1000.0, -1000.0,
                           1e5, -1e5, 1e10, -1e10, 1e20, -1e20, 1e30, -1e30,
                           65504.0, -65504.0, 3.4e38, -3.4e38,
                           INFINITY, -INFINITY, std::nan("")};
    size_t n = sizeof(vals) / sizeof(vals[0]);
    std::vector<char> buf(n * 2);
    for (size_t i = 0; i < n; i++) {
        double v = vals[i];
        uint16_t h;
        if (std::isnan(v)) h = 0x7fc0;
        else if (std::isinf(v)) h = (v > 0) ? 0x7f80 : 0xff80;
        else { float f = (float)v; uint32_t u; memcpy(&u, &f, 4);
               uint32_t r = 0x7FFFU + ((u >> 16) & 1U); h = (uint16_t)((u + r) >> 16); }
        memcpy(buf.data() + i * 2, &h, 2);
    }
    return buf;
}

int main(int argc, char** argv) {
    std::string scen = argc > 1 ? argv[1] : "solo";
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(g_dev));
    const int64_t BIG = 8 * 1024 * 1024;
    if (scen == "solo") {
        printf("[solo] f16 8M once\n");
        run_dot(rand_f16(BIG, 2), rand_f16(BIG, 12), ACL_FLOAT16, BIG, 0);
    } else if (scen == "after_f32") {
        printf("[after_f32] f32 8M perf24 then f16 8M\n");
        run_dot(rand_f32(BIG, 1), rand_f32(BIG, 11), ACL_FLOAT, BIG, 24);
        run_dot(rand_f16(BIG, 2), rand_f16(BIG, 12), ACL_FLOAT16, BIG, 0);
    } else if (scen == "after_spec") {
        printf("[after_spec] spec_f32/f16/bf16/i32 then f16 8M\n");
        run_dot(spec_bf16(), spec_bf16(), ACL_FLOAT, 37, 0);
        run_dot(spec_bf16(), spec_bf16(), ACL_FLOAT16, 37, 0);
        run_dot(spec_bf16(), spec_bf16(), ACL_BF16, 37, 0);
        run_dot(spec_bf16(), spec_bf16(), ACL_INT32, 17, 0);
        run_dot(rand_f16(BIG, 2), rand_f16(BIG, 12), ACL_FLOAT16, BIG, 0);
    } else if (scen == "after_bf16") {
        printf("[after_bf16] spec_bf16 then f16 8M\n");
        run_dot(spec_bf16(), spec_bf16(), ACL_BF16, 37, 0);
        run_dot(rand_f16(BIG, 2), rand_f16(BIG, 12), ACL_FLOAT16, BIG, 0);
    } else if (scen == "f16x2") {
        printf("[f16x2] f16 8M twice same executor\n");
        run_dot(rand_f16(BIG, 2), rand_f16(BIG, 12), ACL_FLOAT16, BIG, 1);
    } else if (scen == "f32x2") {
        printf("[f32x2] f32 8M twice same executor\n");
        run_dot(rand_f32(BIG, 1), rand_f32(BIG, 11), ACL_FLOAT, BIG, 1);
    } else if (scen == "smallx2") {
        printf("[smallx2] f32 N=37 twice same executor\n");
        std::vector<char> a = rand_f32(37, 1), b = rand_f32(37, 11);
        run_dot(a, b, ACL_FLOAT, 37, 1);
    } else if (scen == "smallx2b") {
        printf("[smallx2b] f32 N=200 twice same executor\n");
        std::vector<char> a = rand_f32(200, 1), b = rand_f32(200, 11);
        run_dot(a, b, ACL_FLOAT, 200, 1);
    } else if (scen == "multicorex2") {
        // 阈值 coreNum^2*(32/esz)：f32/i32=18432, f16/bf16=36864；N=50000 全部走多核
        printf("[multicorex2] f32/f16/i32 N=50000 twice same executor (multi-core path)\n");
        run_dot(rand_f32(50000, 1), rand_f32(50000, 11), ACL_FLOAT, 50000, 1);
        run_dot(rand_f16(50000, 2), rand_f16(50000, 12), ACL_FLOAT16, 50000, 1);
        std::vector<char> ia(50000 * 4), ib(50000 * 4);
        srand(3);
        for (size_t i = 0; i < 50000; i++) {
            int32_t v = (rand() % 2001) - 1000;
            memcpy(ia.data() + i * 4, &v, 4);
            v = (rand() % 2001) - 1000;
            memcpy(ib.data() + i * 4, &v, 4);
        }
        run_dot(ia, ib, ACL_INT32, 50000, 1);
    } else if (scen == "nanbf16") {
        // bf16 NaN 传播定位：N=1 纯 NaN；N=2 NaN+正常；N=4 混合；f16 同数据对照
        printf("[nanbf16] NaN propagation probe (bf16 vs f16)\n");
        auto mkbf = [](const uint16_t* v, size_t n) {
            std::vector<char> b(n * 2);
            memcpy(b.data(), v, n * 2);
            return b;
        };
        const uint16_t a1[] = {0x7fc0}; // bf16 NaN
        run_dot(mkbf(a1, 1), mkbf(a1, 1), ACL_BF16, 1, 0);
        const uint16_t a2[] = {0x7fc0, 0x3f80}; // NaN, 1.0
        run_dot(mkbf(a2, 2), mkbf(a2, 2), ACL_BF16, 2, 0);
        const uint16_t a3[] = {0x3f80, 0x7fc0, 0x4000, 0x7fc0}; // 1,NaN,2,NaN
        const uint16_t b3[] = {0x3f80, 0x4000, 0x7fc0, 0x7fc0}; // 1,2,NaN,NaN
        run_dot(mkbf(a3, 4), mkbf(b3, 4), ACL_BF16, 4, 0);
        const uint16_t f1[] = {0x7e00}; // f16 NaN
        run_dot(mkbf(f1, 1), mkbf(f1, 1), ACL_FLOAT16, 1, 0);
        const uint16_t f2[] = {0x7e00, 0x3c00}; // f16 NaN, 1.0
        run_dot(mkbf(f2, 2), mkbf(f2, 2), ACL_FLOAT16, 2, 0);
    }
    CHECK(aclrtResetDevice(g_dev));
    CHECK(aclFinalize());
    printf("scenario %s OK\n", scen.c_str());
    return 0;
}
