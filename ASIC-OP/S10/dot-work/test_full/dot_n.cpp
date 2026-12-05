#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include "aclnn_dot.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <cmath>

// 用法: dot_n <dtype: f32|f16|bf16|i32> <N>
int main(int argc, char** argv) {
    const char* dt = argc > 1 ? argv[1] : "f32";
    int64_t n = argc > 2 ? atoll(argv[2]) : 37;
    aclDataType adt = ACL_FLOAT;
    size_t esz = 4;
    if (!strcmp(dt, "f16")) { adt = ACL_FLOAT16; esz = 2; }
    else if (!strcmp(dt, "bf16")) { adt = ACL_BF16; esz = 2; }
    else if (!strcmp(dt, "i32")) { adt = ACL_INT32; esz = 4; }

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    // 数据：x1[i]=i+1, x2[i]=1（int32 时 x1[i]=i+1 可能大；f32 同样）
    std::vector<char> h1(n * esz), h2(n * esz);
    for (int64_t i = 0; i < n; i++) {
        if (adt == ACL_INT32) {
            int32_t a = static_cast<int32_t>(i % 100 + 1), b = 2;
            memcpy(h1.data() + i * 4, &a, 4);
            memcpy(h2.data() + i * 4, &b, 4);
        } else {
            float a = static_cast<float>(i % 7) + 1.0f, b = 0.5f;
            if (esz == 4) {
                memcpy(h1.data() + i * 4, &a, 4);
                memcpy(h2.data() + i * 4, &b, 4);
            } else {
                // fp16/bf16 位模式
                uint32_t bits;
                __builtin_memcpy(&bits, &a, 4);
                uint16_t h16 = static_cast<uint16_t>(bits >> 16); // 近似（截断）
                if (adt == ACL_FLOAT16) {
                    // 用精确 half: 1..7 / 0.5 都可精确表示
                    uint16_t hh;
                    if (a == 1.0f) hh = 0x3C00;
                    else if (a == 2.0f) hh = 0x4000;
                    else if (a == 3.0f) hh = 0x4200;
                    else if (a == 4.0f) hh = 0x4400;
                    else if (a == 5.0f) hh = 0x4500;
                    else if (a == 6.0f) hh = 0x4600;
                    else hh = 0x4700;
                    memcpy(h1.data() + i * 2, &hh, 2);
                    uint16_t hb = 0x3800; // 0.5
                    memcpy(h2.data() + i * 2, &hb, 2);
                } else {
                    uint16_t hb = bits >> 16; // bf16 = float 高 16 位（这些值可精确表示）
                    memcpy(h1.data() + i * 2, &hb, 2);
                    uint16_t hb2 = 0x3F00; // 0.5 bf16
                    memcpy(h2.data() + i * 2, &hb2, 2);
                }
            }
        }
    }

    void *d1, *d2, *doo;
    aclrtMalloc(&d1, n * esz, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d2, n * esz, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&doo, esz, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(d1, n * esz, h1.data(), n * esz, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d2, n * esz, h2.data(), n * esz, ACL_MEMCPY_HOST_TO_DEVICE);

    int64_t dims[1] = {n}, dims_o[1] = {1}, strides[1] = {1};
    aclTensor* t1 = aclCreateTensor(dims, 1, adt, strides, 0, ACL_FORMAT_ND, dims, 1, d1);
    aclTensor* t2 = aclCreateTensor(dims, 1, adt, strides, 0, ACL_FORMAT_ND, dims, 1, d2);
    aclTensor* to = aclCreateTensor(dims_o, 1, adt, strides, 0, ACL_FORMAT_ND, dims_o, 1, doo);

    uint64_t ws_size = 0;
    aclOpExecutor* ex = nullptr;
    int rc = aclnnDotGetWorkspaceSize(t1, t2, to, &ws_size, &ex);
    printf("GetWorkspaceSize rc=%d ws=%lu\n", rc, (unsigned long)ws_size);
    if (rc) return 1;
    void* ws = nullptr;
    if (ws_size) aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST);
    rc = aclnnDot(ws, ws_size, ex, stream);
    printf("aclnnDot rc=%d\n", rc);
    if (rc) return 1;
    rc = aclrtSynchronizeStream(stream);
    printf("sync rc=%d\n", rc);
    if (rc) return 1;

    std::vector<char> ho(esz);
    aclrtMemcpy(ho.data(), esz, doo, esz, ACL_MEMCPY_DEVICE_TO_HOST);

    // 调试：dump x1 前 1536B（48 个 32B 对齐部分和槽，ACC=float）
    if (getenv("DUMP_SLOTS")) {
        char sb[1536];
        if (aclrtMemcpy(sb, 1536, d1, 1536, ACL_MEMCPY_DEVICE_TO_HOST) == 0) {
            for (int i = 0; i < 48; i++) {
                uint32_t b; float v;
                memcpy(&b, sb + i * 32, 4);
                memcpy(&v, sb + i * 32, 4);
                printf("slot%02d bits=%08x f=%g\n", i, b, v);
            }
        }
    }

    // golden
    double g = 0;
    long long gi = 0;
    for (int64_t i = 0; i < n; i++) {
        if (adt == ACL_INT32) {
            int32_t a, b;
            memcpy(&a, h1.data() + i * 4, 4);
            memcpy(&b, h2.data() + i * 4, 4);
            gi += (long long)a * b;
        } else {
            double a, b;
            if (esz == 4) {
                float fa, fb;
                memcpy(&fa, h1.data() + i * 4, 4);
                memcpy(&fb, h2.data() + i * 4, 4);
                a = fa; b = fb;
            } else {
                uint16_t ha, hb;
                memcpy(&ha, h1.data() + i * 2, 2);
                memcpy(&hb, h2.data() + i * 2, 2);
                if (adt == ACL_FLOAT16) {
                    // half decode
                    uint32_t sign = (uint32_t)(ha & 0x8000) << 16;
                    uint32_t e = (ha >> 10) & 0x1f, m = ha & 0x3ff;
                    uint32_t bits;
                    if (e == 0) { if (m == 0) bits = sign; else { e = 113; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; bits = sign | (e << 23) | (m << 13); } }
                    else if (e == 0x1f) bits = sign | 0x7f800000 | (m << 13);
                    else bits = sign | ((e + 112) << 23) | (m << 13);
                    { float t; __builtin_memcpy(&t, &bits, 4); a = t; }
                    uint32_t sign2 = (uint32_t)(hb & 0x8000) << 16;
                    uint32_t e2 = (hb >> 10) & 0x1f, m2 = hb & 0x3ff;
                    uint32_t bits2;
                    if (e2 == 0) { if (m2 == 0) bits2 = sign2; else { e2 = 113; while (!(m2 & 0x400)) { m2 <<= 1; e2--; } m2 &= 0x3ff; bits2 = sign2 | (e2 << 23) | (m2 << 13); } }
                    else if (e2 == 0x1f) bits2 = sign2 | 0x7f800000 | (m2 << 13);
                    else bits2 = sign2 | ((e2 + 112) << 23) | (m2 << 13);
                    { float t; __builtin_memcpy(&t, &bits2, 4); b = t; }
                } else {
                    uint32_t bitsa = ((uint32_t)ha) << 16, bitsb = ((uint32_t)hb) << 16;
                    { float t; __builtin_memcpy(&t, &bitsa, 4); a = t; }
                    { float t; __builtin_memcpy(&t, &bitsb, 4); b = t; }
                }
            }
            g += a * b;
        }
    }
    if (adt == ACL_INT32) {
        int32_t y;
        memcpy(&y, ho.data(), 4);
        printf("y = %d golden = %lld %s\n", y, gi, (y == (int32_t)gi) ? "OK" : "MISMATCH");
    } else {
        float y;
        if (esz == 4) memcpy(&y, ho.data(), 4);
        else {
            uint16_t h;
            memcpy(&h, ho.data(), 2);
            if (adt == ACL_FLOAT16) {
                uint32_t sign = (uint32_t)(h & 0x8000) << 16;
                uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
                uint32_t bits;
                if (e == 0) { if (m == 0) bits = sign; else { e = 113; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; bits = sign | (e << 23) | (m << 13); } }
                else if (e == 0x1f) bits = sign | 0x7f800000 | (m << 13);
                else bits = sign | ((e + 112) << 23) | (m << 13);
                __builtin_memcpy(&y, &bits, 4);
            } else {
                uint32_t bits = ((uint32_t)h) << 16;
                __builtin_memcpy(&y, &bits, 4);
            }
        }
        double tol = (adt == ACL_BF16) ? 1.56e-2 : 1e-3; // 题目 bf16 容差
        printf("y = %f golden = %f %s\n", y, (float)g, (fabs((double)y - g) <= tol + tol * fabs(g)) ? "OK" : "MISMATCH");
    }
    return 0;
}
