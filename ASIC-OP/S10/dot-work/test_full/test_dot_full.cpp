// dot 算子真机全覆盖测试：四 dtype × 随机大数据/特殊值/边界元素数/大 N + 性能
// golden：浮点 fp64 累加、int32 int64 累加（与 kernel 的 fp32 标量域独立）
#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include "aclnn_dot.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <limits>
#include <random>
#include <string>
#include <vector>

static int g_failed_cases = 0;

static void check(int rc) {
    if (rc) throw std::runtime_error("ACL error " + std::to_string(rc));
}

// ================= host 侧 fp16/bf16 转换 =================
static float half_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 113;
            while (!(man & 0x400u)) { man <<= 1; exp--; }
            man &= 0x3ffu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint16_t f32_to_half(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp = (bits >> 23) & 0xffu;
    uint32_t man = bits & 0x7fffffu;
    if (exp == 0xff) return static_cast<uint16_t>(sign | 0x7c00u | (man ? 0x200u : 0));
    int e = static_cast<int>(exp) - 112;
    if (e >= 0x1f) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        man |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(13 - e);
        uint32_t h = man >> shift;
        uint32_t rem = man & ((1u << shift) - 1);
        uint32_t half_pt = 1u << (shift - 1);
        if (rem > half_pt || (rem == half_pt && (h & 1))) h++;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(e) << 10) | (man >> 13);
    uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;
    return static_cast<uint16_t>(sign | h);
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t low = bits & 0xffffu;
    uint32_t h = bits >> 16;
    if ((low > 0x8000u) || (low == 0x8000u && (h & 1))) h++;
    return static_cast<uint16_t>(h);
}

struct Tol {
    double atol, rtol;
    bool exact;  // int32 精确匹配
};
static Tol tol_for(aclDataType dt) {
    if (dt == ACL_FLOAT) return {1.53e-5, 9.77e-4, false};
    if (dt == ACL_FLOAT16) return {1.95e-3, 1.95e-3, false};
    if (dt == ACL_BF16) return {1.56e-2, 1.56e-2, false};
    return {0.0, 0.0, true};
}

// 元素值统一解出为 double（int32 也经 double）
static double elem_as_double(const char* base, size_t i, aclDataType dt) {
    if (dt == ACL_FLOAT) {
        float f;
        memcpy(&f, base + i * 4, 4);
        return f;
    }
    if (dt == ACL_INT32) {
        int32_t v;
        memcpy(&v, base + i * 4, 4);
        return static_cast<double>(v);
    }
    uint16_t h;
    memcpy(&h, base + i * 2, 2);
    if (dt == ACL_FLOAT16) return half_to_f32(h);
    float f;
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    memcpy(&f, &bits, 4);
    return f;
}

struct CompareResult {
    size_t total = 0, bad = 0, nan_nan = 0, inf_eq = 0;
    double max_abs_err = 0.0, max_rel_err = 0.0;
};

static CompareResult compare(const char* out, const char* golden, size_t n, aclDataType dt) {
    CompareResult r;
    Tol t = tol_for(dt);
    r.total = n;
    for (size_t i = 0; i < n; i++) {
        double a = elem_as_double(out, i, dt);
        double g = elem_as_double(golden, i, dt);
        if (std::isnan(a) && std::isnan(g)) { r.nan_nan++; continue; }
        if (std::isnan(a) || std::isnan(g)) { r.bad++; continue; }
        if (std::isinf(a) || std::isinf(g)) {
            if (a == g) { r.inf_eq++; continue; }
            r.bad++;
            double d = std::fabs(a - g);
            if (d > r.max_abs_err) r.max_abs_err = d;
            continue;
        }
        double diff = std::fabs(a - g);
        if (diff > r.max_abs_err) r.max_abs_err = diff;
        if (std::fabs(g) > 0 && diff / std::fabs(g) > r.max_rel_err) r.max_rel_err = diff / std::fabs(g);
        if (t.exact) {
            if (a != g) r.bad++;
        } else {
            if (!(diff <= t.atol + t.rtol * std::fabs(g))) r.bad++;
        }
    }
    return r;
}

// ================= golden（独立算法：fp64 / int64 顺序累加） =================
static std::vector<char> make_golden(const std::vector<char>& x1, const std::vector<char>& x2,
                                     size_t n, aclDataType dt) {
    std::vector<char> g(dt == ACL_INT32 ? 4 : (dt == ACL_FLOAT ? 4 : 2));
    if (dt == ACL_INT32) {
        int64_t acc = 0;
        for (size_t i = 0; i < n; i++) {
            int32_t a, b;
            memcpy(&a, x1.data() + i * 4, 4);
            memcpy(&b, x2.data() + i * 4, 4);
            acc += static_cast<int64_t>(a) * static_cast<int64_t>(b);
        }
        int32_t y = static_cast<int32_t>(acc);
        memcpy(g.data(), &y, 4);
        return g;
    }
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc += elem_as_double(x1.data(), i, dt) * elem_as_double(x2.data(), i, dt);
    }
    if (dt == ACL_FLOAT) {
        float f = static_cast<float>(acc);
        memcpy(g.data(), &f, 4);
    } else if (dt == ACL_FLOAT16) {
        uint16_t h = f32_to_half(static_cast<float>(acc));
        memcpy(g.data(), &h, 2);
    } else {
        uint16_t h = f32_to_bf16_rne(static_cast<float>(acc));
        memcpy(g.data(), &h, 2);
    }
    return g;
}

// ================= 设备侧执行 =================
static int run_on_device(const std::vector<char>& x1_host, const std::vector<char>& x2_host,
                         std::vector<char>& out_host, aclDataType dt, int64_t n, int device,
                         int perf_iters, double* perf_ms) {
    size_t elemsz = (dt == ACL_FLOAT || dt == ACL_INT32) ? 4 : 2;
    size_t bytes = static_cast<size_t>(n) * elemsz;

    check(aclrtSetDevice(device));
    aclrtStream stream;
    check(aclrtCreateStream(&stream));

    void* x1_dev = nullptr;
    void* x2_dev = nullptr;
    void* out_dev = nullptr;
    check(aclrtMalloc(&x1_dev, std::max<size_t>(bytes, 1), ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMalloc(&x2_dev, std::max<size_t>(bytes, 1), ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMalloc(&out_dev, elemsz, ACL_MEM_MALLOC_HUGE_FIRST));
    if (bytes) {
        check(aclrtMemcpy(x1_dev, bytes, x1_host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        check(aclrtMemcpy(x2_dev, bytes, x2_host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    int64_t dims_in[1] = {n};
    int64_t dims_out[1] = {1};
    int64_t strides_in[1] = {1};
    int64_t strides_out[1] = {1};
    aclTensor* x1_t = aclCreateTensor(dims_in, 1, dt, strides_in, 0, ACL_FORMAT_ND, dims_in, 1, x1_dev);
    aclTensor* x2_t = aclCreateTensor(dims_in, 1, dt, strides_in, 0, ACL_FORMAT_ND, dims_in, 1, x2_dev);
    aclTensor* out_t = aclCreateTensor(dims_out, 1, dt, strides_out, 0, ACL_FORMAT_ND, dims_out, 1, out_dev);
    if (!x1_t || !x2_t || !out_t) return -1;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    int rc = aclnnDotGetWorkspaceSize(x1_t, x2_t, out_t, &ws_size, &executor);
    if (rc) return rc;
    void* ws = nullptr;
    if (ws_size) check(aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST));

    // 正确性一次
    rc = aclnnDot(ws, ws_size, executor, stream);
    if (rc) return rc;
    check(aclrtSynchronizeStream(stream));
    check(aclrtMemcpy(out_host.data(), elemsz, out_dev, elemsz, ACL_MEMCPY_DEVICE_TO_HOST));

    if (perf_iters > 0) {
        for (int w = 0; w < 3; w++) check(aclnnDot(ws, ws_size, executor, stream));
        check(aclrtSynchronizeStream(stream));
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < perf_iters; it++) check(aclnnDot(ws, ws_size, executor, stream));
        check(aclrtSynchronizeStream(stream));
        auto t1 = std::chrono::high_resolution_clock::now();
        *perf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / perf_iters;
    }

    if (ws) check(aclrtFree(ws));
    aclDestroyTensor(x1_t);
    aclDestroyTensor(x2_t);
    aclDestroyTensor(out_t);
    check(aclrtFree(x1_dev));
    check(aclrtFree(x2_dev));
    check(aclrtFree(out_dev));
    check(aclrtDestroyStream(stream));
    return 0;
}

// ================= 测试用例 =================
struct Case {
    std::string name;
    aclDataType dt;
    int64_t n;
    std::vector<char> x1, x2;
    int perf_iters = 0;
};

static void report(const Case& c, const CompareResult& r, double perf_ms) {
    bool ok = (r.bad == 0);
    const char* dtname = (c.dt == ACL_FLOAT) ? "fp32" : (c.dt == ACL_FLOAT16) ? "fp16"
                         : (c.dt == ACL_BF16) ? "bf16" : "int32";
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << std::left << std::setw(28) << c.name
              << " dt=" << dtname << " n=" << c.n
              << " bad=" << r.bad << "/" << r.total
              << " maxAbs=" << std::scientific << std::setprecision(3) << r.max_abs_err
              << " maxRel=" << r.max_rel_err
              << " nanOK=" << r.nan_nan << " infEq=" << r.inf_eq;
    if (perf_ms > 0) {
        size_t bytes = static_cast<size_t>(c.n) * ((c.dt == ACL_FLOAT || c.dt == ACL_INT32) ? 4 : 2);
        double bw = 2.0 * bytes / (perf_ms * 1e6);
        std::cout << " | perf=" << std::fixed << std::setprecision(3) << perf_ms << "ms bw=" << std::setprecision(1) << bw << "GB/s";
    }
    std::cout << std::endl;
    if (!ok) g_failed_cases++;
}

static void run_case(const Case& c, int device) {
    std::vector<char> out(4);
    double perf_ms = 0;
    int rc = run_on_device(c.x1, c.x2, out, c.dt, c.n, device, c.perf_iters, &perf_ms);
    if (rc) {
        std::cout << "[FAIL] " << c.name << " device rc=" << rc << std::endl;
        g_failed_cases++;
        return;
    }
    auto golden = make_golden(c.x1, c.x2, static_cast<size_t>(c.n), c.dt);
    CompareResult r = compare(out.data(), golden.data(), 1, c.dt);
    report(c, r, perf_ms);
}

static void put_fval(std::vector<char>& buf, size_t i, aclDataType dt, double v) {
    if (dt == ACL_FLOAT) {
        float f = (std::isnan(v)) ? std::nanf("") : static_cast<float>(v);
        memcpy(buf.data() + i * 4, &f, 4);
    } else if (dt == ACL_FLOAT16) {
        uint16_t h;
        if (std::isnan(v)) h = 0x7e00;
        else if (std::isinf(v)) h = (v > 0) ? 0x7c00 : 0xfc00;
        else h = f32_to_half(static_cast<float>(v));
        memcpy(buf.data() + i * 2, &h, 2);
    } else {
        uint16_t h;
        if (std::isnan(v)) h = 0x7fc0;
        else if (std::isinf(v)) h = (v > 0) ? 0x7f80 : 0xff80;
        else h = f32_to_bf16_rne(static_cast<float>(v));
        memcpy(buf.data() + i * 2, &h, 2);
    }
}

static std::vector<char> random_finput2(aclDataType dt, size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(-10.0, 10.0);
    std::vector<char> buf(n * ((dt == ACL_FLOAT) ? 4 : 2));
    for (size_t i = 0; i < n; i++) put_fval(buf, i, dt, dist(rng));
    return buf;
}

static std::vector<char> random_iinput(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> dist(-1000, 1000);
    std::vector<char> buf(n * 4);
    for (size_t i = 0; i < n; i++) {
        int32_t v = dist(rng);
        memcpy(buf.data() + i * 4, &v, 4);
    }
    return buf;
}

static std::vector<char> special_finput(aclDataType dt) {
    const double vals[] = {0.0, -0.0, 1e-30, -1e-30, 1e-10, -1e-10, 0.1, -0.1,
                           0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0,
                           10.0, -10.0, 100.0, -100.0, 1000.0, -1000.0,
                           1e5, -1e5, 1e10, -1e10, 1e20, -1e20, 1e30, -1e30,
                           65504.0, -65504.0, 3.4e38, -3.4e38,
                           INFINITY, -INFINITY, std::nan("")};
    size_t n = sizeof(vals) / sizeof(vals[0]);
    std::vector<char> buf(n * ((dt == ACL_FLOAT) ? 4 : 2));
    for (size_t i = 0; i < n; i++) put_fval(buf, i, dt, vals[i]);
    return buf;
}

static std::vector<char> special_iinput() {
    const int32_t vals[] = {0, -1, 1, 2, -2, 100, -100, 65535, -65535, 65536,
                            2147483647, -2147483648, 1073741824, -1073741824,
                            46341, -46341, 303700049, -303700049};
    size_t n = sizeof(vals) / sizeof(vals[0]);
    std::vector<char> buf(n * 4);
    for (size_t i = 0; i < n; i++) memcpy(buf.data() + i * 4, &vals[i], 4);
    return buf;
}

int main(int argc, char** argv) {
    int device = argc > 1 ? std::stoi(argv[1]) : 0;
    check(aclInit(nullptr));
    check(aclrtSetDevice(device));

    const int64_t BIG = 8 * 1024 * 1024;
    std::vector<Case> cases;

    // 1. 特殊值（四 dtype）
    cases.push_back({"spec_f32", ACL_FLOAT, 37, special_finput(ACL_FLOAT), special_finput(ACL_FLOAT)});
    cases.push_back({"spec_f16", ACL_FLOAT16, 37, special_finput(ACL_FLOAT16), special_finput(ACL_FLOAT16)});
    cases.push_back({"spec_bf16", ACL_BF16, 37, special_finput(ACL_BF16), special_finput(ACL_BF16)});
    cases.push_back({"spec_i32", ACL_INT32, 17, special_iinput(), special_iinput()});

    // 2. 随机大数据（四 dtype，多核多轮 UB）
    cases.push_back({"rand_big_f32", ACL_FLOAT, BIG, random_finput2(ACL_FLOAT, BIG, 1), random_finput2(ACL_FLOAT, BIG, 11), 20});
    cases.push_back({"rand_big_f16", ACL_FLOAT16, BIG, random_finput2(ACL_FLOAT16, BIG, 2), random_finput2(ACL_FLOAT16, BIG, 12), 20});
    cases.push_back({"rand_big_bf16", ACL_BF16, BIG, random_finput2(ACL_BF16, BIG, 3), random_finput2(ACL_BF16, BIG, 13), 20});
    cases.push_back({"rand_big_i32", ACL_INT32, BIG, random_iinput(BIG, 4), random_iinput(BIG, 14), 20});

    // 3. 边界元素数（围绕各 dtype 的 ubFactor）
    for (int64_t n : {1, 2, 3, 255, 256, 257, 1023, 1024, 1025, 7168, 7169, 11008, 11009, 14592, 14593, 1024000}) {
        cases.push_back({"edge_n" + std::to_string(n), ACL_FLOAT16, n,
                         random_finput2(ACL_FLOAT16, static_cast<size_t>(n), static_cast<uint32_t>(n)),
                         random_finput2(ACL_FLOAT16, static_cast<size_t>(n), static_cast<uint32_t>(n) + 100)});
        cases.push_back({"edgei_n" + std::to_string(n), ACL_INT32, n,
                         random_iinput(static_cast<size_t>(n), static_cast<uint32_t>(n)),
                         random_iinput(static_cast<size_t>(n), static_cast<uint32_t>(n) + 100)});
    }

    // 4. 大 N（int32 标量路径压力测试，2^30 级）
    cases.push_back({"huge_i32", ACL_INT32, 1073741824,
                     random_iinput(1073741824, 21), random_iinput(1073741824, 22), 5});

    for (auto& c : cases) run_case(c, device);

    check(aclrtResetDevice(device));
    check(aclFinalize());
    std::cout << (g_failed_cases ? "\nRESULT: FAILED (" + std::to_string(g_failed_cases) + " cases)\n"
                                 : "\nRESULT: ALL PASS\n");
    return g_failed_cases ? 1 : 0;
}
