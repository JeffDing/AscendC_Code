// bessel_i0e 算子真机全覆盖测试：三种 dtype × 随机大数据/特殊值/边界元素数/8维/标量 + 性能
#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include "aclnn_bessel_i0e.h"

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

// ================= golden（double 域，级数 + 渐近展开，与 kernel 多项式逼近独立） =================
static double i0e_ref(double x) {
    if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
    if (std::isinf(x)) return 0.0;
    double a = std::fabs(x);
    if (a <= 30.0) {
        // I0(a) = sum_{k>=0} (a^2/4)^k / (k!)^2，逐项递推，乘 e^{-a}
        double half_a_sq = 0.25 * a * a;
        double term = 1.0, sum = 1.0;
        for (int k = 1; k < 300; k++) {
            term *= half_a_sq / (static_cast<double>(k) * static_cast<double>(k));
            sum += term;
            if (term < 1e-18 * sum) break;
        }
        return sum * std::exp(-a);
    }
    // 渐近展开：i0e(a) = 1/sqrt(2*pi*a) * (1 + t1 + t2 + ...)
    // t_0=1, t_{k+1} = t_k * (2k+1)^2 / (8a(k+1))
    double inv8a = 1.0 / (8.0 * a);
    double term = 1.0, sum = 1.0;
    for (int k = 0; k < 100; k++) {
        term *= (2.0 * k + 1.0) * (2.0 * k + 1.0) * inv8a / (static_cast<double>(k) + 1.0);
        sum += term;
        if (term < 1e-18 * sum) break;
    }
    return sum / std::sqrt(2.0 * 3.14159265358979323846 * a);
}

struct Tol {
    double atol, rtol;
};
static Tol tol_for(aclDataType dt) {
    if (dt == ACL_FLOAT) return {1.53e-5, 9.77e-4};
    if (dt == ACL_FLOAT16) return {1.95e-3, 1.95e-3};
    return {1.56e-2, 1.56e-2};
}

// 元素值统一解出为 double
static double elem_as_double(const char* base, size_t i, aclDataType dt) {
    if (dt == ACL_FLOAT) {
        float f;
        memcpy(&f, base + i * 4, 4);
        return f;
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
    size_t total = 0, bad = 0, nan_nan = 0, sign_zero = 0;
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
            if (a == g) continue;
            r.bad++;
            double d = std::fabs(a - g);
            if (d > r.max_abs_err) r.max_abs_err = d;
            continue;
        }
        double diff = std::fabs(a - g);
        if (diff > r.max_abs_err) r.max_abs_err = diff;
        if (std::fabs(g) > 0 && diff / std::fabs(g) > r.max_rel_err) r.max_rel_err = diff / std::fabs(g);
        if (a == 0.0 && g == 0.0) {
            bool sa = std::signbit(a), sg = std::signbit(g);
            if (sa != sg) r.sign_zero++;
            continue;
        }
        if (!(diff <= t.atol + t.rtol * std::fabs(g))) r.bad++;
    }
    return r;
}

// golden 生成（与输入同 dtype 的 host buffer）
static std::vector<char> make_golden(const std::vector<char>& in, size_t n, aclDataType dt) {
    std::vector<char> g(n * (dt == ACL_FLOAT ? 4 : 2));
    for (size_t i = 0; i < n; i++) {
        double x = elem_as_double(in.data(), i, dt);
        double y = i0e_ref(x);
        if (dt == ACL_FLOAT) {
            float f = static_cast<float>(y);
            memcpy(g.data() + i * 4, &f, 4);
        } else if (dt == ACL_FLOAT16) {
            uint16_t h = f32_to_half(static_cast<float>(y));
            memcpy(g.data() + i * 2, &h, 2);
        } else {
            uint16_t h = f32_to_bf16_rne(static_cast<float>(y));
            memcpy(g.data() + i * 2, &h, 2);
        }
    }
    return g;
}

// ================= 设备侧执行 =================
static int run_on_device(const std::vector<char>& in_host, std::vector<char>& out_host,
                         aclDataType dt, const std::vector<int64_t>& shape, int device,
                         int perf_iters, double* perf_ms) {
    size_t elemsz = (dt == ACL_FLOAT) ? 4 : 2;
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    size_t bytes = n * elemsz;

    check(aclrtSetDevice(device));
    aclrtStream stream;
    check(aclrtCreateStream(&stream));

    void* in_dev = nullptr;
    void* out_dev = nullptr;
    check(aclrtMalloc(&in_dev, std::max<size_t>(bytes, 1), ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMalloc(&out_dev, std::max<size_t>(bytes, 1), ACL_MEM_MALLOC_HUGE_FIRST));
    if (bytes) check(aclrtMemcpy(in_dev, bytes, in_host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; --i) strides[i - 2] = strides[i - 1] * shape[i - 1];
    const int64_t* dims = shape.empty() ? nullptr : shape.data();
    const int64_t* strides_p = strides.empty() ? nullptr : strides.data();
    aclTensor* in_t = aclCreateTensor(dims, shape.size(), dt, strides_p, 0, ACL_FORMAT_ND,
                                      dims, shape.size(), in_dev);
    aclTensor* out_t = aclCreateTensor(dims, shape.size(), dt, strides_p, 0, ACL_FORMAT_ND,
                                       dims, shape.size(), out_dev);
    if (!in_t || !out_t) return -1;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    int rc = aclnnBesselI0eGetWorkspaceSize(in_t, out_t, &ws_size, &executor);
    if (rc) return rc;
    void* ws = nullptr;
    if (ws_size) check(aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST));

    // 正确性一次
    rc = aclnnBesselI0e(ws, ws_size, executor, stream);
    if (rc) return rc;
    check(aclrtSynchronizeStream(stream));
    if (bytes) check(aclrtMemcpy(out_host.data(), bytes, out_dev, bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    if (perf_iters > 0) {
        for (int w = 0; w < 3; w++) check(aclnnBesselI0e(ws, ws_size, executor, stream));
        check(aclrtSynchronizeStream(stream));
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < perf_iters; it++) check(aclnnBesselI0e(ws, ws_size, executor, stream));
        check(aclrtSynchronizeStream(stream));
        auto t1 = std::chrono::high_resolution_clock::now();
        *perf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / perf_iters;
    }

    if (ws) check(aclrtFree(ws));
    aclDestroyTensor(in_t);
    aclDestroyTensor(out_t);
    check(aclrtFree(in_dev));
    check(aclrtFree(out_dev));
    check(aclrtDestroyStream(stream));
    return 0;
}

// ================= 测试用例 =================
struct Case {
    std::string name;
    aclDataType dt;
    std::vector<int64_t> shape;
    std::vector<char> input;
    int perf_iters = 0;
};

static void report(const Case& c, size_t n, const CompareResult& r, double perf_ms) {
    Tol t = tol_for(c.dt);
    bool ok = (r.bad == 0) && (r.sign_zero == 0);
    const char* dtname = (c.dt == ACL_FLOAT) ? "fp32" : (c.dt == ACL_FLOAT16) ? "fp16" : "bf16";
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << std::left << std::setw(28) << c.name
              << " dt=" << dtname << " n=" << n
              << " bad=" << r.bad << "/" << r.total
              << " maxAbs=" << std::scientific << std::setprecision(3) << r.max_abs_err
              << " maxRel=" << r.max_rel_err
              << " nanOK=" << r.nan_nan << " sign0=" << r.sign_zero;
    if (perf_ms > 0) {
        size_t bytes = n * ((c.dt == ACL_FLOAT) ? 4 : 2);
        double bw = 2.0 * bytes / (perf_ms * 1e6);
        std::cout << " | perf=" << std::fixed << std::setprecision(3) << perf_ms << "ms bw=" << std::setprecision(1) << bw << "GB/s";
    }
    std::cout << std::endl;
    if (!ok) g_failed_cases++;
}

static void run_case(const Case& c, int device) {
    size_t n = 1;
    for (auto d : c.shape) n *= static_cast<size_t>(d);
    std::vector<char> out(n * ((c.dt == ACL_FLOAT) ? 4 : 2));
    double perf_ms = 0;
    int rc = run_on_device(c.input, out, c.dt, c.shape, device, c.perf_iters, &perf_ms);
    if (rc) {
        std::cout << "[FAIL] " << c.name << " device rc=" << rc << std::endl;
        g_failed_cases++;
        return;
    }
    auto golden = make_golden(c.input, n, c.dt);
    CompareResult r = compare(out.data(), golden.data(), n, c.dt);
    report(c, n, r, perf_ms);
}

static void put_val(std::vector<char>& buf, size_t i, aclDataType dt, double v) {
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

static std::vector<char> random_input(aclDataType dt, size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> core_dist(-10.0, 10.0);
    std::uniform_real_distribution<double> edge_dist(3.0, 4.5);   // 3.75 分段边界密集
    std::uniform_real_distribution<double> tail_dist(-100.0, 100.0);
    std::uniform_real_distribution<double> big_dist(30.0, 60000.0);
    std::vector<char> buf(n * ((dt == ACL_FLOAT) ? 4 : 2));
    for (size_t i = 0; i < n; i++) {
        uint32_t r = rng() % 100;
        double v;
        if (r < 55) v = core_dist(rng);
        else if (r < 70) v = edge_dist(rng);
        else if (r < 90) v = tail_dist(rng);
        else v = big_dist(rng);
        if (rng() % 2) v = -v;
        put_val(buf, i, dt, v);
    }
    return buf;
}

static std::vector<char> special_input(aclDataType dt) {
    const double vals[] = {0.0, -0.0, 1e-40, -1e-40, 1e-10, -1e-10, 0.1, -0.1,
                           0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0,
                           3.7, -3.7, 3.74, -3.74, 3.75, -3.75, 3.76, -3.76,
                           4.0, -4.0, 5.0, -5.0, 10.0, -10.0, 20.0, -20.0,
                           30.0, -30.0, 50.0, -50.0, 88.0, -88.0, 89.0, -89.0,
                           100.0, -100.0, 1000.0, -1000.0, 1e5, -1e5, 1e10, -1e10,
                           1e30, -1e30, 65504.0, -65504.0,
                           INFINITY, -INFINITY, std::nan("")};
    std::vector<char> buf;
    size_t n = sizeof(vals) / sizeof(vals[0]);
    size_t wide = (dt == ACL_FLOAT) ? 4 : 2;
    buf.resize(n * wide);
    for (size_t i = 0; i < n; i++) put_val(buf, i, dt, vals[i]);
    return buf;
}

int main(int argc, char** argv) {
    int device = argc > 1 ? std::stoi(argv[1]) : 0;
    check(aclInit(nullptr));
    check(aclrtSetDevice(device));

    const size_t BIG = 8u * 1024 * 1024;
    std::vector<Case> cases;

    // 1. 特殊值（三种 dtype）
    const char* dts[] = {"spec_f32", "spec_f16", "spec_bf16"};
    aclDataType dtv[] = {ACL_FLOAT, ACL_FLOAT16, ACL_BF16};
    for (int i = 0; i < 3; i++)
        cases.push_back({dts[i], dtv[i], {55}, special_input(dtv[i])});

    // 2. 随机大数据（三种 dtype，多核多轮 UB）
    cases.push_back({"rand_big_f32", ACL_FLOAT, {BIG}, random_input(ACL_FLOAT, BIG, 1), 20});
    cases.push_back({"rand_big_f16", ACL_FLOAT16, {BIG}, random_input(ACL_FLOAT16, BIG, 2), 20});
    cases.push_back({"rand_big_bf16", ACL_BF16, {BIG}, random_input(ACL_BF16, BIG, 3), 20});

    // 3. 边界元素数（fp16，围绕 ubFactor=5120）
    for (size_t n : {1ull, 2ull, 48ull, 49ull, 255ull, 256ull, 257ull, 5120ull, 5121ull, 10240ull}) {
        cases.push_back({"edge_n" + std::to_string(n), ACL_FLOAT16, {n}, random_input(ACL_FLOAT16, n, static_cast<uint32_t>(n))});
    }

    // 4. 8 维与 0 维
    std::vector<char> d8 = random_input(ACL_FLOAT, 256, 7);
    cases.push_back({"rank8_f32", ACL_FLOAT, {2, 2, 2, 2, 2, 2, 2, 2}, d8});
    cases.push_back({"scalar_f32", ACL_FLOAT, {}, random_input(ACL_FLOAT, 1, 8)});

    for (auto& c : cases) run_case(c, device);

    check(aclrtResetDevice(device));
    check(aclFinalize());
    std::cout << (g_failed_cases ? "\nRESULT: FAILED (" + std::to_string(g_failed_cases) + " cases)\n"
                                 : "\nRESULT: ALL PASS\n");
    return g_failed_cases ? 1 : 0;
}
