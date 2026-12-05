// poisson_nll_loss 算子真机全覆盖测试：属性矩阵 × dtype × reduction × 多核/单核/标量/0-D/二次执行
// golden：fp64 域逐元素 + fp64 归约（比 torch fp32 域 golden 更严，容差取题目值）
#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include "aclnn_poisson_nll_loss.h"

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

// ================= host 侧 fp16 转换 =================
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

struct Tol {
    double atol, rtol;
};
static Tol tol_for(aclDataType dt) {
    if (dt == ACL_FLOAT) return {1.53e-5, 9.77e-4};
    return {1.95e-3, 1.95e-3}; // fp16
}

static double elem_as_double(const char* base, size_t i, aclDataType dt) {
    if (dt == ACL_FLOAT) {
        float f;
        memcpy(&f, base + i * 4, 4);
        return f;
    }
    uint16_t h;
    memcpy(&h, base + i * 2, 2);
    return half_to_f32(h);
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
            continue;
        }
        double diff = std::fabs(a - g);
        if (diff > r.max_abs_err) r.max_abs_err = diff;
        if (std::fabs(g) > 0 && diff / std::fabs(g) > r.max_rel_err) r.max_rel_err = diff / std::fabs(g);
        if (!(diff <= t.atol + t.rtol * std::fabs(g))) r.bad++;
    }
    return r;
}

// ================= golden（fp64 域独立计算） =================
struct Attrs {
    bool log_input = true;
    bool full = false;
    double eps = 1e-8;
    const char* reduction = "mean"; // none/sum/mean
};

static std::vector<char> make_golden(const std::vector<char>& x, const std::vector<char>& t,
                                     size_t n, aclDataType dt, const Attrs& a) {
    size_t elemsz = (dt == ACL_FLOAT) ? 4 : 2;
    std::vector<char> g(std::max<size_t>(elemsz, 1));
    if (n == 0) return g;
    double acc = 0.0;
    std::vector<double> elems(n);
    for (size_t i = 0; i < n; i++) {
        double xv = elem_as_double(x.data(), i, dt);
        double tv = elem_as_double(t.data(), i, dt);
        double loss;
        if (a.log_input) {
            loss = std::exp(xv) - tv * xv;
        } else {
            loss = xv - tv * std::log(xv + a.eps);
        }
        if (a.full && tv > 1.0) {
            loss += tv * std::log(tv) - tv + 0.5 * std::log(2.0 * M_PI * tv);
        }
        elems[i] = loss;
    }
    if (std::strcmp(a.reduction, "none") == 0) {
        // 逐元素输出
        g.resize(n * elemsz);
        for (size_t i = 0; i < n; i++) {
            if (dt == ACL_FLOAT) {
                float f = static_cast<float>(elems[i]);
                memcpy(g.data() + i * 4, &f, 4);
            } else {
                uint16_t h = f32_to_half(static_cast<float>(elems[i]));
                memcpy(g.data() + i * 2, &h, 2);
            }
        }
        return g;
    }
    // fp64 Kahan 归约
    double comp = 0.0;
    for (size_t i = 0; i < n; i++) {
        double tk = elems[i] - comp;
        double ny = acc + tk;
        comp = (ny - acc) - tk;
        acc = ny;
    }
    if (std::strcmp(a.reduction, "mean") == 0) acc /= static_cast<double>(n);
    if (dt == ACL_FLOAT) {
        float f = static_cast<float>(acc);
        memcpy(g.data(), &f, 4);
    } else {
        uint16_t h = f32_to_half(static_cast<float>(acc));
        memcpy(g.data(), &h, 2);
    }
    return g;
}

// ================= 设备侧执行 =================
static int run_on_device(const std::vector<char>& x_host, const std::vector<char>& t_host,
                         std::vector<char>& out_host, aclDataType dt, const std::vector<int64_t>& shape,
                         const Attrs& attrs, int device, int repeat, double* perf_ms) {
    size_t elemsz = (dt == ACL_FLOAT) ? 4 : 2;
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    size_t bytes = n * elemsz;
    size_t out_bytes = (std::strcmp(attrs.reduction, "none") == 0) ? bytes : elemsz;

    check(aclrtSetDevice(device));
    aclrtStream stream;
    check(aclrtCreateStream(&stream));

    void* x_dev = nullptr;
    void* t_dev = nullptr;
    void* out_dev = nullptr;
    check(aclrtMalloc(&x_dev, std::max<size_t>(bytes, 1), ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMalloc(&t_dev, std::max<size_t>(bytes, 1), ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMalloc(&out_dev, std::max<size_t>(out_bytes, 1), ACL_MEM_MALLOC_HUGE_FIRST));
    if (bytes) {
        check(aclrtMemcpy(x_dev, bytes, x_host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        check(aclrtMemcpy(t_dev, bytes, t_host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    int64_t dims[8];
    for (size_t i = 0; i < shape.size(); i++) dims[i] = shape[i];
    int64_t strides[8];
    {
        int64_t acc = 1;
        for (int i = (int)shape.size() - 1; i >= 0; i--) { strides[i] = acc; acc *= shape[i]; }
    }
    int64_t out_shape[1] = {static_cast<int64_t>(out_bytes / elemsz)};
    int64_t out_strides[1] = {1};
    bool is_none = std::strcmp(attrs.reduction, "none") == 0;
    aclTensor* x_t = aclCreateTensor(dims, shape.size(), dt, strides, 0, ACL_FORMAT_ND, dims, shape.size(), x_dev);
    aclTensor* t_t = aclCreateTensor(dims, shape.size(), dt, strides, 0, ACL_FORMAT_ND, dims, shape.size(), t_dev);
    aclTensor* out_t;
    if (is_none) {
        out_t = aclCreateTensor(dims, shape.size(), dt, strides, 0, ACL_FORMAT_ND, dims, shape.size(), out_dev);
    } else {
        out_t = aclCreateTensor(out_shape, 1, dt, out_strides, 0, ACL_FORMAT_ND, out_shape, 1, out_dev);
    }
    if (!x_t || !t_t || !out_t) return -1;

    char red[16];
    snprintf(red, sizeof(red), "%s", attrs.reduction);
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    int rc = aclnnPoissonNllLossGetWorkspaceSize(x_t, t_t, attrs.log_input, attrs.full, attrs.eps, red, out_t, &ws_size, &executor);
    if (rc) return rc;
    void* ws = nullptr;
    if (ws_size) check(aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST));

    // 正确性（repeat>1 时同一 executor 连跑，验证写输入缓冲不破坏二次执行）
    int runs = repeat > 0 ? repeat : 1;
    for (int w = 0; w < runs; w++) {
        rc = aclnnPoissonNllLoss(ws, ws_size, executor, stream);
        if (rc) return rc;
        check(aclrtSynchronizeStream(stream));
    }
    check(aclrtMemcpy(out_host.data(), out_bytes, out_dev, out_bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    if (perf_ms && repeat == 1) {
        // 性能：再跑 perf 轮（新 executor，仅计时）
        uint64_t ws2 = 0;
        aclOpExecutor* ex2 = nullptr;
        rc = aclnnPoissonNllLossGetWorkspaceSize(x_t, t_t, attrs.log_input, attrs.full, attrs.eps, red, out_t, &ws2, &ex2);
        if (!rc) {
            void* wsp = nullptr;
            if (ws2) check(aclrtMalloc(&wsp, ws2, ACL_MEM_MALLOC_HUGE_FIRST));
            for (int w = 0; w < 3; w++) check(aclnnPoissonNllLoss(wsp, ws2, ex2, stream));
            check(aclrtSynchronizeStream(stream));
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int it = 0; it < 20; it++) check(aclnnPoissonNllLoss(wsp, ws2, ex2, stream));
            check(aclrtSynchronizeStream(stream));
            auto t1 = std::chrono::high_resolution_clock::now();
            *perf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 20.0;
            if (wsp) check(aclrtFree(wsp));
        }
    }

    if (ws) check(aclrtFree(ws));
    aclDestroyTensor(x_t);
    aclDestroyTensor(t_t);
    aclDestroyTensor(out_t);
    check(aclrtFree(x_dev));
    check(aclrtFree(t_dev));
    check(aclrtFree(out_dev));
    check(aclrtDestroyStream(stream));
    return 0;
}

// ================= 测试用例 =================
struct Case {
    std::string name;
    aclDataType dt;
    std::vector<int64_t> shape;
    std::vector<char> x, t;
    Attrs attrs;
    int repeat = 0; // 0 = 不计性能不重复
    bool perf = false;
};

static void report(const Case& c, const CompareResult& r, double perf_ms) {
    bool ok = (r.bad == 0);
    const char* dtname = (c.dt == ACL_FLOAT) ? "fp32" : "fp16";
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << std::left << std::setw(30) << c.name
              << " dt=" << dtname
              << " bad=" << r.bad << "/" << r.total
              << " maxAbs=" << std::scientific << std::setprecision(3) << r.max_abs_err
              << " maxRel=" << r.max_rel_err
              << " nanOK=" << r.nan_nan << " infEq=" << r.inf_eq;
    if (perf_ms > 0) {
        std::cout << " | perf=" << std::fixed << std::setprecision(3) << perf_ms << "ms";
    }
    std::cout << std::endl;
    if (!ok) g_failed_cases++;
}

static std::vector<char> rand_data(size_t n, aclDataType dt, std::mt19937& rng,
                                   std::uniform_real_distribution<double>& dist) {
    std::vector<char> v(n * ((dt == ACL_FLOAT) ? 4 : 2));
    for (size_t i = 0; i < n; i++) {
        double d = dist(rng);
        if (dt == ACL_FLOAT) {
            float f = static_cast<float>(d);
            memcpy(v.data() + i * 4, &f, 4);
        } else {
            uint16_t h = f32_to_half(static_cast<float>(d));
            memcpy(v.data() + i * 2, &h, 2);
        }
    }
    return v;
}

int main(int argc, char** argv) {
    int device = argc > 1 ? std::stoi(argv[1]) : 0;
    try {
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));

        std::mt19937 rng(12345);
        std::uniform_real_distribution<double> dist_x(-2.0, 3.0);   // x 域（log 域预测值）
        std::uniform_real_distribution<double> dist_x_pos(0.5, 3.0); // log_input=false 场景用（保证 x+eps>0 定义域）
        std::uniform_real_distribution<double> dist_t(0.0, 20.0);   // 计数 target

        std::vector<Case> cases;
        auto push = [&](const std::string& name, aclDataType dt, std::vector<int64_t> shape,
                        std::vector<char> x, std::vector<char> t, Attrs a, int repeat = 0, bool perf = false) {
            cases.push_back({name, dt, shape, x, t, a, repeat, perf});
        };

        // 1. 模板示例场景复现：fp16 [4] log_input=false full=false eps=1e-6 none
        {
            std::vector<char> x(8), t(8);
            uint16_t xv[4] = {f32_to_half(0.0f), f32_to_half(0.0001f), f32_to_half(0.01f), f32_to_half(1.0f)};
            uint16_t tv[4] = {f32_to_half(1.0f), f32_to_half(2.0f), f32_to_half(3.0f), f32_to_half(4.0f)};
            memcpy(x.data(), xv, 8);
            memcpy(t.data(), tv, 8);
            Attrs a; a.log_input = false; a.full = false; a.eps = 1e-6; a.reduction = "none";
            push("basic_none_f16", ACL_FLOAT16, {4}, x, t, a);
        }
        // 2-13. 属性矩阵：dtype × log_input × full × reduction（随机数据）
        const char* reds[3] = {"none", "sum", "mean"};
        for (int di = 0; di < 2; di++) {
            aclDataType dt = (di == 0) ? ACL_FLOAT16 : ACL_FLOAT;
            for (int li = 0; li < 2; li++) {
                for (int fu = 0; fu < 2; fu++) {
                    for (int ri = 0; ri < 3; ri++) {
                        std::string name = std::string(di == 0 ? "f16" : "f32") + "_li" + std::to_string(li)
                            + "_fu" + std::to_string(fu) + "_" + reds[ri];
                        Attrs a;
                        a.log_input = (li == 1);
                        a.full = (fu == 1);
                        a.eps = 1e-6;
                        a.reduction = reds[ri];
                        size_t n = 997; // 非整块，验证尾块
                        auto x = rand_data(n, dt, rng, (li == 0) ? dist_x_pos : dist_x);
                        auto t = rand_data(n, dt, rng, dist_t);
                        push(name, dt, {static_cast<int64_t>(n)}, x, t, a);
                    }
                }
            }
        }
        // 14. Stirling 掩码边界：x=1，t = 0/0.5/1/1.5/2/3
        {
            std::vector<char> x(12), t(12);
            for (int i = 0; i < 6; i++) {
                uint16_t h = f32_to_half(1.0f);
                memcpy(x.data() + i * 2, &h, 2);
            }
            double tv[6] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0};
            for (int i = 0; i < 6; i++) {
                uint16_t h = f32_to_half(static_cast<float>(tv[i]));
                memcpy(t.data() + i * 2, &h, 2);
            }
            Attrs a; a.full = true; a.reduction = "none";
            push("stirling_edge_f16", ACL_FLOAT16, {6}, x, t, a);
        }
        // 15. 溢出：x=100（exp 上溢 inf）、x=-100 t=2（=200）、x=50 t=0（=inf）
        {
            std::vector<char> x(12), t(12);
            float xv[3] = {100.0f, -100.0f, 50.0f};
            float tv[3] = {1.0f, 2.0f, 0.0f};
            memcpy(x.data(), xv, 12);
            memcpy(t.data(), tv, 12);
            Attrs a; a.reduction = "none";
            push("overflow_f32", ACL_FLOAT, {3}, x, t, a);
        }
        // 16-17. N=1
        {
            auto x = rand_data(1, ACL_FLOAT, rng, dist_x);
            auto t = rand_data(1, ACL_FLOAT, rng, dist_t);
            Attrs a; a.reduction = "sum";
            push("n1_f32_sum", ACL_FLOAT, {1}, x, t, a);
        }
        {
            auto x = rand_data(1, ACL_FLOAT16, rng, dist_x);
            auto t = rand_data(1, ACL_FLOAT16, rng, dist_t);
            Attrs a; a.full = true; a.reduction = "mean";
            push("n1_f16_mean_full", ACL_FLOAT16, {1}, x, t, a);
        }
        // 18. 8 维 shape
        {
            size_t n = 2 * 3 * 4 * 5 * 6 * 7 * 8 * 9; // 362880
            auto x = rand_data(n, ACL_FLOAT, rng, dist_x);
            auto t = rand_data(n, ACL_FLOAT, rng, dist_t);
            Attrs a; a.reduction = "mean";
            push("dim8_f32_mean", ACL_FLOAT, {2, 3, 4, 5, 6, 7, 8, 9}, x, t, a);
        }
        // 19. 0-D 标量 mean
        {
            auto x = rand_data(1, ACL_FLOAT, rng, dist_x);
            auto t = rand_data(1, ACL_FLOAT, rng, dist_t);
            Attrs a; a.reduction = "mean";
            push("scalar_f32_mean", ACL_FLOAT, {}, x, t, a);
        }
        // 20-23. 大 N 多核：sum/mean 槽归约（fp32 20000>18432 阈值；fp16 40000>36864）
        {
            auto x = rand_data(20000, ACL_FLOAT, rng, dist_x);
            auto t = rand_data(20000, ACL_FLOAT, rng, dist_t);
            Attrs a; a.reduction = "sum";
            push("big_sum_f32", ACL_FLOAT, {20000}, x, t, a, 3, true); // 同 executor 连跑 3 次
        }
        {
            auto x = rand_data(20000, ACL_FLOAT, rng, dist_x);
            auto t = rand_data(20000, ACL_FLOAT, rng, dist_t);
            Attrs a; a.full = true; a.reduction = "mean";
            push("big_mean_f32_full", ACL_FLOAT, {20000}, x, t, a, 3, true);
        }
        {
            auto x = rand_data(40000, ACL_FLOAT16, rng, dist_x);
            auto t = rand_data(40000, ACL_FLOAT16, rng, dist_t);
            Attrs a; a.reduction = "sum";
            push("big_sum_f16", ACL_FLOAT16, {40000}, x, t, a, 3, true);
        }
        {
            auto x = rand_data(40000, ACL_FLOAT16, rng, dist_x);
            auto t = rand_data(40000, ACL_FLOAT16, rng, dist_t);
            Attrs a; a.full = true; a.reduction = "mean";
            push("big_mean_f16_full", ACL_FLOAT16, {40000}, x, t, a, 3, true);
        }
        // 24-25. 大 N none：多核逐元素
        {
            auto x = rand_data(100000, ACL_FLOAT16, rng, dist_x);
            auto t = rand_data(100000, ACL_FLOAT16, rng, dist_t);
            Attrs a; a.full = true; a.reduction = "none";
            push("big_none_f16", ACL_FLOAT16, {100000}, x, t, a, 0, true);
        }
        {
            auto x = rand_data(100000, ACL_FLOAT, rng, dist_x);
            auto t = rand_data(100000, ACL_FLOAT, rng, dist_t);
            Attrs a; a.reduction = "none";
            push("big_none_f32", ACL_FLOAT, {100000}, x, t, a, 0, true);
        }
        // 26. 同值 mean 归约精度（fp32 50000×0.7）
        {
            std::vector<char> x(200000), t(200000);
            for (size_t i = 0; i < 50000; i++) {
                float f = 0.7f;
                memcpy(x.data() + i * 4, &f, 4);
                memcpy(t.data() + i * 4, &f, 4);
            }
            Attrs a; a.reduction = "mean";
            push("sameval_mean_f32", ACL_FLOAT, {50000}, x, t, a);
        }
        // 27. eps=0 边界（log_input=false，x>0 保证定义域）
        {
            std::vector<char> x(8), t(8);
            float xv[2] = {1.0f, 2.0f};
            float tv[2] = {3.0f, 4.0f};
            memcpy(x.data(), xv, 8);
            memcpy(t.data(), tv, 8);
            Attrs a; a.log_input = false; a.eps = 0.0; a.reduction = "none";
            push("eps0_none_f32", ACL_FLOAT, {2}, x, t, a);
        }

        for (auto& c : cases) {
            size_t n = 1;
            for (int64_t d : c.shape) n *= static_cast<size_t>(d);
            size_t elemsz = (c.dt == ACL_FLOAT) ? 4 : 2;
            size_t out_elems = (std::strcmp(c.attrs.reduction, "none") == 0) ? n : 1;
            std::vector<char> golden = make_golden(c.x, c.t, n, c.dt, c.attrs);
            std::vector<char> out(out_elems * elemsz);
            double perf_ms = 0;
            int rc = run_on_device(c.x, c.t, out, c.dt, c.shape, c.attrs, device, c.repeat, c.perf ? &perf_ms : nullptr);
            if (rc) {
                std::cout << "[FAIL] " << std::left << std::setw(30) << c.name << " rc=" << rc << std::endl;
                g_failed_cases++;
                continue;
            }
            CompareResult r = compare(out.data(), golden.data(), out_elems, c.dt);
            report(c, r, perf_ms);
        }

        std::cout << (g_failed_cases == 0 ? "ALL PASS" : "FAILED") << " (" << g_failed_cases << " failed)" << std::endl;
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return g_failed_cases == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "EXC: " << e.what() << std::endl;
        return 2;
    }
}
