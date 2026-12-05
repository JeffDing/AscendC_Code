/*!
 * \file test_full.cpp
 * \brief ReduceLogSumExp 全覆盖测试：多 rank/axes/keep_dims/dtype/大 shape/多核模式/二次执行
 * 主机 double 精度算 golden，逐元素按题目容差校验。
 */
#include "sample_support.h"
#include "aclnn_reduce_log_sum_exp.h"
#include <cstring>
#include <cmath>
#include <limits>

// ---------- 随机与位转换 ----------
static uint64_t gSeed = 0x12345678ULL;
static uint32_t rnd() {
    gSeed = gSeed * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(gSeed >> 33);
}
static float rndF(float lo, float hi) {
    return lo + (hi - lo) * (rnd() & 0xFFFFFF) / float(0x1000000);
}
// fp32 -> fp16 (RNE)
static uint16_t f32ToF16(float v) {
    uint32_t x; std::memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = ((x >> 23) & 0xFFu) - 127;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u); // inf
    if (exp < -14) { // subnormal / zero
        uint32_t m = mant | 0x800000u;
        uint32_t shift = static_cast<uint32_t>(-14 - exp);
        if (shift > 24) return static_cast<uint16_t>(sign); // 0
        uint32_t out = m >> shift;
        if ((m >> (shift - 1)) & 1u) out += 1; // RNE（忽略更低位近似）
        return static_cast<uint16_t>(sign | out);
    }
    uint32_t bits = static_cast<uint32_t>(exp + 15) << 10;
    bits |= mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    uint32_t halfway = 1u << 12;
    if (rem > halfway || (rem == halfway && (bits & 1u))) bits += 1;
    return static_cast<uint16_t>(sign | bits);
}
// fp32 -> bf16 (RNE)
static uint16_t f32ToBf16(float v) {
    uint32_t x; std::memcpy(&x, &v, 4);
    uint32_t lsb = (x >> 16) & 1u;
    uint32_t rounded = (x + 0x7FFFu + lsb) & 0xFFFF0000u;
    return static_cast<uint16_t>(rounded >> 16);
}
static double widenF16(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = std::ldexp(static_cast<float>(mant), -24);
    } else if (exp == 31) {
        uint32_t b = sign | 0x7F800000u | (mant << 13);
        std::memcpy(&v, &b, 4);
        return sign ? -v : v;
    } else {
        uint32_t b = sign | ((exp - 15 + 127) << 23) | (mant << 13);
        std::memcpy(&v, &b, 4);
    }
    return sign ? -static_cast<double>(v) : static_cast<double>(v);
}
static double widenBf16(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return static_cast<double>(f);
}

// ---------- 用例 ----------
struct Case {
    const char* name;
    std::vector<int64_t> shape;
    std::vector<int64_t> axes;
    bool keep;
    int dtype;            // 0=fp32 1=fp16 2=bf16
    bool twice = false;   // 同 executor 二次执行
    float lo = -30.0f, hi = 30.0f;
    bool infCase = false;
};

static const Case cases[] = {
    {"r0_empty", {}, {}, false, 0, true},
    {"r1_basic", {17}, {0}, false, 0},
    {"r1_keep", {17}, {0}, true, 0},
    {"r1_neg", {17}, {-1}, true, 0},
    {"r2_ax0", {6, 8}, {0}, false, 0},
    {"r2_ax1", {6, 8}, {1}, true, 0},
    {"r2_all", {6, 8}, {0, 1}, false, 0},
    {"r2_rev", {6, 8}, {1, 0}, false, 0},
    {"r3_ax1", {2, 3, 4}, {1}, true, 0},
    {"r3_neglast", {2, 3, 4}, {-1}, false, 0},
    {"r3_02", {2, 3, 4}, {0, 2}, true, 0},
    {"r3_rev", {2, 3, 4}, {2, 0}, false, 0},
    {"r4_13", {2, 3, 4, 5}, {1, 3}, true, 0},
    {"r4_negmix", {2, 3, 4, 5}, {-3, 1}, false, 0},
    {"r4_all", {2, 3, 4, 5}, {0, 1, 2, 3}, false, 0},
    {"r5_024", {2, 2, 2, 2, 2}, {0, 2, 4}, true, 0},
    {"r8_odd", {2, 2, 2, 2, 2, 2, 2, 2}, {1, 3, 5, 7}, true, 0},
    {"r4_negcontig", {2, 3, 4, 5}, {-1, 2}, true, 0},
    {"mode1_cont", {100000, 10}, {1}, false, 0},
    {"mode1_row", {100000, 60}, {0}, true, 0},
    {"mode0_big", {3, 100000}, {1}, false, 0, false, -30, 30},
    {"mc1", {3, 1000}, {1}, false, 0},
    {"mc2", {5, 200}, {1}, false, 0},
    {"mc3", {3, 130}, {1}, false, 0},
    {"mc4", {2, 70}, {1}, false, 0},
    {"mode2_slot", {1000000, 2}, {0}, false, 0, true},
    {"colchunk_fp16", {20000, 9000}, {0}, false, 1, false, -20, 20},
    {"fp16_all", {6, 8}, {0, 1}, false, 1},
    {"bf16_mid", {2, 3, 4}, {1}, true, 2},
    {"bf16_mode1", {100000, 10}, {1}, false, 2},
    {"fp16_mode2", {500000, 2}, {0}, false, 1, true},
    {"inf_case", {4, 8}, {1}, true, 0, false, 0, 0, true},
};

// ---------- golden ----------
static void goldenCase(const Case& c, const std::vector<double>& x, std::vector<double>& out) {
    int64_t total = 1;
    for (auto d : c.shape) total *= d;
    // 归约维集合
    std::vector<bool> red(c.shape.size(), false);
    for (auto a : c.axes) red[static_cast<size_t>(a + c.shape.size()) % c.shape.size()] = true;
    // 输入 strides
    std::vector<int64_t> xs(c.shape.size(), 1);
    for (size_t i = c.shape.size(); i > 1; --i) xs[i - 2] = xs[i - 1] * c.shape[i - 1];
    // 非归约维（输出维，保持原序）
    std::vector<int64_t> kd;
    for (size_t i = 0; i < c.shape.size(); i++) {
        if (!red[i]) kd.push_back(static_cast<int64_t>(i));
    }
    int64_t oTotal = 1;
    for (auto k : kd) oTotal *= c.shape[static_cast<size_t>(k)];
    // 输出维 stride
    std::vector<int64_t> os(kd.size(), 1);
    for (size_t i = kd.size(); i > 1; --i) os[i - 2] = os[i - 1] * c.shape[static_cast<size_t>(kd[i - 1])];
    // 归约总量
    int64_t redTotal = 1;
    for (size_t i = 0; i < c.shape.size(); i++) {
        if (red[i]) redTotal *= c.shape[i];
    }
    out.assign(oTotal > 0 ? oTotal : 1, 0.0);
    for (int64_t o = 0; o < oTotal; o++) {
        std::vector<int64_t> coords(c.shape.size(), 0);
        int64_t t = o;
        for (size_t j = 0; j < kd.size(); j++) {
            int64_t k = kd[j];
            coords[static_cast<size_t>(k)] = (t / os[j]) % c.shape[static_cast<size_t>(k)];
            t %= os[j]; // 余数交给更低阶输出维
        }
        // 第一遍：求 max（真正的 max-shift 要求先定 max 再累加）
        double m = -std::numeric_limits<double>::infinity();
        for (int64_t r = 0; r < redTotal; r++) {
            int64_t tr = r;
            int64_t addr = 0;
            for (size_t i = c.shape.size(); i > 0; --i) {
                size_t k = i - 1;
                if (red[k]) {
                    int64_t coord = tr % c.shape[k];
                    tr /= c.shape[k];
                    addr += coord * xs[k];
                } else {
                    addr += coords[k] * xs[k];
                }
            }
            if (x[addr] > m) m = x[addr];
        }
        // 第二遍：Σ exp(x-m)
        double s = 0.0;
        for (int64_t r = 0; r < redTotal; r++) {
            int64_t tr = r;
            int64_t addr = 0;
            for (size_t i = c.shape.size(); i > 0; --i) {
                size_t k = i - 1;
                if (red[k]) {
                    int64_t coord = tr % c.shape[k];
                    tr /= c.shape[k];
                    addr += coord * xs[k];
                } else {
                    addr += coords[k] * xs[k];
                }
            }
            s += std::exp(x[addr] - m);
        }
        out[o] = (m == -std::numeric_limits<double>::infinity())
                     ? -std::numeric_limits<double>::infinity()
                     : m + std::log(s);
    }
}

// ---------- 主流程 ----------
int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));

        int passCnt = 0, failCnt = 0;
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
            const Case& c = cases[ci];
            gSeed = 0x12345678ULL + ci * 7919ULL; // 确定性
            int64_t total = 1;
            for (auto d : c.shape) total *= d;
            size_t esize = c.dtype == 0 ? 4 : 2;
            // 生成量化输入（double 域，golden 与 device 共用同一份）
            std::vector<double> xd(total);
            std::vector<char> xBytes(total * esize);
            for (int64_t i = 0; i < total; i++) {
                double v;
                if (c.infCase) {
                    v = (i % 8 == 0) ? -std::numeric_limits<double>::infinity() : rndF(-5.0f, 5.0f);
                } else {
                    v = rndF(c.lo, c.hi);
                }
                if (c.dtype == 1) v = widenF16(f32ToF16(static_cast<float>(v)));
                if (c.dtype == 2) v = widenBf16(f32ToBf16(static_cast<float>(v)));
                xd[i] = v;
                if (c.dtype == 1) {
                    uint16_t h = f32ToF16(static_cast<float>(v));
                    std::memcpy(xBytes.data() + i * 2, &h, 2);
                } else if (c.dtype == 2) {
                    uint16_t b = f32ToBf16(static_cast<float>(v));
                    std::memcpy(xBytes.data() + i * 2, &b, 2);
                } else {
                    float f = static_cast<float>(v);
                    std::memcpy(xBytes.data() + i * 4, &f, 4);
                }
            }
            std::vector<double> golden;
            goldenCase(c, xd, golden);

            // 输出 shape：keep=false 删除归约维；keep=true 归约维置 1
            std::vector<bool> red(c.shape.size(), false);
            for (auto a : c.axes) red[static_cast<size_t>(a + c.shape.size()) % c.shape.size()] = true;
            std::vector<int64_t> oShape;
            for (size_t i = 0; i < c.shape.size(); i++) {
                if (!red[i]) {
                    oShape.push_back(c.shape[i]);
                } else if (c.keep) {
                    oShape.push_back(1);
                }
            }
            if (oShape.empty()) oShape.push_back(1);
            int64_t oTotal = 1;
            for (auto d : oShape) oTotal *= d;

            void* xDev = nullptr;
            check(aclrtMalloc(&xDev, std::max<size_t>(total * esize, 1), ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclrtMemcpy(xDev, total * esize, xBytes.data(), total * esize, ACL_MEMCPY_HOST_TO_DEVICE));
            aclTensor* xt = aclCreateTensor(c.shape.data(), c.shape.size(),
                c.dtype == 0 ? ACL_FLOAT : (c.dtype == 1 ? ACL_FLOAT16 : ACL_BF16),
                nullptr, 0, ACL_FORMAT_ND, nullptr, 0, xDev);
            void* yDev = nullptr;
            check(aclrtMalloc(&yDev, std::max<size_t>(oTotal * esize, 1), ACL_MEM_MALLOC_HUGE_FIRST));
            aclTensor* yt = aclCreateTensor(oShape.data(), oShape.size(),
                c.dtype == 0 ? ACL_FLOAT : (c.dtype == 1 ? ACL_FLOAT16 : ACL_BF16),
                nullptr, 0, ACL_FORMAT_ND, nullptr, 0, yDev);
            aclIntArray* axes = aclCreateIntArray(c.axes.data(), c.axes.size());
            if (!xt || !yt || !axes) throw std::runtime_error("acl create failed");

            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnReduceLogSumExpGetWorkspaceSize(xt, axes, c.keep, yt, &size, &executor));
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));

            auto runOnce = [&]() {
                check(aclnnReduceLogSumExp(workspace, size, executor, stream));
                check(aclrtSynchronizeStream(stream));
                std::vector<char> yBytes(oTotal * esize);
                check(aclrtMemcpy(yBytes.data(), oTotal * esize, yDev, oTotal * esize, ACL_MEMCPY_DEVICE_TO_HOST));
                // 校验
                double atol = c.dtype == 0 ? 1.53e-5 : (c.dtype == 1 ? 1.95e-3 : 1.56e-2);
                double rtol = c.dtype == 0 ? 9.77e-4 : (c.dtype == 1 ? 1.95e-3 : 1.56e-2);
                int64_t bad = 0;
                double maxDiff = 0.0;
                for (int64_t o = 0; o < oTotal; o++) {
                    double actual;
                    if (c.dtype == 0) {
                        float f; std::memcpy(&f, yBytes.data() + o * 4, 4);
                        actual = f;
                    } else {
                        uint16_t h; std::memcpy(&h, yBytes.data() + o * 2, 2);
                        if (c.dtype == 1) {
                            uint32_t sign = (h & 0x8000u) << 16;
                            uint32_t exp = (h >> 10) & 0x1Fu;
                            uint32_t mant = h & 0x3FFu;
                            float f;
                            if (exp == 0) f = std::ldexp(static_cast<float>(mant), -24);
                            else if (exp == 31) {
                                uint32_t b = sign | 0x7F800000u | (mant << 13);
                                std::memcpy(&f, &b, 4);
                            } else {
                                uint32_t b = sign | ((exp - 15 + 127) << 23) | (mant << 13);
                                std::memcpy(&f, &b, 4);
                            }
                            actual = f;
                        } else {
                            uint32_t b = static_cast<uint32_t>(h) << 16;
                            float f; std::memcpy(&f, &b, 4);
                            actual = f;
                        }
                    }
                    double g = golden[o];
                    if (std::isnan(g)) continue;
                    double diff = std::abs(actual - g);
                    if (diff > maxDiff) maxDiff = diff;
                    if (diff > atol + rtol * std::abs(g)) bad++;
                }
                return std::make_pair(bad, maxDiff);
            };

            int64_t bad1 = 0, bad2 = 0;
            try {
                auto r1 = runOnce();
                bad1 = r1.first;
                if (c.twice) {
                    auto r2 = runOnce();
                    bad2 = r2.first;
                }
            } catch (const std::exception& e) {
                std::cerr << "[FAIL] " << c.name << " exception: " << e.what() << std::endl;
                failCnt++;
                continue;
            }
            bool ok = (bad1 == 0) && (c.twice ? bad2 == 0 : true);
            if (ok) {
                passCnt++;
                std::cout << "[PASS] " << c.name << " oTotal=" << oTotal << std::endl;
            } else {
                failCnt++;
                std::cout << "[FAIL] " << c.name << " bad1=" << bad1 << " bad2=" << bad2 << std::endl;
            }
            aclDestroyTensor(xt);
            aclDestroyTensor(yt);
            aclDestroyIntArray(axes);
            if (workspace) check(aclrtFree(workspace));
            check(aclrtFree(xDev));
            check(aclrtFree(yDev));
        }
        std::cout << "TOTAL pass=" << passCnt << " fail=" << failCnt << std::endl;
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return failCnt == 0 ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
