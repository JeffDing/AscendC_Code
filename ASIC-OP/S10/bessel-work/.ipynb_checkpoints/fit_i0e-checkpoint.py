# 验证 A&S 9.8.1 + 拟合 h(t) 的 fp32 全链路精度
import numpy as np
import torch

def i0e_ref(a):
    return torch.special.i0e(torch.tensor(a, dtype=torch.float64)).numpy()

# A&S 9.8.1: I0(a) = 1 + s*(3.5156229 + s*(3.0899421 + s*(1.2067492 + s*(0.2659732 + s*(0.0360768 + s*0.0045813)))))
# 其中 s = t^2, t = a/3.75, |a| <= 3.75, 绝对误差 <= 1.6e-7
AS = np.array([3.5156229, 3.0899421, 1.2067492, 0.2659732, 0.0360768, 0.0045813])

# 段 2 拟合: h(t) = i0e(a)*sqrt(2*pi*a), t = 3.75/a in (0,1]
N2 = 20000
t2 = np.linspace(0.0, 1.0, N2)
a2 = 3.75 / t2
a2[0] = 1e30
h2 = i0e_ref(a2) * np.sqrt(2 * np.pi * a2)
DEG2 = 7
c2 = np.polyfit(t2, h2, DEG2)
c2_32 = np.array(c2, dtype=np.float32)
AS_32 = np.array(AS, dtype=np.float32)

def horner_fp32(c, x):
    acc = np.float32(c[0])
    for ci in c[1:]:
        acc = np.float32(acc * np.float32(x))
        acc = np.float32(acc + np.float32(ci))
    return acc

# 全链路 fp32 模拟（含每步舍入）
def i0e_fp32(a):
    a = np.float32(np.abs(np.float32(a)))
    # 段 1: I0 poly * exp(-a)
    t = np.float32(a * np.float32(1.0 / 3.75))
    s = np.float32(t * t)
    I0 = AS_32[-1]
    for ci in AS_32[-2::-1]:
        I0 = np.float32(I0 * s)
        I0 = np.float32(I0 + ci)
    I0 = np.float32(I0 * s)
    I0 = np.float32(I0 + 1.0)
    e = np.float32(np.exp(np.float32(-a)))  # 硬件 Exp ~0.5ulp, 用 fp32 exp 模拟
    y1 = np.float32(I0 * e)
    # 段 2: h(t) * rsqrt(2*pi*a)
    tt = np.float32(np.float32(3.75) / a) if a > 0 else np.float32(0.0)
    h = horner_fp32(c2_32, tt)
    v = np.float32(a * np.float32(2 * np.pi))
    r = np.float32(1.0 / np.sqrt(v)) if v > 0 and np.isfinite(v) else np.float32(0.0)
    # Newton 一步: r = r*(3 - v*r^2)/2
    if np.isfinite(r) and r > 0:
        r2 = np.float32(r * r)
        vr2 = np.float32(v * r2)
        w = np.float32(np.float32(1.5) - np.float32(0.5 * vr2))
        r = np.float32(r * w)
    y2 = np.float32(h * r)
    sel = a > np.float32(3.75)
    return np.where(sel, y2, y1)

a_test = np.concatenate([
    np.linspace(0, 3.75, 50000, dtype=np.float64),
    np.linspace(3.7500001, 300, 50000, dtype=np.float64),
    np.array([0.0, 1e-40, 3.75, 3.750001, 10.0, 50.0, 100.0, 1e10, 1e30], dtype=np.float64),
])
y_true = i0e_ref(a_test)
y_approx = np.array([i0e_fp32(a) for a in a_test])

err = np.abs(y_approx - y_true)
atol, rtol = 1.53e-5, 9.77e-4
tol = atol + rtol * np.abs(y_true)
bad = err > tol
print("最大绝对误差 =", np.max(err))
print("最大相对误差 =", np.max(err / np.maximum(np.abs(y_true), 1e-300)))
print("超容差点数:", np.sum(bad), "/", len(a_test))
if np.any(bad):
    for i in np.where(bad)[0][:10]:
        print(f"  a={a_test[i]:.6g} approx={y_approx[i]:.9g} true={y_true[i]:.9g} err={err[i]:.3e}")

# 边界连续性检查
a_b = np.array([3.749, 3.75, 3.751])
yb = np.array([i0e_fp32(a) for a in a_b])
print("\n边界连续性:", yb, "跳变 =", yb[2] - yb[1])

print("\n// seg2 h(t) 系数 (deg %d, fp32)" % DEG2)
print("constexpr float H_COEF[] = {")
for ci in c2_32:
    print("    %.9gf," % ci)
print("};")
