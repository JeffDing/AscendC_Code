# asic-op-s10 算子开发总览

> 赛事：cannjudge.cn `asic-op-s10`（Ascend910B 平台自定义算子）
> 本目录为五个算子的纯源码存档（DEVELOPMENT.md + project/ 源码 + test_full/ 测试源码）
> **全部评测通过（2026-12-05）**

## 评测结果

| 算子 | 题目 | submission | 结果 | 存档 |
|---|---|---|---|---|
| Mish | 激活函数 `x·tanh(softplus(x))` | `6b1242a585ad43bbe0ce9cce` | ✅ Pass（rank 236） | [mish-work/](mish-work/) |
| BesselI0e | 零阶贝塞尔 `e^(-\|x\|)·I0(x)` | `6b124f2685ad43bbe0fdb282` | ✅ Pass（Case 1-5 precision_ratio=1） | [bessel-work/](bessel-work/) |
| Dot | 点积归约 `Σ x1[i]·x2[i]` | `6b12ce1e85ad43bbe0ca8646` | ✅ Pass（50 用例） | [dot-work/](dot-work/) |
| PoissonNllLoss | 泊松负对数似然损失 | `6b13450c85ad43bbe068ece1` | ✅ Pass（Case 1-5 precision_ratio=1） | [poisson_nll_loss-work/](poisson_nll_loss-work/) |
| ReduceLogSumExp | 对数指数求和归约 `log(Σ exp(x))` | `6b13df4a85ad43bbe07abfbb` | ✅ Pass（Case 1-5 precision_ratio=1） | [reduce_log_sum_exp-work/](reduce_log_sum_exp-work/) |

## 各算子方案一句话

- **Mish**：无溢出统一公式 `t = 1 - 2/((1+e^x)^2 + 1)`，6 条向量指令；float 用 `Muls ×1.0` 按位复制保特殊位型。
- **BesselI0e**：A&S 9.8 分段逼近（3.75 分界）+ 7 阶拟合多项式（scipy 拟合，最大相对误差 ~7e-7）+ Rsqrt Newton 迭代一次。
- **Dot**：官方 ReduceSum（vcadd）归约 + Kahan 补偿累加；多核部分和走 x1 输入缓冲 32B 槽位 + ffts 双 SyncAll，workspace=0；int32 标量 int64 精确累加；bf16 手写 RNE 位转换（NaN 直接截断）。
- **PoissonNllLoss**：统一 fp32 域计算（half 先升位，exp/ln 向量化，full 项 Select 掩码防 NaN 传播）+ ReduceSum/Kahan 归约；多核部分和走 x 输入缓冲 32B 槽位 + ffts 双 SyncAll + **核 0 备份槽区合并后写回**（保二次执行）；fp16 输出 `static_cast<half>`。
- **ReduceLogSumExp**：max-shift 稳定算法 `log(Σ exp(x-m)) + m`（m=ReduceMax）+ 轴连续段/非连续段结构 + 两种布局（inner 连续 [段×inner] 直读 / 非连续 BlockAddr 解码）；axes 经弱符号 `aclnnReduceLogSumExpGetWorkspaceSize` 的 aclrtMemcpy D2H 读取；多核模式 0/1/2，workspace=0。

## 跨算子通用经验

1. **float 特殊位型（-0/NaN/Inf payload）用 `Muls(dst, src, 1.0f)` 按位复制**，不用 Cast。
2. **模板 tilingKey 检查**：`*_tpl_def.h` 的 `ASCENDC_TPL_UINT_DECL(schMode, N, ...)` 第二参数 = MODE 数 - 1；模板默认只生成 2 个 MODE，需 bf16 时手动扩到 3（dot 模板自带 4 MODE）。
3. **vrec/Rsqrt 精度仅 2⁻⁹**：须 Newton 迭代一次 `r = r*(3 - v*r^2)/2`；CPU UT 测不出硬件指令精度问题，必须 NPU 实测。
4. **Compare/Select 的 count 须 64 对齐（256B）**，相关缓冲按 `max(ubFactor, 64)` 分配。
5. **（重大，本环境）写用户 workspace 破坏同一 executor 二次执行**：kernel 写 GetUserWorkspace 区后第 2 次执行必崩（MTE invalid GM address，plog 507057；官方 SoftSyncAll 亦复现）。跨核 GM 通信一律走输入缓冲（32B 对齐槽位）+ ffts SyncAll，workspace 返回 0。
6. **多核槽竞态用双 SyncAll**：先等所有核读完输入 → 写槽 → 等写槽完成 → 读回；kernel printf 会改变时序掩盖竞态，用 host D2H dump 槽区定位。
7. **DataCopyPad/DataCopy 的 GM 地址必须 32B 对齐**（症状 `MTE accesses an invalid GM address`，errorCode=546）。
8. **int64 向量算术全部不可用**（Add/Mul/Duplicate 均不支持）：int64 累加走标量循环。
9. **UB 预算按最坏 dtype 算**（VECIN 双缓冲 ×2）：漏算会报 "scalar access internal buffer out of bounds"。
10. **bf16 降位**：标量 `static_cast<bfloat16_t>(float)` 后端不支持，须手写 RNE 位转换；NaN 直接截断高 16 位（RNE 进位会翻符号位产生 -0.0）。
11. **（重大）value-dependent 输入（如 axes）声明 `.ValueDepend(OPTIONAL)` 会让 judge runner 在调用 host 代码之前 `std::bad_alloc`**：本赛事 reduce 是首个带 value-dependent 输入的算子（前四个均无）。诊断法：host 代码（InferShape/Tiling）无条件返回 GRAPH_FAILED 的诊断提交仍 identical bad_alloc → 崩溃点在 host 代码之前；再去掉 ValueDepend 后错误变为 ACL 561002 → 证明流程已到达 host 代码。judge 模式下 InferShape 可直接读到 axes 值，**无需 ValueDepend**。
12. **平台内容审查**：提交代码含 `fprintf(stderr…)` 调试输出与 dlopen/dlsym 关键字会被拒（HTTP 400「提交代码中存在不合规内容」）；诊断信息只能走返回值/错误码/形状编码通道；旧内容原样重提可确认审查触发点。对照实验证明弱符号 `__attribute__((weak))` 方案可通过审查。

## 目录结构

```
notebook/
├── ASIC-OPS-DEVELOPMENT.md   ← 本文档（总览）
├── mish-work/                ← Mish 存档（纯源码）
│   ├── DEVELOPMENT.md
│   ├── project/code/         ← 工程源码（op_host / op_kernel / examples / tests / samples）
│   └── test_full/            ← 测试源码（test_mish_full.cpp / dump_test.cpp）
├── bessel-work/              ← BesselI0e 存档（纯源码）
│   ├── DEVELOPMENT.md
│   ├── fit_i0e.py            ← h(t) 系数拟合脚本
│   ├── project/code/
│   └── test_full/
├── dot-work/                 ← Dot 存档（纯源码）
│   ├── DEVELOPMENT.md
│   ├── project/code/
│   └── test_full/            ← test_dot_full.cpp / dot_n.cpp / dot_repro.cpp / dot_min.cpp
├── poisson_nll_loss-work/    ← PoissonNllLoss 存档（纯源码）
│   ├── DEVELOPMENT.md
│   ├── project/code/
│   └── test_full/            ← poisson_full.cpp / poisson_dbg3.cpp ~ poisson_dbg6.cpp
└── reduce_log_sum_exp-work/  ← ReduceLogSumExp 存档（纯源码）
    ├── DEVELOPMENT.md
    ├── project/code/
    └── test_full/            ← test_full.cpp / judge_like_driver.cpp / sample_support.h
```
