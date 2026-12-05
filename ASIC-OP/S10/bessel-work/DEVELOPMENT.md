# BesselI0e 算子开发文档

> 赛事：cannjudge.cn `asic-op-s10`（Ascend910B 平台自定义算子）
> 题目：BesselI0e（零阶贝塞尔函数 e^(-|x|)·I0(x)）
> **评测结果：✅ Pass（2026-12-04，submission `6b124f2685ad43bbe0fdb282`，Case 1-5 全部 precision_ratio=1）**

## 1. 任务规格

- 数学定义：`y = e^{-|x|} * I0(x)`（零阶第一类贝塞尔函数 × 指数衰减因子）
- 输入：`x`，0-8 维任意 ND shape
- 输出：`y`，与 `x` 同形同 dtype
- dtype：float32 / float16 / bfloat16
- 特殊值：`x=0 → y=1.0`；`x=±inf → y≈0`；`x=NaN → y=NaN`
- 容差极严（rtol ~1e-6 级），须用高精度逼近

## 2. 实现架构

```
多核切分（blockFactor = CeilDiv(totalNum, coreNum)，空核直接 return）
  └─ 每核分段循环（ubFactor 元素/段，双缓冲）
       CopyIn → Compute → CopyOut
```

### Compute（统一 fp32 域，A&S 9.8 分段逼近）

```
UpCast: half/bf16 → fp32（Cast；float 用 Muls ×1.0 按位复制）
a = min(|x|, 1e30)                     ← 防止 inf 参与 Newton 产生 NaN
mask = (a > 3.75)                       ← Compare，count 须 64 对齐

段 1（a <= 3.75）：y1 = e^{-a} * I0(a)
  t = a/3.75; s = t^2
  I0 = 1 + s*(C5 + s*(C4 + ... + s*C0))     ← 6 系数偶多项式（A&S 9.8.1），绝对误差 <= 1.6e-7
  y1 = I0 * Exp(-a)

段 2（a > 3.75）：y2 = h(t) * rsqrt(2*pi*a)，t = 3.75/a
  h(t): 7 阶拟合多项式（Horner），h(0)=1，最大相对误差 ~7e-7（fit_i0e.py 拟合）
  r = Rsqrt(2*pi*a)
  Newton 迭代一次: r = r*(3 - v*r^2)/2      ← 消除查表近似误差（vrec 仅 2^-9 精度，必须迭代）
  y2 = h * r

Select(mask, y2, y1) → WriteResult（fp32 直接 Mul 复制 / 降位 Cast RINT）
```

## 3. Tiling 设计

- `BYTES_PER_ELE = 46`：VECIN 双缓冲 8 + VECOUT 双缓冲 8（最坏 float）+ 7 个 fp32 VECCALC 28B + uint8 mask 1B
- `ubFactor = FloorAlign(FloorDiv(ubSize*9/10, 46), 256)`，下限 256
- tilingKey：fp16→MODE_0、fp32→MODE_1、bf16→MODE_2
- workspace：0
- tilingData：`totalNum / blockFactor / ubFactor`

## 4. 关键经验与踩坑

1. **vrec/Rsqrt 精度仅 2⁻⁹**：查表近似精度远不够（容差 1e-6 级）。必须加一次 Newton 迭代 `r = r*(3 - v*r^2)/2`，迭代后精度接近全精度。**硬件指令精度问题 CPU UT 测不出来**，必须 NPU 实测。
2. **inf 防护**：`x=+inf` 时 `2*pi*a = inf`，`Rsqrt(inf)` 本身 OK，但 Newton 的 `inf*r^2` 组合可能产生 `inf-inf=NaN`。先 `a = min(|x|, 1e30)` 钳制。
3. **Compare/Select 的 count 须 64 对齐（256B）**：`nc = ((n+63)/64)*64`，且相关缓冲按 `max(ubFactor, 64)` 分配，否则尾块越界。
4. **常量缓冲填满整个缓冲**（不是只填 n 个元素）：避免对齐区域读未初始化内存。
5. **模板 tilingKey**：`*_tpl_def.h` 的 `ASCENDC_TPL_UINT_DECL(schMode, N, ...)` 第二参数 = MODE 数 - 1，模板默认可能只有 2 个 MODE，缺 bf16。
6. **float 按位复制用 `Muls(dst, src, 1.0f)`**，不用 Cast，保留 -0/NaN/Inf 位型。
7. **分段函数在分段点连续**（3.75 处两段公式值一致），Select 切换无跳变。
8. h(t) 系数由 `fit_i0e.py`（scipy least_squares）对 mpmath 高精度参考值拟合，最大相对误差 ~7e-7。

## 5. 高精度参考与系数拟合

```bash
# mpmath 生成高精度 golden + 拟合 h(t) 系数（workdir = bessel-work）
python fit_i0e.py        # 输出 H_C0..H_C7 系数与误差报告
```

## 6. 构建与测试

```bash
# 编译（workdir = project/code）
bash build.sh -j8        # 产物: build/packages/vendors/bessel_i0e_custom

# 运行示例（本地 NPU）
source ~/Ascend/cann-9.1.0/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=$PWD/build/packages/vendors/bessel_i0e_custom
export LD_LIBRARY_PATH=$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH
./examples/run.sh

# 提交评测
python cannjudge_cli.py submit --dry-run && python cannjudge_cli.py submit
# 等 3 分钟后查询（submit 轮询的 Running/0 是假象）
python cannjudge_cli.py query --submission-id <id>
```

## 7. 文件清单（editable）

| 文件 | 作用 |
|---|---|
| `op_host/bessel_i0e_def.cpp` | 算子注册 |
| `op_host/bessel_i0e_infershape.cpp` | 输出 shape 推导（同输入） |
| `op_host/bessel_i0e_tiling.cpp` | 多核切分 + ubFactor + tilingKey |
| `op_kernel/bessel_i0e.h` | kernel 模板 `BesselI0e<T>`（分段逼近 + Newton） |
| `op_kernel/bessel_i0e.cpp` | 3 个 tilingKey 分支入口 |
| `op_kernel/bessel_i0e_tiling_data.h` | tiling 结构体 |
| `op_kernel/bessel_i0e_tiling_key.h` | tilingKey 枚举 |
| `fit_i0e.py`（存档根目录） | h(t) 系数拟合脚本 |

## 8. 评测记录

| 日期 | submission | 结果 |
|---|---|---|
| 2026-12-04 | `6b124f2685ad43bbe0fdb282` | **Pass**（Case 1-5 precision_ratio=1） |
