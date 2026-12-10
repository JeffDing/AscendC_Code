# BigIntShift 算子开发报告

> 任务：完成 CANNJudge 平台 BigIntShift（批量跨字逻辑移位）算子开发
> 题目：https://cannjudge.cn/public/ladder_december/big_int_shift
> 平台芯片：昇腾 910B4（CANN 9.1.0）｜本地验证芯片：910B3
> 最终结果：**平台评测 20/20 全部通过** ✅

---

## 一、任务概述

### 1.1 算子语义

输入 `x` 为形状 `[B, L]` 的 uint32 矩阵，每行表示一个完整的 `32×L` 位无符号整数（低字在前，第 0 列为最低有效字）。对整行表示的完整整数执行定宽逻辑移位：

- **逻辑左移**（`direction="left"`，默认）：`Y = (X × 2^s) mod 2^W`
- **逻辑右移**（`direction="right"`）：`Y = floor(X / 2^s)`
- `W = 32L`；`s ≥ W` 时整行输出零；`s = 0` 时原样输出

跨字移位的核心：单个输出字 `y[j]` 最多依赖两个相邻输入字（左移依赖 `x[j-s32]` 与 `x[j-s32-1]`；右移依赖 `x[j+s32]` 与 `x[j+s32+1]`），各行独立，不允许比特跨行传递。

### 1.2 输入约束

| 参数 | 约束 |
|---|---|
| `B` | 1 ≤ B ≤ 1048576 |
| `L` | 1 ≤ L ≤ 128 |
| `B × L` | ≤ 8388608 |
| `shift` | 0 ≤ shift ≤ 2147483647 |
| 精度 | 精确整数运算，rtol=atol=tol=0 |

### 1.3 工程类型

`gitcode_template_noopapi` 传统算子工程（op_host + op_kernel），共 **7 个可编辑文件**，本次修改了其中 4 个：

| 文件 | 是否修改 | 说明 |
|---|---|---|
| `op_host/big_int_shift_def.cpp` | 否 | 模板已正确（uint32/ND/属性定义） |
| `op_host/big_int_shift_infershape.cpp` | 否 | 模板已正确（输出 shape = 输入 shape） |
| `op_host/big_int_shift_tiling.cpp` | **是** | Tiling 实现 |
| `op_kernel/big_int_shift_tiling_data.h` | **是** | TilingData 结构体扩展 |
| `op_kernel/big_int_shift_tiling_key.h` | 否 | 模板已正确 |
| `op_kernel/big_int_shift.cpp` | **是** | Kernel 入口 |
| `op_kernel/big_int_shift.h` | **是** | Kernel 类实现（核心） |

---

## 二、实现方案

### 2.1 算法设计

**分治拆分**：shift = 32×s32 + sb，整字移位（s32）与跨字拼接（sb）分离处理。

**偏移加载**：以 tile 起始 GM 偏移 `t0` 为基准，一次加载含跨字依赖的连续区间到 UB：

- 左移：加载 `x[t0-s32-1 .. t0-s32+tileSize+1)`，共 `tileSize+1+s32` 个元素，`a[j]=loadBuf[j+1]`，`b[j]=loadBuf[j]`
- 右移：加载 `x[t0+s32 .. t0+s32+tileSize+1)`，共 `tileSize+1` 个元素，`a[j]=loadBuf[j]`，`b[j]=loadBuf[j+1]`

**边界处理**（各行独立的跨行进位清零）：

| 方向 | a 置零条件 | b 置零条件 |
|---|---|---|
| 左移 | `(j % L) < s32` | `(j % L) < s32+1` |
| 右移 | `(j % L) ≥ L-s32` | `(j % L) ≥ L-s32-1` |

**标量逐元素计算**：`GetValue`/`SetValue` 精确处理每个字（见 §4.3 对向量化尝试的说明）。

### 2.2 Host Tiling 实现

- **Shape 解析**：支持 `[B,L]`、一维 `[L]`、以及高维展平（最后一维为 L）
- **属性读取**：`GetAttrs()->GetInt(0)` 读 shift、`GetStr(1)` 读 direction（与 def.cpp 中属性顺序一致）
- **多核切分**：`blockFactor = CeilAlign(CeilDiv(B×L, coreNum), L)`，保证每核处理整行
- **UB 切分**：
  - `loadBuf`：`align8(ubFactor + s32eff + 2)` 元素（偏移加载 + 跨字依赖）
  - `yBuf`：`align8(ubFactor)` 元素
  - 预留 16KB 安全余量（SAFETY_MARGIN）给 TPipe 内部管理
  - `UB_FACTOR_CAP = 8192` 控制单 tile 规模
- **zeroRow 标记**：`shift ≥ 32×L` 时置 1，kernel 走整行清零快路径

### 2.3 Kernel 实现结构

```
Process()
 ├─ zeroRow==1 → ProcessZeroRow()   // Duplicate(0) + 输出
 ├─ shift==0   → ProcessCopy()     // 原样拷贝
 └─ 否则       → ProcessShift()    // 偏移加载 + 逐字移位
                   每 tile:
                     1. 计算偏移加载参数（gmStart/loadCount/aBase/bBase）
                     2. clamp 处理 [0,total) 边界（前缀/后缀零）
                     3. DataCopy/DataCopyPad 加载到 loadBuf
                     4. PipeBarrier<PIPE_ALL> 同步 MTE2→S
                     5. 逐元素：GetValue 读 a/b → 位运算拼接管 → SetValue 写 y
                     6. 输出 DataCopy/DataCopyPad 写回 GM
```

**数据搬运对齐策略**：`actualLoad % 8 == 0` 时用 `DataCopy` 快路径（32B 对齐），否则 `DataCopyPad` + `isPad=true` 显式右侧补零。

---

## 三、开发过程中的关键问题

### 3.1 变量遮蔽模板参数（编译错误）

```cpp
int64_t T = cur;   // ❌ 遮蔽模板参数 T
```
编译报错 "declaration of 'T' shadows template parameter"。修复：模板参数改名 `DT`，局部变量改名 `tileSize`。

### 3.2 跨行进位污染（首测 1/6 失败）

首测用例第 3 行（输入全零）输出 `[1, 0]` 而非 `[0, 0]`。

**根因**：偏移加载把前一行末字（`x[3]=2147483648`）装入 `loadBuf[0]`，作为本行首字的 b 源参与 OR——跨行比特泄漏。

**修复**：输出前加行边界条件，左移 `aOk = aOk && (j%L)>=s32`、`bOk = bOk && (j%L)>=(s32+1)`；右移对称置零行尾 `a`/`b`。

### 3.3 TilingData 过大导致框架误读

`GET_TILING_DATA_WITH_STRUCT` 宏在编译期由 Python 脚本生成（`convert_from_bytes` 内建反序列化），宏展开后 kernel 直接内嵌常量。调试中发现 `DBG` 打印与 `DBG2` 打印值不一致，一度误判为成员变量被 UB 分配覆盖——最终确认宏机制工作正常，调试打印本身引入了干扰。

### 3.4 ⭐ UB 溢出导致 vector core exception（Case 20 根因，最终修复）

**现象**：平台评测 Case 20 报 `ACL error 507035`（`ACL_ERROR_RT_VECTOR_CORE_EXCEPTION`），`returncode=2` 立即失败（非超时）；其余 19 个用例全部通过。本地 43 个用例（含大 B×大 L×极端 shift）全部通过，无法复现。

**排查过程**（多轮提交均 19/20，尝试过的方案）：

| # | 方案 | 本地结果 | 平台 Case 20 |
|---|---|---|---|
| 1 | UB 上限 16384/8192/4096 | 43/43 | Runtime Error |
| 2 | DataCopy/DataCopyPad 快路径切换 | 43/43 | Runtime Error |
| 3 | blockFactor/ubFactor 对齐到 8×L | 43/43 | Runtime Error |
| 4 | GM 加载地址 32B 对齐（alignedGmStart） | 43/43 | Runtime Error |
| 5 | 全程 DataCopy（消除 DataCopyPad） | 43/43 | Runtime Error |
| 6 | SetFlag/WaitFlag 替代 PipeBarrier | 43/43 | Runtime Error |
| 7 | 向量化重写（ShiftLeft/ShiftRight/Or） | 引入正确性 bug，掩码逻辑与行边界交互易错 | 放弃 |

**根因**（用户提示"检查代码哪里不对 + 平台是 910B4"后锁定）：

`shift` 属性上限为 `2147483647`（int32 最大），`s32 = shift/32` 可达 **67108863**。而 `Init` 无条件按 `ubFactor + s32 + 2` 分配 loadBuf：

```cpp
int64_t loadElems = ubFactor + s32 + 2;   // ❌ zeroRow 路径下 s32 是死值
```

当 Case 20 为 **zeroRow 用例**（shift ≥ 32L，走 `ProcessZeroRow`，根本不做偏移加载）时，loadBuf 试图分配 `8192 + 67108863 + 2 ≈ 65 万个字 × 4B ≈ 256MB`，**远超 256KB UB → UB 溢出 → vector core exception**。910B4 上立即崩溃；本地用例恰好未覆盖"超大 shift + zeroRow"组合，且 UB 溢出的硬件表现可能随芯片代际不同，故本地无法复现。

**修复**（`big_int_shift.h` Init）：

```cpp
// zeroRow==1（shift>=width）时走 ProcessZeroRow，不做偏移加载；
// 此时 s32 可能极大（shift 可达 2^31-1），不能按 s32 分配 loadBuf，否则 UB 溢出。
// zeroRow==0 时 shift<width=32*L，故 s32<L，loadElems 有界。
int64_t s32eff = (td_->zeroRow == 1) ? 0 : td_->s32;
int64_t loadElems = ubFactor + s32eff + 2;
```

修复后：本地新增 zeroRow 大 shift 用例 6/6 通过，平台 Case 20 通过，**最终 20/20 全部通过**。

---

## 四、性能与优化讨论

### 4.1 性能现状

- 标量方案（`GetValue`/`SetValue` 逐元素）：每元素 2 次 GetValue + 1 次 SetValue（S 管道标量通路）
- 平台耗时参考：Case 13（B=131072, L=12）约 6.2s；Case 15 约 4.1s

### 4.2 向量化尝试与放弃原因

曾实现向量版（两个独立对齐源缓冲区 aBuf/bBuf + ShiftLeft/ShiftRight/Or + 输出掩码），但存在两个根本困难：

1. **源对齐冲突**：偏移加载要求 `a` 源起点对齐 32B，但非首 tile 时 `aBase - prefixZeros ≡ 1 (mod 8)`（左移），源地址非对齐，向量指令不可用
2. **行边界掩码与"输出边界"语义混淆**：输出位置 0 在左移时是有效数据（`a<<sb`），不能按"b 源边界 s32+1 个字"置零——掩码置的是**输入源**边界，不是输出位置，需区分两类掩码，实现极易出错（多次验证失败）

已验证正确的标量版本 43/43 通过，不以牺牲正确性换性能。

### 4.3 后续可优化方向（如需提性能）

- 首 tile（prefixZeros=0）时 a/b 源均对齐，可走向量路径，其余走标量——预计收益 30-50%
- 行边界掩码可改为向量 `Duplicate` 模板 + SetValue 补零点（每行 s32+1 次），成本远低于逐元素标量循环
- 尾 tile 非对齐时用 Duplicate 补齐到 8 倍数后 DataCopy

---

## 五、最终交付

- **平台评测：20/20 Pass**（CANNJudge 910B4，CANN 9.1.0）
- **提交 ID：`6b1b34ec85ad43bbe038749f`**
- **本地回归**：
  - sample 首用例 PASSED
  - 43 用例综合测试（L=1~128、B=1~8388608、左右移、shift=0~4097、zeroRow 全零行）43/43
  - zeroRow 超大 shift（2^31-1）专项用例 6/6

### 可编辑文件最终状态

1. `op_kernel/big_int_shift_tiling_data.h` — TilingData 11 字段（totalNum/blockFactor/ubFactor/shift/direction/wordLen/width/s32/sb/zeroRow）
2. `op_kernel/big_int_shift.h` — Kernel 类（Init/ProcessZeroRow/ProcessCopy/ProcessShift；含 UB 溢出修复）
3. `op_kernel/big_int_shift.cpp` — Kernel 入口（仅实现 mode 1 = uint32_t）
4. `op_host/big_int_shift_tiling.cpp` — Host Tiling（shape/属性解析、多核/UB 切分、zeroRow 标记）

---

## 六、经验教训

1. **UB 分配必须考虑属性参数的极端取值**。属性上限（shift ≤ 2^31-1）下的派生量（s32）可能大到荒谬；任何不参与该路径计算的死值都应在缓冲区分配时置零（s32eff 技巧）。
2. **UB 溢出是"静默杀手"**：本地 910B3 上表现为数据错误或恰好不触发，910B4 上表现为硬件异常——同一份代码在不同芯片代际表现不同，本地全绿不代表平台安全。
3. **尽早覆盖"属性极端值"用例**：`shift = INT32_MAX` 这类边界应作为常规测试项，而非遗漏项。
4. **向量化正确性优先于性能**：跨字移位的源对齐 + 行边界双重约束使向量路径实现复杂；掩码语义（输入源边界 vs 输出位置）一旦混淆即引入难以定位的数据错误。
5. **平台不可复现的失败要系统性变参数**：本地扫描参数空间（L 非 8 倍数 × s32>0 × 大 B）直到隔离出真实触发条件，而不是盲目改代码。
