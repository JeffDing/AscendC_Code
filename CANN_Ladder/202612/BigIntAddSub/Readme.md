# BigIntAddSub 算子开发报告

> 任务：完成 CANNJudge 平台 BigIntAddSub（有符号大整数加/减）算子开发
> 题目：https://cannjudge.cn/public/ladder_december/big_int_add_sub
> 平台芯片：昇腾 910B4（CANN 9.1.0）
> 最终结果：**平台评测 16/16 全部通过** ✅

---

## 一、任务概述

### 1.1 算子语义

输入 `a, b` 为形状 `[B, L]` 的 uint32 矩阵，每行表示一个完整的 `32×L` 位**有符号**整数（补码，低字在前，第 0 列为最低有效字）。对每行的两个有符号大整数执行加/减运算：

- **加法**（`mode="add"`，默认）：`Y = lhs + rhs`
- **减法**（`mode="sub"`）：`Y = lhs - rhs`

输出为形状 `[B, L+1]` 的 uint32 矩阵：把两个输入各自**符号扩展一个字**（L+1 字）后做无符号加法（减法时对被减数取补码并置 `carry_in=1`），逐字进位链得到有符号结果的 L+1 字补码表示。各行独立，进位在行内从低字向高字传递，不跨行。

### 1.2 输入约束

| 参数 | 约束 |
|---|---|
| `B` | 1 ≤ B ≤ 1048576 |
| `L` | 1 ≤ L ≤ 128 |
| `B × L` | ≤ 8388608 |
| `mode` | `"add"`（默认）或 `"sub"` |
| 精度 | 精确整数运算，rtol=atol=tol=0 |

### 1.3 工程类型

`gitcode_template_noopapi` 传统算子工程（op_host + op_kernel），共 **7 个可编辑文件**，本次修改了其中 4 个：

| 文件 | 是否修改 | 说明 |
|---|---|---|
| `op_host/big_int_add_sub_def.cpp` | 否 | 模板已正确（uint32/ND/属性定义） |
| `op_host/big_int_add_sub_infershape.cpp` | **是** | 输出 shape 修复（L → L+1） |
| `op_host/big_int_add_sub_tiling.cpp` | **是** | Tiling 实现 |
| `op_kernel/big_int_add_sub_tiling_data.h` | **是** | TilingData 结构体扩展（新增 mode/wordLen） |
| `op_kernel/big_int_add_sub_tiling_key.h` | 否 | 模板已正确 |
| `op_kernel/big_int_add_sub.cpp` | 否 | Kernel 入口（仅实现 mode 1 = uint32_t） |
| `op_kernel/big_int_add_sub.h` | **是** | Kernel 类实现（核心） |

---

## 二、实现方案

### 2.1 算法设计

**符号扩展 + 无符号补码加法**：每行的两个输入各自符号扩展一个字（扩展字 = 全 0 表示非负、全 1 表示负），然后做无符号逐字加法：

- `mode=add`：`carry_in=0`，直接 `av + bv + carry`
- `mode=sub`：`carry_in=1`，对 `b` 的每个字取反 `~bv`，即 `av + ~bv + 1 = av - bv`（补码减法）

**进位链**：逐字 `t = av + bv`，`sum = t + carry`，新进位 `carry = (t < av) || (sum < t)`（纯 uint32 比较，避免 uint64 与 narrowing cast）。最终丢弃最高位的溢出进位，由符号扩展字吸收。

**符号扩展字**：`signA + bvTop + carry`，其中 `bvTop = (mode==0) ? signB : ~signB`。输出最后一字即为有符号结果的符号位扩展。

### 2.2 Host Tiling 实现

- **Shape 解析**：支持 `[B,L]`、一维 `[L]`、以及高维展平（最后一维为 L）
- **属性读取**：`GetAttrs()->GetStr(0)` 读取 mode（"add"→0, "sub"→1）
- **多核切分**：`blockFactor = CeilAlign(CeilDiv(B×L, coreNum), 8*L)`，保证每核处理整行且输入 DataCopy 32B 对齐
- **UB 切分**：`ubFactor` 为 `8*L` 的倍数，UB 占用 = `aBuf(ubFactor) + bBuf(ubFactor) + outBuf((ubFactor/L)*(L+1))` = `4*ubFactor*(3L+1)/L` 字节；预留 16KB 安全余量，`UB_FACTOR_CAP=8192` 控制单 tile 规模
- **TilingKey**：输入固定 uint32 → `BIGINTADDSUB_TPL_SCH_MODE_1`

### 2.3 Kernel 实现结构

```
Process()
 ├─ blockLength_<=0 → return                          // 空核快路径
 └─ if constexpr (DT == uint32_t) {                   // big-int 计算（uint32 分支）
      每 tile:
        1. 计算本 tile 输入/输出偏移（行对齐）
        2. DataCopy/DataCopyPad 加载 a / b 到 UB（32B 对齐走快路径，否则补零）
        3. PipeBarrier<PIPE_ALL> 同步 MTE2→S
        4. 逐行：符号扩展字计算 → 逐字进位链 → 写出 L+1 字
        5. PipeBarrier<PIPE_ALL>
        6. DataCopy/DataCopyPad 写回输出 GM
    }
```

**数据搬运对齐策略**：`cur % 8 == 0` 时用 `DataCopy` 快路径（32B 对齐），否则 `DataCopyPad` + `isPad=true` 显式右侧补零。

---

## 三、开发过程中的关键问题

### 3.1 infershape 输出 shape 错误（首测编译前发现）

原 infershape 直接拷贝输入 shape `[B, L]`，未改成 `[B, L+1]`，会导致框架推导的输出 shape 与实际 kernel 写回范围不一致。

**修复**：`outShape.SetDim(dimNum-1, inShape.GetDim(dimNum-1) + 1)`，标量输入（dimNum=0）时输出 `{2}`。

### 3.2 ⭐ float↔uint cast 编译错误（aicore 禁止）

**现象**：本地 `build.sh` 编译 kernel 失败，报错 `cast between floating and unsigned integer variable is not allowed in aicore function`。

**根因**：`LocalTensor<DT>::GetValue` 返回 `PrimType`，对 `half` 实例化返回 `half`（浮点），而 big-int 计算里大量 `static_cast<uint32_t>(...)` 与 `static_cast<DT>(sum)` 会触发 float↔uint 转换。该 build 会**同时编译两个 tiling key**（schMode=0=half、schMode=1=uint32），因此必须把 big-int 代码包在 `if constexpr (std::is_same_v<DT, uint32_t>) { ... }` 内，让 half 实例化时该段代码被丢弃。

**初始写法错误**：
```cpp
if constexpr (!std::is_same_v<DT, uint32_t>) { return; }   // ❌ return 后的代码仍在被实例化
```
`if constexpr` 只丢弃被取走的分支，`return` 之后的代码属于"未被取走"的函数体，仍会被 half 实例化编译。

**修复**：把整个 big-int 计算段包进 `if constexpr (std::is_same_v<DT, uint32_t>) { ... }`，half 分支内什么都不做。

### 3.3 TilingData 新增字段

原 TilingData 只有 `totalNum/blockFactor/ubFactor`，新增 `mode`（0=add, 1=sub）与 `wordLen`（每行字数 L），由 tiling 写入、kernel 读取。

---

## 四、性能与优化讨论

### 4.1 性能现状

- 标量方案（`GetValue`/`SetValue` 逐元素）：每元素 2 次 GetValue + 1 次 SetValue（S 管道标量通路）
- 平台耗时参考：Case 15（大 B×大 L）约 5.0s；Case 16 约 4.8s

### 4.2 后续可优化方向（如需提性能）

- 首 tile（输入 32B 对齐）时 a/b 源均对齐，可走向量路径（DataCopy + 向量加法），其余走标量
- 符号扩展字与进位链可改为向量 `Duplicate` + 模板，减少标量循环开销
- 尾 tile 非对齐时用 Duplicate 补齐到 8 倍数后 DataCopy

---

## 五、最终交付

- **平台评测：16/16 Pass**（CANNJudge 910B4，CANN 9.1.0）
- **提交 ID：`6b237d3d85ad43bbe090d43b`**
- **本地回归**：
  - sample 首用例（B=3, L=1, add）PASSED，golden `[[2147483648,0],[0,0],[0,4294967295]]`
  - 算法验证脚本 30+ 配置 + 大批量随机 + 精确样本用例全部与 reference.py 一致（含 add/sub、正负混合、溢出、符号扩展）
  - 本地 `build.sh` 全量编译通过（op_host + op_kernel，两个 tiling key 均可编译）

### 可编辑文件最终状态

1. `op_kernel/big_int_add_sub_tiling_data.h` — TilingData 4 字段（totalNum/blockFactor/ubFactor/mode/wordLen）
2. `op_kernel/big_int_add_sub.h` — Kernel 类（Init 分配 aBuf/bBuf/outBuf；Process 逐 tile 加载→逐行进位计算→写回；含 `if constexpr` uint32 分支）
3. `op_kernel/big_int_add_sub.cpp` — Kernel 入口（仅实现 mode 1 = uint32_t）
4. `op_host/big_int_add_sub_tiling.cpp` — Host Tiling（shape/属性解析、多核按 8*L 切分、UB 按 `4*ubFactor*(3L+1)/L` 预算切分、mode/wordLen 赋值、SetBlockDim、SetTilingKey）
5. `op_host/big_int_add_sub_infershape.cpp` — 形状推导（输出最后一维 +1）

---

## 六、经验教训

1. **`if constexpr` 只丢弃被取走的分支**：`if constexpr (cond) { return; }` 后面的代码仍会被未取走的分支实例化编译，必须把需要隔离的代码整个包进 `if constexpr (true_branch) { ... }`。
2. **aicore 禁止 float↔uint cast**：`GetValue` 对 half 返回浮点类型，任何 `static_cast<uint32_t>` 都会触发禁止转换；用 `if constexpr` 按 dtype 隔离是通用解法。
3. **模板会被所有 tiling key 实例化**：本工程同时编译 half/uint32 两个 key，即使平台只用 uint32，代码也必须对两个 key 都可解析。
4. **精度要求 rtol=atol=tol=0**：大整数运算必须逐字精确，任何浮点/近似都会导致用例失败；纯 uint32 进位链是正确做法。
5. **输出 shape 必须与 kernel 实际写回范围一致**：infershape 是框架分配输出缓冲的依据，必须反映"多一个符号字"的语义。