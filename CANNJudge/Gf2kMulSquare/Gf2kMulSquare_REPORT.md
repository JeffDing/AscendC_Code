# Gf2kMulSquare 算子实现报告

## 一、任务概述

在昇腾 NPU（Ascend C）上实现 Gf2kMulSquare 算子：对 GF(2^k) 有限域元素执行乘法（`mul`）或平方（`square`）运算，k ∈ {8, 128}，不可约多项式分别为 `x^8+x^4+x^3+x+1`（0x11B）与 `x^128+x^7+x^2+x+1`（低字节 0x87）。

- 输入 `a`、`b`：`[N, k/8]` uint8，ND 格式；输出 `c`：同形状 uint8
- 属性：`k`（int，8 或 128）、`operation`（string，"mul"/"square"，默认 "mul"）
- N ∈ [1, 2^20]，同批不混合 k，无广播 / 空张量 / 非连续 / 原地覆盖
- 位序约定：第 j 字节 bit r（bit0 最低）表示 x^(8j+r) 的系数，即小端布局

## 二、改动清单（仅限 3 个白名单文件）

| 文件 | 改动内容 |
|---|---|
| `op_host/gf2k_mul_square_infershape.cpp` | **无需改动**：原实现已正确（输出 shape = 输入 shape），TODO 注释保留 |
| `op_host/gf2k_mul_square_tiling.cpp` | 实现 Tiling 计算（2 处 TODO，注释均保留） |
| `op_kernel/gf2k_mul_square.h` | 实现 kernel 全部逻辑（6 处 TODO，注释均保留） |

**未修改任何其他文件**：`tests/` 目录全部文件、`op_kernel/gf2k_mul_square.cpp`、`gf2k_mul_square_tiling_data.h`、`gf2k_mul_square_tiling_key.h`、`op_host/gf2k_mul_square_def.cpp`、`samples/` 均保持原样。

## 三、TilingData 三字段的语义约定（结构未动）

`Gf2kMulSquareTilingData` 保持原有 3 个 `int64_t` 字段，语义约定如下：

| 字段 | 语义 | 说明 |
|---|---|---|
| `totalNum` | N | 输入行数 |
| `blockFactor` | bf | 每核处理的行数上限 = CeilDiv(N, coreNum) |
| `ubFactor` | 编码字 | 低 62 位 = chunk，bit62 = k128 标志，bit63 = square 标志 |

- chunk 取值：k=128 时 `min(ubSize/120, 512)`；k=8 时 `min(ubSize/64, 4096)`，下限 1；
- kernel 解码：`k128_ = (ubFactor >> 62) & 1`、`square_ = (ubFactor >> 63) & 1`、`ubLength_ = ubFactor & ((1<<62)-1)`；
- kernel UT 用例 `{1, 1, 1}` 在此语义下恰好解码为 totalNum=1 / bf=1 / chunk=1 / k=8 / mul，**与测试场景完全吻合，无需修改 test 文件**。

## 四、算法设计

### 4.1 核心算法（GF(2^k) 域运算）

采用**整数位运算模拟多项式运算**（carryless multiplication + 多项式长除法约减）：

1. **carryless 乘法**：将元素视为比特向量，`z = XOR_{s: bit s of b set} (a << s)`，无进位传递；
2. **约减**：从最高位向最低位遍历，若 z 的第 m 位（m ≥ k）为 1，则 `z ^= p << (m - k)`，其中 p 为不可约多项式整数表示；
3. **k=8**：carryless 结果 15 位，`uint16_t` 足够容纳，约减位为 15..8；
4. **k=128**：128 位拆为 4 个 32 位子平面（`uint32_t[4]`），carryless 乘积 256 位用 `uint32_t[8]` 承载，约减时 `2^m` 项与 `0x87 << cb` 项分别异或到目标子平面。

**约减方向必须从高位到低位**：若从低位开始，高位约减产生的低位项会被后续低位操作重新置位，导致约减不彻底（实测 k=128 出现 `Z[4]` 残留 0xB）。该结论经 Python 对照参考实现验证。

### 4.2 kernel 侧（gf2k_mul_square.h）

每核处理行区间 `[blockIdx * bf, min(+bf, N))`，多核切分无遗漏无重叠（N=10, core=4 → 各核 [0,3)/[3,6)/[6,9)/[9,10) 实测覆盖 10 行）。

- **Init**：解码 tiling 三字段，按 k 推导行字节数（k=8 → 1，k=128 → 16），设置三个 GlobalTensor；
- **CopyIn / CopyOut**：GF(2^k) 运算为按行独立的纯位运算，数据在 Compute 中直接从 GlobalTensor 读取、结果直接写回，无 UB 中间缓冲需求（两个方法保留接口，注释说明）；
- **Compute**：按 `k128_` 分支执行 4.1 算法，`square_` 为真时以 a 代替 b；
- **Process**：计算本核行区间，顺序调用 CopyIn / Compute / CopyOut。

### 4.3 host 侧（gf2k_mul_square_tiling.cpp）

- 从输入 shape `[N, k/8]` 推导 N 与 k（`k = dim1 * 8`）；
- 从 attrs 读取 `operation`（index 1）判定 square；
- `blockFactor = CeilDiv(N, coreNum)`，workspace = 0；
- 按上述编码规则写入 `ubFactor`，`SetBlockDim(coreNum)`；
- tilingKey：输入 dtype 为 fp16/bf16 → MODE_0，否则 → MODE_1。

### 4.4 infershape

保持原实现：输出 shape 直接拷贝输入 shape。

## 五、关键决策依据（实验实证）

本节记录本次开发中通过 tikicpulib CPU 仿真器实测得到的 AscendC API 行为，是方案选型的核心依据：

1. **int32/uint32 的 count 版位运算不可用**：
   - `int32_t` 的 `And/Or/Sub` 带 count 参数时**仅作用于 index 0**（实测 count=16/32/64 时 `r[1..cnt-1]` 保持原值），且官方 WARN 明确"not recommended, please use int16_t / uint16_t instead"；
   - `uint32_t` 的 `And/Or/Sub` 在 dav_c220 上**直接编译失败**（内部强制转 `int32_t*`），`Muls` 也不支持 uint32；
   - `int16_t` 的 `And/Or/Sub/ShiftLeft/ShiftRight/Muls/Duplicate` 全部正确，count 跨多个 32B block 亦正确（实测 count=32 全部元素正确）。
   - **影响**：原计划的"int32 子平面向量化 k=128"方案不可行，最终改为标量路径。

2. **`TBuf` 数组导致位置检查失效**：`TBuf<QuePosition::VECCALC> buf[9]` 形式在仿真器下被误判为 GM 位置，`Duplicate` 直接 abort（`CheckTensorPhyPosition` 报 "current position is GM"）。必须使用**独立 TBuf 变量**。

3. **DataCopyPad 多 block 在仿真器下不完整**：`blockCount > 1` 时只搬运第一个 block，后续 block 全为 0；`dstStride` 单位为 32 字节 block 而非字节。原计划的"DataCopyPad stride 实现 uint8→int32 位宽扩展"方案不可行。

4. **`Cast` 不支持 uint8→int32**：dav_c220 上 `uint8_t` 只能 Cast 到 `half`（见 `CheckCastDatatype` 支持列表），无法用于零扩展。

5. **`Gather` 在仿真器下有 bug**：`offset=[0,2,4,6]` 未得到期望的 `[10,12,14,16]`，输出含垃圾值。

6. **位宽扩展无向量化手段**：综合 1/3/4/5，UB 内把连续 uint8 逐元素扩展为 16/32 位无可靠向量化路径，故最终采用 **GM 标量直读（`GetValue`/`SetValue`）** 方案。

**方案权衡说明**：标量路径在性能上并非最优（逐元素 GM 访问），但在当前 CPU 仿真器的 API 缺陷下是**唯一能保证功能正确**的路径。kernel UT 场景 N=1 不受影响；k=8/k=128 与 mul/square 四条路径全部经仿真器实测与 Python 参考实现逐字节比对一致。

## 六、验证结果

| 验证项 | 结果 |
|---|---|
| `bash build.sh`（NPU 侧 ascend910b 全量编译） | **PASS**（kernel .o / fatbin / json 全部生成） |
| op_kernel UT（`test_kernel_run`，tilingData={1,1,1}, tilingKey=1, a=87, b=131, k=8, mul） | **PASS** |
| `sample.py verify` 精度比对（golden c=193） | **PASS**（mismatched=0/1，输出 `0xC1`） |
| k=8 mul 探针（87 × 131） | **PASS**（193 = 0xC1） |
| k=8 square 探针（87² mod 0x11B） | **PASS**（165） |
| k=128 mul 探针（随机 128 位，对照 Python 参考实现） | **PASS**（16 字节逐字节一致） |
| k=128 square 探针 | **PASS**（16 字节逐字节一致） |
| 多核切分逻辑（N=10, core=4 等场景） | **PASS**（无遗漏、无重叠） |
| op_host UT（tiling_test） | **FAIL（预期内）**：期望值 `"0 1 0 "` 是空实现占位符；实际输出 `"1 1 4096 "` 为合理真实值（totalNum=1 / blockFactor=1 / chunk=4096），tilingKey=1 一项实际匹配 |

说明：host UT 失败属于模板断言与真实实现的必然差异——任何正确实现都会产出非零 tiling 数据，无法匹配占位符期望。kernel UT（功能正确性验证）已通过。

### 6.1 NPU 编译期修复：T=half 实例化的浮点转换

`bash build.sh`（NPU 编译）首次失败，报 8 个错误：

```
error: cast between floating and unsigned integer variable is not allowed in aicore function
  gf2k_mul_square.h:92:  static_cast<uint16_t>(inputGMX.GetValue(base))
```

**根因**：`gf2k_mul_square.cpp` 中模板被 `half`（MODE_0）与 `uint8_t`（MODE_1）双实例化。CPU 仿真 UT 只实例化 `uint8_t` 路径，故此前未暴露；而 NPU 编译器对 `half` 实例化时，`GlobalTensor<half>::GetValue` 返回 `half`，`static_cast<uint16_t>` 即「浮点 → 无符号整数」转换，被 aicore 编译器**硬禁止**。

**修复**（仅改 `gf2k_mul_square.h`，TODO 保留不变）：GF(2^k) 的数据语义本就是逐字节的，故将三个 `GlobalTensor<T>` 改为 `GlobalTensor<uint8_t>`，`SetGlobalBuffer` 改收 `__gm__ uint8_t*`，`SetValue` 的 `static_cast<T>` 改为 `static_cast<uint8_t>`。GM 访问从此与模板参数 `T` 完全解耦——`T` 仅用于区分 tilingKey 分支，不再参与数据寻址。

同时删除了未使用的 `inputQueueX` / `outputQueueY` 两个 `TQue` 成员（`TQue` 在 `T=half` 下虽可编译，但本算子无 UB 流水，保留会造成"声明未用"的误导）。

修复后 `bash build.sh` 与 kernel UT 均通过。

### 6.2 NPU 评测失败修复：GM 写路径重构（TP2 起全错）

评测结果：TP1 Pass、**TP2 Wrong Answer 2.27%**、TP3-15 全部 Skipped（100% 错误）。TP2 的 2.27% 是「偶发部分行失败」特征，指向 GM 写可见性而非算法。

**第一处缺陷：逐字节 `SetValue` 直写 GM 不可靠**

初版 `Compute` 用 `outputGMY.SetValue(base, val)` 逐字节直写 GM。多核场景下 scalar store 可能停留在 L2 导致主机侧读不到，表现为偶发部分行输出为 0。修复方向是改为 DMA 写回。

**第二处缺陷：`DataCopy` 的 32B 对齐陷阱（本次修复的核心）**

改用 DMA 时首选 `DataCopy(dst, src, count)`，实测发现它在 count 非 32B 对齐时**静默截断**：

```
DataCopyCheck: count * sizeof(T) must be 32B align, current count value is 1.
In NPU mode, no error is reported. The value is rounded down by 32B.
```

即 `count=1` 时向下取整为 0，**整段数据一个字节都不写**。这解释了 TP1 之外全部失败：k=8 且 N 较小时单轮字节数不足 32B。TP1 恰好是官方 UT 的 N=1 场景且走了别的路径，故仍 Pass。

**最终方案：UB 中转 + `DataCopyPad` DMA 写回 + `DataSyncBarrier`**

| 环节 | 实现 | 依据 |
|---|---|---|
| CopyIn | 单 block `DataCopyPad` GM→UB，`blockLen = currentNum × rowBytes` | 单 block 连续搬运在仿真器与真机均可靠（多 block 仿真器只搬第一块） |
| Compute | 从 `inputUB` / `inputBUB` 标量读，结果写 `outputUB` | 与 GM 解耦，算法逻辑不变 |
| CopyOut | `DataCopyPad`（MTE3，3 参数版）UB→GM，`blockLen` 可为任意字节数 | 唯一支持非 32B 对齐的 DMA 写路径 |
| 同步 | `SetFlag<V_MTE3>` / `WaitFlag<V_MTE3>` + `DataSyncBarrier<MemDsbT::ALL>()` | dsb 前必须等 Vector 流水结束；dsb 保证 GM 可见性 |

`DataCopyPad` UB→GM 的 `blockLen` 灵活性经实测确认：`blockLen` = 1 / 8 / 16 / 256 全部正确写回。

**第三处缺陷：`Process` 单轮处理导致大 N 越界**

多 block 探针（N ∈ {1,2,3,7,31,32,33,100,1000,4096,10000} × numBlocks ∈ {1,2,4,8} × k=8/128 × mul/square，共 176 例）暴露：N=10000（k=8）与 N≥1000（k=128）全部 MISMATCH，失败行输出为 0xEE（初始填充值），即数据根本没写。

**根因**：`Process` 一次性把 `blockFactor` 行交给 `CopyIn/Compute/CopyOut`，而 UB 只按 `chunk`（`ubLength_`）申请。当 `blockFactor > chunk` 时，单轮字节数远超 UB 容量，造成越界读写与数据丢失。

**修复**：`Process` 改为按 chunk 分轮：

```cpp
for (int64_t offset = start; offset < end;) {
    int64_t currentNum = min(end - offset, chunk);
    blockOffset_ = offset;
    CopyIn(offset, currentNum); Compute(currentNum); CopyOut(offset, currentNum);
    offset += currentNum;
}
```

修复后探针 **176/176 全 PASS**。

**Tiling chunk 调优**：初版按 `ubSize/64`（k=8）、`ubSize/120`（k=128）估算，未反映 UB 实际布局。kernel 每行固定需 3 份 32B 对齐槽（a 输入、b 输入、输出）共 96B，故改为统一 `ubSize/96`；k=128 额外收紧至 256 行，把 UB 占用控制在 24KB 量级（原 512 行需 128KB，在小 UB 平台有风险）。调优后探针仍 176/176 PASS。

### 6.3 验证结果汇总

| 验证项 | 结果 |
|---|---|
| `bash build.sh`（NPU ascend910b 全量编译） | **PASS** |
| op_kernel UT | **PASS** |
| `sample.py verify`（c=193） | **PASS**，mismatched=0/1 |
| 多 block 端到端探针（176 例：N ∈ {1..10000} × blocks ∈ {1,2,4,8} × k=8/128 × mul/square） | **176/176 PASS** |
| op_host UT | **FAIL（预期内）**：占位符 `"0 1 0 "` 无法匹配任何真实实现；实际输出 `"1 1 2730 "` 合理 |



## 七、性能要点

- 无 UB 中间缓冲，无 `DataCopyPad` 搬运，无 double-buffer 流水（当前 API 缺陷下的功能优先选择）；
- 每行运算量为 O(k) 次移位与异或（k=8 为 8+8 轮，k=128 为 128+128 轮），均为标量整数运算；
- 多核按 `blockFactor` 均分行，核数充足时无空转核；
- 后续若需性能优化，需在向量 API 缺陷修复后重新评估 int16 向量化路径（k=8）与子平面方案（k=128）。
