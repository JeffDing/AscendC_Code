# PoissonNllLoss 算子开发文档

> 赛事：cannjudge.cn `asic-op-s10`（Ascend910B 平台自定义算子）
> 题目：PoissonNllLoss（泊松负对数似然损失）　ID: `6ad9d60b3ff2fef7e8257053`
> 题目地址：https://cannjudge.cn/public/asic-op-s10/poisson_nll_loss
> **评测结果：见文末（submission `6b13450c85ad43bbe068ece1`）**

## 1. 任务规格

- 数学定义（torch F.poisson_nll_loss 语义）：
  - `log_input=true`：`loss_i = exp(x_i) - t_i * x_i`（x 为对数域预测值，大 x 上溢 +inf 属合法语义）
  - `log_input=false`：`loss_i = x_i - t_i * ln(x_i + eps)`
  - `full=true` 且 `t_i > 1`：`loss_i += t_i*ln(t_i) - t_i + 0.5*ln(2*pi*t_i)`（Stirling 项）
  - reduction：`none`（逐元素）/ `sum`（标量）/ `mean`（标量，除 N）
- 输入：`x`、`target` 同形，0-8 维，fp16/fp32；输出 none 时同形、sum/mean 时标量
- 属性：`log_input`(bool)、`full`(bool)、`eps`(float)、`reduction`(str)
- 容差：fp32 atol=1.53e-5/rtol=9.77e-4；fp16 atol=rtol=1.95e-3
- golden：torch 参考实现（fp64 域）

## 2. 实现架构

```
多核切分（blockFactor = CeilDiv(N, coreNum)；N < coreNum²*(32/esz) 时单核）
  └─ 每核分段循环（ubFactor 元素/段，双缓冲）
       CopyIn（DataCopyPad GM→UB）
       ComputeBase: half 先 Cast 升 fp32，统一 fp32 域计算
         log_input=true : exp(x) - t*x
         log_input=false: x - t*ln(x+eps)
         full=true 且 t>1: += t*ln(t) - t + 0.5*ln(2*pi*t)
           （Select 掩码：t<=1 时中间 NaN 被丢弃，不传播）
       ComputeReduce: ReduceSum（vcadd）段内归约 + Kahan 补偿累加
       reduction=none: 逐元素 CopyOut（多核独立写各段，无跨核通信）
       sum/mean 多核:
         core0: BackupSlots——读输入前备份 x 前 coreNum*32B（槽区）原始数据
         SyncAll()
         WritePartSum: 部分和写 x 缓冲槽位（槽 i = x + i*32B，fp32 视图，32B 对齐）
         SyncAll()
         core0: MergeAndWrite——读回全部槽 Kahan 合并（mean 乘 1/N）写 y[0]
                末尾把备份写回槽区（恢复输入，供二次执行）
       单核: acc 即全量，mean 乘 1/N 直接 WriteY
```

### 关键设计点

- **跨核通信走 x 输入缓冲（不是 workspace）**：本环境写用户 workspace（GetUserWorkspace 区）会报 `MTE invalid GM address`（ACL error 507057，kernel 收到的 ws 指针与用户传入的不同且 MTE 不可访问，官方 SoftSyncAll 亦复现，dot 算子已验证）。槽区放 x 前段（槽 i 在 `x + i*32B` 字节处，32B 对齐满足 DataCopyPad 的 GM 地址要求），同步用 ffts 硬件 `SyncAll()`，**workspace = 0**。
- **核 0 备份恢复**：多核时槽区（x 前 coreNum*32B）与核 0 数据段重叠，写槽破坏输入。核 0 在读输入前把槽区原始数据备份到 UB（bufWsBackup），MergeAndWrite 末尾写回。否则同一 executor 第 2 次执行时核 0 把上次部分和当输入（NaN）。恢复时所有核已读完输入（第一个 SyncAll 保证），写回不影响任何核。
- **双 SyncAll**：先等所有核读完输入再写槽（否则写槽污染核 0 未读数据），再等写槽完成读回合并。
- **fp32 域统一计算**：half 先 Cast 升 fp32，全部中间量 fp32，最后写 y 时 fp16 用 `static_cast<half>`（编译器 RNE 转换）。
- **ReduceSum 官方接口**（2201 上一条 vcadd 指令）：Level 2 签名 `ReduceSum(dst, src, dst, int32_t count)`；内部自带完整同步（V_S→读 acc→标量写 dst[0]→S_V→S_MTE3），GetValue(0) 安全。
- **WriteY 的 fp16 转换**：必须用 `static_cast<half>(acc)`。**严禁**"fp32 位型直接右移 16 位"的手写截断——那是 bf16 的正确算法，fp16 指数偏移差 112、尾数错位，会得到完全错误的值（如 5.38672→2.33594）。

### 模板实例（2 个 tilingKey）

| MODE | T | 说明 |
|---|---|---|
| 0 | half | fp16，先升位 |
| 1 | float | fp32 |

## 3. Tiling 设计

- tilingData 9 字段：`totalNum blockFactor ubFactor coreNum reductionMode logInput full eps meanScale`
- 多核阈值：`N >= coreNum² × (32/esz)`（esz=元素字节数；48 核：fp32=18432，fp16=36864）。槽区已改走 x 缓冲（备份恢复后不依赖"槽区不越界"），该阈值现仅控制单核/多核边界（小 N 单核直写 y，免跨核同步开销）。reduction=none 恒多核切分（空核直接返回）。
- ubFactor = FloorAlign(FloorDiv(UB_SIZE*9/10, 32), 256)（32B/元素最坏预算：双缓冲 x/t + fp32 升位 + 临时 + mask + VECOUT）
- meanScale = 1/N（mean 时），单核/多核统一在写 y 前乘
- workspace = 0（跨核通信走 x 输入缓冲）

## 4. 调试历程（关键教训）

### 4.1 fp16 归约 bug（WriteY 手写位转换错误）

fp16 sum/mean 场景 got 全是小值（如 -1.93945），fp32/none 全对。排查过程：
- V12-V19：恢复 ComputeBase、手动标量求和、显式 V_S 同步——全无效，排除归约本身
- V16：xf 段经 V 管道输出正确 → ComputeBase/Cast 正确
- V17：reduceBuf 探针经 V 管道输出 = Σloss 正确 → **ReduceSum/vcadd 完全正确**
- V20-V23：s 广播探针、成员变量、无参函数——全无效，排除参数传递
- V24：重新验算位转换发现根因——WriteY 的"手写 RNE"把 fp32 位型直接右移 16 位（bf16 算法），fp16 指数偏移差 112、尾数错位：fp32(5.38672)=0x40AC6000 右移=0x40AC=2.33594（正是 got）

**教训**：
1. 验证实验本身必须用独立参照核对（V14 的 12345→6.25390625 是假阳性——0x4640 右移错值被误判为 fp16(12345) 正确）
2. GetValue 标量读 V 管道写的缓冲不可信，探针必须全程 V 管道（Cast+DataCopyPad 输出）
3. fp16 转换只能用 static_cast<half>；bf16 式截断对 fp16 完全错误

### 4.2 多维 shape 假 FAIL（strides 全 1）

poisson_full 测试程序对多维 shape 传 `strides[i]=1`（重叠张量描述），导致 dim8/dim3/dim2 多维场景全 BAD（got/golden 比率 0.533/2.99/1.476），而 1 维（strides={1} 恰好正确）全 OK。改成正确 contiguous strides（`strides[i]=prod(后缀)`）后多维全 PASS。

**教训**：测试程序构造张量时 strides 必须是合法 contiguous 描述；评测器用标准 aclnn 调用不受影响。

### 4.3 workspace 方案不可行（ACL error 507057）

尝试把槽区从 x 缓冲改到框架 workspace（tiling 返回 coreNum*32B，kernel 用 workspace 指针）：单核场景全 PASS，第一个多核场景 sync 时 `ACL_ERROR_RT_SUSPECT_REMOTE_ERROR (507057)`。kernel printf 显示框架传给 kernel 的 ws 指针（0x1240c1015000）与用户 malloc 的 ws（0x1240c0015000）**不同**（偏移 256MB）且 MTE 不可访问。与 dot 的结论一致（写 workspace 报 MTE invalid GM address，官方 SoftSyncAll 亦复现）——**本环境 workspace 区对 MTE 不可写，跨核通信只能走输入缓冲**。

### 4.4 同 executor 二次执行槽污染（备份恢复修复）

x 槽方案下，同 executor 连跑 2 次：第 2 次核 0 把上次部分和当输入 → NaN（big_* 场景 bad=1/1）。修复：核 0 读输入前备份槽区到 UB，MergeAndWrite 末尾写回。39 场景 ALL PASS。

## 5. 本地验证

- **poisson_full**（/tmp/poisson_full.cpp，39 场景）：基础 none 属性矩阵、Stirling 边界、overflow、N=1、8 维 shape、0-D 标量、大 N 多核 sum/mean（同 executor 连跑 3 次）、大 N none、同值、eps=0——**ALL PASS**
- **dbg3**：fp16 归约实验（N=1~1024 sum + mean+full + reduceBuf 探针）
- **dbg4**：多核单次/二次执行分离测试
- **dbg5**：多维 shape contiguous strides 验证
- **dbg6**：workspace 崩溃定位（ws_size/ws 指针打印）
- **UT**：op_host tiling 期望串（"4 1 7168 64 0 0 0 4575657222306412477"）+ kernel UT（fp16 [4] none/false/false/1e-6，模拟器跑通，sample.py verify PASS 0/4 mismatch）

## 6. 评测结果

- **✅ Pass（2026-12-04，submission `6b13450c85ad43bbe068ece1`，50 用例，前 5 出分全 precision_ratio=1）**
