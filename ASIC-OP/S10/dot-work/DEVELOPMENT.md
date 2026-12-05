# Dot 算子开发文档

> 赛事：cannjudge.cn `asic-op-s10`（Ascend910B 平台自定义算子）
> 题目：Dot（点积归约）　ID: `6ad9d4bb3ff2fef7e824d520`
> 题目地址：https://cannjudge.cn/public/asic-op-s10/dot
> **评测结果：✅ Pass（2026-12-04，submission `6b12ce1e85ad43bbe0ca8646`，50 用例，前 5 出分全 precision_ratio=1）**

## 1. 任务规格

- 数学定义：`y = Σ x1[i] * x2[i]`（点积，归约为标量）
- 输入：`x1`、`x2` 均为 1-D `[N]`，同形；**N ∈ [1, 2³¹]**（需 64 位索引）
- 输出：`y` shape `[1]`
- dtype：**float32 / float16 / bfloat16 / int32**（4 种，模板需 4 个 MODE 实例）
- 容差：
  - fp32：atol=1.53e-5, rtol=9.77e-4
  - fp16：atol=rtol=1.95e-3
  - bf16：atol=rtol=1.56e-2
  - **int32：rtol=atol=0（精确匹配）**——必须 int64 精确累加
- 特殊值：N=1 输出 `x1[0]*x2[0]`；浮点可溢出 ±inf 但不得产生非预期 NaN；int32 保证结果在 int32 范围内
- golden：浮点升 fp64 累加、整型升 int64 累加后转回

## 2. 实现架构

```
多核切分（blockFactor = CeilDiv(N, coreNum)；N < 多核阈值时单核）
  └─ 每核分段循环（ubFactor 元素/段，双缓冲）
       CopyIn（DataCopyPad GM→UB）
       Compute:
         浮点: half/bf16 先 Cast 升 fp32；Mul 逐元素乘 + ReduceSum（vcadd）→ 标量 s
               Kahan 补偿累加（轮内 vcadd + 轮间 Kahan << rtol 9.77e-4）
         int32: 标量循环 s64 += (int64)x1[i] * x2[i]（int64 精确，不溢出）
       多核:
         SyncAll()               ← 等所有核读完输入
         WritePartSum: 部分和写 x1 缓冲槽位（槽 i = x1 + i*32B，ACC 视图，32B 对齐）
         SyncAll()               ← 等写槽完成
         core0: MergeAndWrite——读回全部槽 Kahan 合并 → 写 y[0]
       单核: 直接 WriteY(acc)
```

### 关键设计点

- **跨核通信走 x1 输入缓冲（不是 workspace）**：本环境写用户 workspace 会破坏同一 executor 的第 2 次 kernel 执行（详见 §4.1），故部分和槽区放 x1 前段（槽 i 在 `x1 + i*32B` 字节处，32B 对齐满足 DataCopyPad 的 GM 地址要求），同步用 ffts 硬件 `SyncAll()`（不写 GM），**workspace = 0**。
- **双 SyncAll**：核 0 的数据段包含槽区（x1 前段），单 SyncAll 时其他核写槽会污染核 0 未读输入（偶发错，见 §4.2）。第一处 SyncAll 等所有核读完输入，第二处等写槽完成再读回。
- **归约用官方 ReduceSum**（2201 上一条 vcadd 指令，dst 一个 repeat 输出 8 元素 32B），无手写树形归约的对齐约束；只支持 half/float（本算子浮点路径 ACC 恒为 float）。
- **int32 路径标量循环**：向量算术（Add/Mul/Duplicate）不支持 int64，改标量 `s64 += (int64)x1[i]*x2[i]` 精确累加（GetValue 前需 MTE2_S 同步，DeQue 只自动同步 MTE2_V）。

### 模板实例（4 个 tilingKey）

| MODE | T | ACC | 说明 |
|---|---|---|---|
| 0 | half | float | fp16，先升位再乘 |
| 1 | float | float | fp32，VECIN 上 in-place 乘 |
| 2 | bfloat16_t | float | bf16，先升位 |
| 3 | int32_t | int64_t | 标量循环精确累加 |

## 3. Tiling 设计

- 多核阈值：`N >= coreNum² × (32/esz)`（esz=元素字节数；910B 48 核：f32/i32 = 18432，f16/bf16 = 36864）。阈值同时保证：
  1) 各核（j≥1）数据段起点 `j*blockFactor*esz >= 槽区末端 coreNum*32B`，写槽不覆盖其他核未读数据；
  2) 无空核。小 N 走单核（blockFactor = N），免跨核同步，槽区也不越界。
- `bytesPerEle = 16`（统一）：VECIN 双缓冲 `2*BUFFER_NUM*sizeof(T)` + 浮点 VECCALC `2*sizeof(ACC)`
- `ubFactor = FloorAlign(FloorDiv(ubSize*9/10, 16), 256)` = 11008（ubSize=192KB 时）
- workspace = 0（模板 UT 期望 {0}）
- tilingData：`totalNum / blockFactor / ubFactor / coreNum`

## 4. 关键经验与踩坑

1. **（重大）本环境写用户 workspace 破坏同一 executor 二次执行**：kernel 写 GetUserWorkspace 区（kfc 区 + 16MB）后，同一 executor 第 2 次执行必崩（MTE invalid GM address，plog 507057；官方 SoftSyncAll 亦复现，单核也崩）。写普通 GM（输入/输出 buffer）正常。→ 跨核通信一律走输入缓冲 + ffts SyncAll，workspace 返回 0。评测机（910B4）行为未知，勿赌。
2. **多核槽竞态（双 SyncAll）**：槽区放 x1 前段时，核 0 数据段包含槽区，其他核 Compute 完写槽会污染核 0 未读数据（单 SyncAll 版 f32 偶发 2/10 错、bf16 3/10；i32 因标量 Compute 慢、核 0 早已读完而侥幸全对）。修复：先 SyncAll 等所有核读完输入 → 写槽 → SyncAll 等写槽完成 → 读回。kernel printf 会改变时序掩盖竞态，用 host D2H dump 槽区定位（只有 slot00 错 → 核 0 部分和错 → 锁定竞态方向）。
3. **DataCopyPad/DataCopy 的 GM 地址必须 32B 对齐**（align 系列指令硬件要求，症状 `MTE accesses an invalid GM address`，errorCode=546）：槽位 32B 对齐（`slotStride = 32/sizeof(ACC)`）。
4. **int64 向量算术全部不可用**：`Add`/`Mul`/`Duplicate` Level 2 static_assert 只支持 half/float/int16/int32（底层 vadd/vmul 无 int64 原型）；int32 路径标量循环。
5. **bf16 写 y：NaN 须直接截断高 16 位**：标量 `static_cast<bfloat16_t>(float)` 后端不支持（`not support bf16 type cast`）；手写 RNE 位转换时 NaN 的进位会翻符号位产生 -0.0（0x7FFF8000+0x8000=0x80000000）→ NaN 分支直接 `x >> 16`（评测只判 isnan）。
6. **写 y 三路实现**：bf16 手写 RNE 位转换后标量写（2B）；half 标量直接写（2B，MTE3 b16 指令小块写不生效且大 blockLen 越界）；float/int32 走 UB SetValue + S_MTE3 同步 + DataCopyPad（b32 指令已验证）。
7. **写 y 后排空 MTE3**（MTE3_S WaitFlag）：残留的 MTE3 状态会使下一次 kernel 执行的 ffts 同步（SyncAll 走 PIPE_MTE3 发消息）死锁超时。
8. **UB 分配超限**（"scalar access internal buffer out of bounds" 真根因）：bytesPerEle 漏算 VECIN 双缓冲 2 倍导致实际 234KB > UB 192KB。按最坏 dtype 统一 16B/元素。
9. **ReduceSum 替代手写树形归约**：vcadd 单指令完成，内部自带 V_S/S_V/S_MTE3 同步，src 由接口保证对齐处理；sharedTmpBuffer 必传但实际未用。
10. **TBuf 手动同步**：TQue 的 EnQue/DeQue 自动同步，TBuf（VECCALC）须手动 SetFlag/WaitFlag（S_MTE3、MTE2_S 等）；`FetchEventID` 幂等，循环内重复调用安全。
11. **接口细节**：`DataCopyExtParams` 5 参数花括号初始化 `{count, len, srcStride, dstStride, rsv}`；TBuf `InitBuffer(buf, size)` 两参数，TQue 三参数 `(que, BUFFER_NUM, size)`；GM→UB DataCopyPad 4 参数。

## 5. 构建与测试

```bash
# 编译（workdir = project/code）
bash build.sh -j8        # 产物: build/packages/vendors/dot_custom

# 运行示例（本地 NPU）
source ~/Ascend/cann-9.1.0/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=$PWD/build/packages/vendors/dot_custom
export LD_LIBRARY_PATH=$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH
./examples/run.sh

# 提交评测（cannjudge-cli）
python cannjudge_cli.py submit --dry-run   # 核对 editable 清单（只提交修改过的文件）
python cannjudge_cli.py submit
# 等 3 分钟后查询（submit 轮询的 Running/0 是假象）
python cannjudge_cli.py query --submission-id <id>
```

### 测试资产（test_full/）

| 文件 | 作用 |
|---|---|
| `test_dot_full.cpp` | 全覆盖测试：四 dtype × 特殊值/随机 8M/边界 N/2³⁰ 大 N + 性能 |
| `dot_n.cpp` | 参数化矩阵测试（多 dtype × 多 N 网格，含 DUMP_SLOTS 槽区 dump 调试开关） |
| `dot_repro.cpp` | 二次执行复现/验证（solo/after_f32/after_spec/after_bf16/f16x2/f32x2/smallx2/multicorex2/nanbf16 场景） |
| `dot_min.cpp` | 最小 ACL 测试（N=1 fp16，5.0×7.0=35.0） |

验证结果：dot_n 全矩阵 PASS（多核 90/90 稳定）、repro 9/9、dot_full ALL PASS、UT（op_host + op_kernel + sample verify）与 example 全 PASS。

## 6. 文件清单（editable，7 个）

| 文件 | 作用 |
|---|---|
| `op_host/dot_def.cpp` | 算子注册（四 dtype 输入输出声明） |
| `op_host/dot_infershape.cpp` | 输出 shape `[1]` |
| `op_host/dot_tiling.cpp` | 多核阈值切分 + ubFactor + workspace=0 + tilingKey |
| `op_kernel/dot.h` | kernel 模板 `Dot<T, ACC>`（ReduceSum/Kahan/槽位/双 SyncAll/int32 标量） |
| `op_kernel/dot.cpp` | 4 个 tilingKey 分支入口 |
| `op_kernel/dot_tiling_data.h` | tiling 结构体 + WS_SLOT_BYTES 常量 |
| `op_kernel/dot_tiling_key.h` | tilingKey 枚举（4 MODE） |

## 7. 评测记录

| 日期 | submission | 结果 |
|---|---|---|
| 2026-12-04 | `6b12ce1e85ad43bbe0ca8646` | **Pass**（50 用例，前 5 出分全 precision_ratio=1） |

## 8. 参考实现

- mish（Pass）：`../mish-work/DEVELOPMENT.md`
- bessel_i0e（Pass）：`../bessel-work/DEVELOPMENT.md`
- 三算子总览：`../ASIC-OPS-DEVELOPMENT.md`
