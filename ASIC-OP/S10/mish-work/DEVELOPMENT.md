# Mish 算子开发文档

> 赛事：cannjudge.cn `asic-op-s10`（Ascend910B 平台自定义算子）
> 题目：Mish（激活函数）　ID: 见 `/tmp/dot_info.json` 同类接口
> **评测结果：✅ Pass（2026-12-04，submission `6b1242a585ad43bbe0ce9cce`）**

## 1. 任务规格

- 数学定义：`y = x * tanh(softplus(x))`，其中 `softplus(x) = ln(1 + e^x)`
- 输入：`x`，0-8 维任意 ND shape（标量按 1 维处理）
- 输出：`y`，与 `x` 同形同 dtype
- dtype：float32 / float16 / bfloat16
- 特殊值要求：`±inf`、`NaN`、`±0` 需按 IEEE 浮点语义正确传递
  - `x=+inf → y=+inf`；`x=NaN → y=NaN`；`x=-inf → y=NaN`（-inf×0）
  - 大负数：`y ≈ -0`（与真值差 < atol）

## 2. 实现架构

```
多核切分（blockFactor = CeilDiv(totalNum, coreNum)，空核直接 return）
  └─ 每核分段循环（ubFactor 元素/段，双缓冲）
       CopyIn（DataCopyPad，GM→UB）
       Compute（统一 fp32 域）:
         UpCast: half/bf16 → fp32（Cast CAST_NONE；float 用 Muls ×1.0 按位复制保 -0/NaN/Inf）
         t = 1 - 2/((1+e^x)^2 + 1)     ← 无溢出的 tanh(softplus(x)) 统一公式
         y = xOrig * t
         WriteResult: fp32 → T（Cast CAST_RINT；float 直接 Mul 到输出）
       CopyOut（DataCopyPad，UB→GM）
```

### 核心公式推导（避免 Exp 溢出）

直接算 `tanh(ln(1+e^x))` 在 x 大时 `e^x` 溢出。改用等价形式：

```
tanh(sp) = (e^2sp - 1)/(e^2sp + 1)，e^sp = 1 + e^x
         = ((1+e^x)^2 - 1) / ((1+e^x)^2 + 1)
         = 1 - 2/((1+e^x)^2 + 1)
```

- x 大正：`(1+e^x)^2 = inf`，`2/inf = 0`，`t = 1`，`y ≈ x` ✓
- x 大负：`e^x = 0`，`den = 2`，`t = 0`，`y = x*0 = -0` ✓
- 硬件指令序列：`Exp → Adds(1) → Mul → Adds(1) → Div(-2) → Adds(1)`，共 6 条向量指令

## 3. Tiling 设计

- `BYTES_PER_ELE = 32`：VECIN 双缓冲 `2*sizeof(T)` + VECOUT 双缓冲 `2*sizeof(T)` + 4 个 fp32 VECCALC 临时缓冲 `16B`（最坏 float：8+8+16）
- `ubFactor = FloorAlign(FloorDiv(ubSize*9/10, 32), 256)`，下限 256
- tilingKey：fp16→MODE_0、fp32→MODE_1、bf16→MODE_2
- workspace：0（无跨核数据）
- tilingData：`totalNum / blockFactor / ubFactor`

## 4. 关键经验与踩坑

1. **Exp 溢出**：大 x 时 `e^x → inf` 导致 `tanh` NaN。用 `t = 1 - 2/((1+e^x)^2+1)` 统一公式，`inf` 参与运算得到正确极限。
2. **float 按位复制**：float 路径升位/降位不能用 Cast（可能改写 -0/NaN payload），用 `Muls(dst, src, 1.0f)` 按位复制。
3. **模板 tilingKey 检查**：`*_tpl_def.h` 里 `ASCENDC_TPL_UINT_DECL(schMode, N, ...)` 的第二参数 = MODE 数 - 1。模板默认只生成 2 个 MODE（缺 bf16 MODE_2 时 kernel 不会被实例化，运行时 tilingKey=2 找不到实现）。
4. **双缓冲**：`TQue<QuePosition::VECIN, 2>` + `DataCopyPad` 处理任意对齐 blockLen。
5. **常量缓冲复用**：`Duplicate(two, -2.0f, ubFactor)` 在 Process 开头填一次，循环内复用。

## 5. 构建与测试

```bash
# 编译（workdir = project/code）
bash build.sh -j8        # 产物: build/packages/vendors/mish_custom

# 运行示例（本地 NPU）
source ~/Ascend/cann-9.1.0/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=$PWD/build/packages/vendors/mish_custom
export LD_LIBRARY_PATH=$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH
./examples/run.sh

# 提交评测（cannjudge-cli）
python cannjudge_cli.py submit --dry-run   # 先核对 editable 文件清单
python cannjudge_cli.py submit
# 等 3 分钟后查询（submit 轮询的 Running/0 是假象）
python cannjudge_cli.py query --submission-id <id>
```

## 6. 文件清单（editable）

| 文件 | 作用 |
|---|---|
| `op_host/mish_def.cpp` | 算子注册（输入输出 dtype/shape 声明） |
| `op_host/mish_infershape.cpp` | 输出 shape 推导（同输入） |
| `op_host/mish_tiling.cpp` | 多核切分 + ubFactor + tilingKey |
| `op_kernel/mish.h` | kernel 模板 `Mish<T>`（T=float/half/bf16） |
| `op_kernel/mish.cpp` | 3 个 tilingKey 分支入口 |
| `op_kernel/mish_tiling_data.h` | tiling 结构体 |
| `op_kernel/mish_tiling_key.h` | tilingKey 枚举 |

## 7. 评测记录

| 日期 | submission | 结果 |
|---|---|---|
| 2026-12-04 | `6b1242a585ad43bbe0ce9cce` | **Pass**（一次通过） |
