# model-check

模型文件完整性检查命令行工具（Go 实现，零第三方依赖）。

支持两种主流模型格式：

- **GGUF** — llama.cpp / Ollama 生态（规范依据 [ggml/docs/gguf.md](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)）
- **safetensors** — HuggingFace transformers 生态（规范依据 [huggingface/safetensors](https://github.com/huggingface/safetensors)）

## 功能

**完整性检查**

- 文件头/魔数/版本校验，元数据与张量信息完整解析
- 张量数据偏移、大小、连续性与文件边界校验（检测下载截断、文件损坏）
- 多分片模型：分片齐全性、`split.tensors.count` / `model.safetensors.index.json` 交叉校验
- 可选 SHA256 计算（带进度显示）、可选全文件深度读取

**模型信息**

- 参数规模（精确值 + 人类可读格式，如 `30.5B`）
- 量化方式：GGUF 读取 `general.file_type`（按 llama.cpp 的 `llama_ftype` 枚举解释，如 `7`→`Q8_0`、`15`→`Q4_K - Medium`，含 `(推测)` GUESSED 标志处理）并给出逐类型分布，同时交叉校验声明类型与实际张量类型是否一致；safetensors 通过 dtype 与张量命名启发式识别 GPTQ / AWQ / bitsandbytes (NF4/FP4) / FP8 / compressed-tensors / MXFP4 等
- 平均 bit/权重、权重字节数
- 架构、层数、嵌入维度、FFN 维度、上下文长度、词表大小等超参数
- 对 GPTQ 等打包存储的量化格式，按打包规则估算逻辑参数量（如 int32 中打包 8 个 4bit 权重）

## 构建

```bash
go build -o model-check .
```

需要 Go 1.22+，无第三方依赖。

## 使用

```bash
# 检查单个 GGUF 文件
model-check Qwen3-8B-Q4_K_M.gguf

# 检查目录（自动识别多分片模型并校验分片完整性）
model-check ./Qwen3-30B-A3B-Q4_K_M/

# safetensors 文件/目录同样支持
model-check model.safetensors
model-check ./my-model-dir/

# JSON 输出（便于脚本处理）
model-check -json model.gguf

# 显示张量明细与全部元数据
model-check -v model.gguf

# 检查并计算 SHA256（大文件显示进度）
model-check -hash large-model.gguf

# 仅计算 SHA256
model-check hash model.gguf

# 深度校验：完整读取文件全部字节（检测 IO 层错误，较慢）
model-check -deep model.gguf
```

### 输出示例

```
文件: SimpleTest-1B-Q4_K_M.gguf
大小: 65.48 MiB (68,657,120 字节)
格式: GGUF v3
── 模型信息 ───────────────────────────────────────
  名称:        SimpleTest-1B
  架构:        llama
  参数规模:      37.0M  (36,963,328)
  权重大小:      64.75 MiB, 平均 14.70 bit/权重
  量化:        Q4_K
  层数:        16
  ...
── 量化/类型分布 ────────────────────────────────────
  F16               1 个张量   62.50 MiB   96.52%  32.8M 个元素
  Q4_K              3 个张量    2.25 MiB    3.47%  4.2M 个元素
  ...
── 完整性检查 ───────────────────────────────────────
  ✓ 魔数           GGUF
  ✓ 版本号          GGUF v3
  ✓ 元数据解析        12 个键值对
  ...
结果: 通过 ✓
```

### 退出码

| 码 | 含义 |
|----|------|
| 0 | 检查通过（可能含警告） |
| 1 | 检查未通过（文件损坏/截断/分片缺失等） |
| 2 | 用法错误或文件无法访问 |

适合集成到下载脚本 / CI：

```bash
model-check -json model.gguf | jq '.ok'
```

## 检查项说明

### GGUF

| 检查项 | 说明 |
|--------|------|
| 魔数/版本号 | `GGUF` 魔数，v2/v3 版本，大端序文件检测 |
| 元数据解析 | 全部键值对可解析（大型词表数组只记录长度不展开） |
| 张量信息 | 名称/维度/类型/偏移完整，类型在 ggml 类型表内 |
| 数据区 | 每个张量的 `[offset, offset+size)` 落在文件内 |
| 数据区布局 | 张量按头部声明连续排列（与 ggml 官方加载器同等校验） |
| 文件大小 | 头部声明的数据区末端与实际文件大小一致（截断→失败，多余字节→警告） |
| 量化类型 | `general.file_type`（llama_ftype 枚举）声明的类型应出现在张量类型分布中，否则警告（文件可能被重新量化或元数据有误） |
| 分片张量 | `split.tensors` 声明的张量存在于本分片（旧版分片格式） |
| 分片交叉校验 | 目录模式下：分片编号齐全、`split.count` 与文件名一致、各分片张量合计等于 `split.tensors.count`（新版分片格式） |

### safetensors

| 检查项 | 说明 |
|--------|------|
| 文件头 | 头部长度合理、以 `{` 开头、JSON 可解析 |
| 张量信息 | dtype/shape/data_offsets 齐全，dtype 已知，声明字节数与 shape 推算一致 |
| 数据区 | 所有张量偏移落在文件内（截断→失败），末尾多余字节→警告 |
| 偏移重叠 | 张量数据区不应重叠（重叠→警告） |
| index 交叉校验 | 目录模式下：`weight_map` 引用的分片均存在、`total_size` 与各分片权重合计一致 |

## 已知限制

- **无法检测位翻转**：结构校验基于头部声明，文件内容中间的比特损坏（非截断）需要对照官方 SHA256 才能发现。可用 `model-check hash` 计算校验和与下载源比对。
- **safetensors 量化方法为启发式识别**：基于张量命名（`qweight`/`g_idx`/`quant_state` 等）与 dtype 特征，无法 100% 区分 GPTQ 与 AWQ 等相似格式；有 `config.json` 的目录可参考其中 `quantization_config` 字段。
- **量化参数量为估算**：GPTQ/AWQ 等按打包规则（int32×8、uint8×2）折算逻辑参数量，报告中以"(估算)"标注。
- 大端序 GGUF 文件不支持（与 llama.cpp 当前加载器行为一致）。

## 项目结构

```
main.go            CLI 入口与参数解析
check.go           格式识别、目录/分片调度、深度读取
gguf.go            GGUF v2/v3 解析与完整性检查
safetensors.go     safetensors 解析、量化识别
types.go           ggml/safetensors 类型表、报告数据结构、格式化
report.go          文本/JSON 报告渲染
hash.go            SHA256（带进度）
*_test.go          单元测试（含合成 GGUF/safetensors 构造器）
```

类型表数据来源：ggml 官方 `include/ggml.h`（类型枚举）、`src/ggml-common.h`（块结构大小）、safetensors 官方 `tensor.rs`（dtype 表）。