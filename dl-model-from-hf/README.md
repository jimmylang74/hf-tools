# dl-model-from-hf

从 Hugging Face 搜索模型、列出量化版本 (Q2/Q4 等)、并用 aria2c 分块并行下载的命令行工具。

目前仅支持 Ubuntu。

## 依赖

需要 `aria2c`:

```bash
sudo apt update && sudo apt install -y aria2
```

## 构建

```bash
go build -o dl-model-from-hf .
```

## 用法

```bash
# 交互式: 搜索模型, 选择仓库和量化级别
./dl-model-from-hf -model "Qwen3-8B"

# 直接指定量化级别, 非交互下载
./dl-model-from-hf -model "Qwen2.5-0.5B-Instruct-GGUF" -quant Q4_K_M -yes

# 指定保存目录
./dl-model-from-hf -model "Qwen3-8B" -o /data/models
```

### 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `-model` | 要搜索的模型名称 (必填) | - |
| `-quant` | 按量化级别过滤, 如 `Q4` 或 `Q4_K_M` | 空 (交互式选择) |
| `-o` | 模型保存目录 | `./downloads` |
| `-limit` | 搜索结果返回的仓库数量上限 | `20` |
| `-token` | HF Access Token (下载受限模型时需要) | 环境变量 `HF_TOKEN` |
| `-endpoint` | HF 地址, 镜像可改为 `https://hf-mirror.com` | `https://huggingface.co` |
| `-yes` | 非交互模式: 自动选第一个仓库和全部量化文件 | `false` |
| `-version` | 显示版本号 | - |

### 交互模式流程

1. 按 `-model` 关键词搜索 Hugging Face (按下载量排序)
2. 列出每个仓库包含的量化级别和总大小, 选择仓库
3. 列出选定仓库的量化文件分组, 选择要下载的量化 (支持多选, 如输入 `1,3`)
4. aria2c 分块并行下载, 实时显示进度

## 说明

- 量化识别基于文件名正则 (`Q2_K`、`Q4_K_M`、`IQ2_XXL`、`BF16`、`FP16` 等) 及路径目录分量 ("文件夹即量化" 布局); 根目录辅助文件 (mtp-*、mmproj-* 等) 归入单独的 "(其他文件)" 分组
- 下载支持断点续传 (`--continue`), 重复运行会接着上次进度
- 受限模型需设置 `HF_TOKEN` 环境变量或 `-token` 参数
- 国内网络可加 `-endpoint https://hf-mirror.com` 使用镜像

## 已知 BUG

暂无。

## BUG 修复记录

### BUG 1: 根目录辅助文件 (mtp-* / mmproj-*) 会混入同名量化分组, 甚至凭空制造量化分组 (已修复)

**现象** (以 `SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF` 为例, "每个量化级别一个目录" 的仓库布局):

该仓库根目录有如下辅助文件, 文件名中恰好带有量化标签:

| 文件 | 大小 | 后果 |
|------|------|------|
| `mtp-q2_0.gguf` | 0.83 GiB | 被并入 `Q2_0` 分组, 与 `Q2_0/` 下真正的 2 个分片 (35.4 + 26.8 ≈ 62.2 GiB) 一起被选中 |
| `mtp-Qwen3.8-Flash-Next-Q4_0.gguf` | 2.05 GiB | 凭空制造出一个 `Q4_0` 分组 (仓库中并不存在 `Q4_0/` 目录) |
| `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` | 3.85 GiB | 同上, 凭空制造 `Q8_0` 分组 |
| `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | 0.85 GiB | 同上, 凭空制造 `BF16` 分组 |

具体影响:

1. `-quant Q2_0` 时, `filterByQuant` 对完整路径做不区分大小写的子串匹配, 根目录的 `mtp-q2_0.gguf` 会连同 `Q2_0/` 的 ~62 GiB 分片一起被选中下载 (用户本想只要主模型分片);
2. 交互式选择看到的"量化级别列表"里会出现 Q4_0、Q8_0、BF16 等实际不存在的量化分组, 造成误导;
3. `-yes` (不带 `-quant`) 模式下载全部文件, 上述辅助文件同样包含在内。

**根因**: `quant.go` 中 `quantTagOf` 只检查文件基名 (`LastIndexByte('/')` 之后部分), `groupByQuantization` 无条件按标签把所有文件归组, 完全没有考虑 `f.Path` 的目录部分, 即未识别"文件夹即量化级别"的仓库布局。

**历史症状** (已修复, 仅作背景): 更早版本因 `hfapi.go` 文件列表不递归, 选择 Q2_0 时只能看到根目录文件 (于是只下到 0.83 GiB 的 MTP 文件, 拿不到 ~62 GiB 分片)。递归列表 (`listFiles`/`listFilesIn`) 已修复并有 `hfapi_test.go` 覆盖; 但辅助文件混入分组的问题仍存在。

**安全复现** (不会下载大文件; 已修复, 不再复现): `./dl-model-from-hf -model "SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF" -quant Q2_0`, 修复后仅列出 `Q2_0/` 下 2 个分片 (~62.2 GiB), 不再混入根目录 `mtp-q2_0.gguf`。

**修复说明**:

- `quant.go` 新增 `quantDirTagOf`/`isFolderQuantLayout`: 检测"文件夹即量化"布局 (文件路径中含量化目录分量), 从目录分量 (由内向外) 识别量化标签;
- `groupByQuantization` 在该布局下按目录分量分组, 无量化目录分量的根目录辅助文件 (mtp-*、mmproj-*、README 等) 剥离到单独的 "(其他文件)" 分组 (仍可选择下载);
- `quantTagsOf` 只统计真实量化目录, 仓库列表摘要不再凭空显示 Q4_0、BF16 等量化级别;
- `ui.go` 的 `-quant` 过滤改为按分组量化标签整体匹配 (`groupMatchesQuant`), "(其他文件)" 分组不匹配任何量化过滤条件, 辅助文件不再因子串匹配完整路径被误选 (原 `filterByQuant` 全路径子串匹配已移除);
- 单元测试见 `quant_test.go` (文件夹布局/平铺布局/目录分量识别), 并已用上述真实仓库验证。
