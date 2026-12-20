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

# 只下载仓库内的单个文件 (如某个分片, 支持逗号分隔多个)
./dl-model-from-hf -model "Qwen3-8B" -file "Q4_K_M/Qwen3-8B-Q4_K_M-00001-of-00002.gguf"

# 完整路径内嵌仓库 (org/name/文件路径): 一个参数搞定, 无需 -model/-repo
./dl-model-from-hf -file "ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" -yes

# 已知仓库 ID: 直接指定仓库, 跳过搜索, 交互式选文件
./dl-model-from-hf -repo "ggml-org/Qwen4-35B-A3B-GGUF"

# 指定保存目录
./dl-model-from-hf -model "Qwen3-8B" -o /data/models
```

### 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `-model` | 要搜索的模型名称 (与 `-repo`、`-file` 内嵌仓库三选一) | - |
| `-repo` | 直接指定仓库 ID, 跳过搜索与仓库选择 (与 `-model`、`-file` 内嵌仓库三选一) | 空 |
| `-quant` | 按量化级别过滤, 如 `Q4` 或 `Q4_K_M`: 只保留含该量化的候选仓库, 且只下载匹配的量化文件 | 空 (交互式选择) |
| `-file` | 只下载指定文件: 仓库内相对路径, 逗号分隔可多个, 如 `Q4_K_M/model-00001-of-00002.gguf`; 也可用完整路径内嵌仓库 (`org/name/文件路径`, 此时无需 `-model`/`-repo`); 指定后跳过文件选择, 优先于 `-quant` | 空 |
| `-o` | 模型保存目录 | `./downloads` |
| `-limit` | 候选仓库列表展示数量上限 (搜索内部至少拉取 100 条, 官方/知名组织仓库优先) | `20` |
| `-token` | HF Access Token (下载受限模型时需要) | 环境变量 `HF_TOKEN` |
| `-endpoint` | HF 地址, 镜像可改为 `https://hf-mirror.com` | `https://huggingface.co` |
| `-yes` | 非交互模式: 自动选第一个仓库和全部量化文件 | `false` |
| `-version` | 显示版本号 | - |

### 交互模式流程

1. 按 `-model` 关键词搜索 Hugging Face (官方/知名组织仓库置顶, 同档按下载量排序; 指定 `-quant` 时只保留含匹配量化的仓库)
2. 列出每个仓库包含的量化级别和总大小, 选择仓库
3. 列出选定仓库的量化文件分组, 选择要下载的量化 (支持多选, 如输入 `1,3`; 输入 `b` 可返回上一级重新选择仓库)
4. aria2c 分块并行下载, 实时显示进度
5. 下载完成后逐个校验文件完整性 (LFS 文件比对 SHA256, 普通文件比对 git blob SHA1); 校验失败时列出失败文件, 给出删除命令 (rm -f) 与重新运行的完整命令行, 是否删除由用户判断 (不自动删除)

## 说明

- 量化识别基于文件名正则 (`Q2_K`、`Q4_K_M`、`IQ2_XXL`、`BF16`、`FP16` 等) 及路径目录分量 ("文件夹即量化" 布局); 根目录辅助文件 (mtp-*、mmproj-* 等) 归入单独的 "(其他文件)" 分组
- 官方/知名组织仓库带 ★ 标记并置顶显示: `ggml-org`、`Qwen` 为 ★官方, `unsloth`、`bartowski`、`mradermacher` 为 ★知名量化; 组织表见 `hfapi.go` 的 `knownOrgs`, 可按需增删
- ★标记带颜色显示以便区分: ★官方 红色, ★知名量化 绿色 (仅在输出到终端时启用, 设置 `NO_COLOR` 环境变量可关闭; 配色见 `ui.go` 的 `badgeColorOf`)
- 候选列表新增 规模/类型 两列: 规模 (蓝色) 为模型参数规模 — safetensors 仓库取搜索 API `expand[]=safetensors` 的 `safetensors.total` (精确值, 如 8.19B; MoE 为总参数而非激活参数), GGUF 仓库无此字段, 回退为从仓库名解析 (如 8B / 0.5B / 235B); 类型 (黄色) 为 MoE 或 稠密, 按仓库名命名特征判断 (激活参数记法 A3B、专家记法 8x7B/16E、字面 MoE 等); 无法识别时显示 -
- 下载支持断点续传 (`--continue`), 重复运行会接着上次进度
- `-file` 可直接指定仓库内的单个/多个文件下载 (逗号分隔): 先按完整路径精确匹配, 再按文件名 (不区分大小写) 匹配; 多个目录存在同名文件时须用完整路径指定; 匹配失败会列出相似候选帮助定位
- `-file` 条目可用完整路径 `org/name/文件路径` 内嵌仓库 (HF 仓库 ID 恒为两段, 条目 3 段及以上即视为内嵌仓库), 此时无需 `-model`/`-repo`; 所有条目须属于同一仓库; 仓库来源优先级: `-file` 内嵌仓库 > `-repo` > `-model` 搜索
- 下载完成后自动校验每个文件的完整性: LFS 文件计算 SHA256 与 tree API 的 `lfs.oid` 比对, 普通文件计算 git blob SHA1 与 `oid` 比对; 大小不符或校验值不一致时列出失败文件, 并给出删除命令 (`rm -f ...`, 仅含实际存在的文件) 与重新运行的完整命令行 (按当前参数重建, 断点续传); 不自动删除文件 — 模型文件可能有几十 GB, 是否删除由用户判断; `-token` 属敏感信息不回显, 以注释提示自行附加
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

### BUG 2: ggml-org 等官方仓库不在候选列表中, 且无法按量化级别筛选仓库 (已修复)

**现象**: 运行 `./dl-model-from-hf -model qwen3.8-flash-next` 时, 候选仓库列表 (默认 20 个) 中没有 `ggml-org/Qwen3.8-Flash-Next-GGUF`, 但该仓库实际提供 Q2_K 等 GGUF 量化, 可以正常下载。

**根因**:

1. 搜索按下载量降序 (`sort=downloads`) 且默认只取前 20 个 (`-limit` 默认 20)。`ggml-org` 仓库下载量约 7 万, 在该关键词下排第 45 位 (大量 abliterated/GSQ-RCO 等衍生仓库下载量被刷到数百万), 被 `-limit` 截断;
2. `-quant` 只在选定仓库后过滤文件, 不参与候选仓库筛选, 用户无法在选仓库阶段就按量化级别缩小范围;
3. 候选列表没有任何官方/权威标识, 用户难以判断哪些仓库可信。

**修复说明**:

- 搜索内部至少拉取 100 条候选 (`hfapi.go` 的 `minSearchFetch`), 排序截断后再展示 `-limit` 条, 官方仓库不再因下载量排名靠后被截掉;
- 新增 `knownOrgs` 组织表 + `sortHitsByOrg`: `ggml-org`、`Qwen` (★官方) 与 `unsloth`、`bartowski`、`mradermacher` (★知名量化) 仓库置顶 (稳定排序, 同档内仍按下载量), 列表中以 ★ 标记并附图例说明 (`repoLabel`/`orgBadgeOf`);
- `-quant` 增加仓库级过滤 (`quant.go` 的 `filterHitsByQuant`): 只保留量化摘要中含匹配标签的仓库 (不区分大小写、子串匹配, 与仓库内文件过滤 `groupMatchesQuant` 共用 `quantLabelMatches`, 语义一致); 摘要为空 (获取失败或无量化文件) 的仓库不保留; 无匹配仓库时报错并提示增大 `-limit`;
- 单元测试见 `hfapi_test.go` (置顶排序/组织标记) 与 `quant_test.go` (仓库级量化过滤)。
