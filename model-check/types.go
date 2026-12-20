package main

import (
	"fmt"
	"math"
	"strings"
)

// ---------------------------------------------------------------------------
// ggml / GGUF 数据类型表
//
// 依据:
//   - ggml/include/ggml.h        enum ggml_type (权威编号)
//   - ggml/src/ggml-common.h     各 block 结构体定义 (块大小/字节数)
//   - ggml/docs/gguf.md          GGUF v3 规范
//
// BlckSize: 块内元素数; TypeSize: 每块字节数。
// 张量字节数 = 元素数 / BlckSize * TypeSize
// ---------------------------------------------------------------------------

type ggmlTypeInfo struct {
	Name     string
	BlckSize uint64
	TypeSize uint64
}

// ggmlTypes 按 ggml_type 枚举编号索引。编号 4/5 (Q4_2/Q4_3)、31-33、36-38
// 为已移除的历史类型, 不存在对应条目。
var ggmlTypes = map[uint32]ggmlTypeInfo{
	0:   {"F32", 1, 4},
	1:   {"F16", 1, 2},
	2:   {"Q4_0", 32, 18},
	3:   {"Q4_1", 32, 20},
	6:   {"Q5_0", 32, 22},
	7:   {"Q5_1", 32, 24},
	8:   {"Q8_0", 32, 34},
	9:   {"Q8_1", 32, 36},
	10:  {"Q2_K", 256, 84},
	11:  {"Q3_K", 256, 110},
	12:  {"Q4_K", 256, 144},
	13:  {"Q5_K", 256, 176},
	14:  {"Q6_K", 256, 210},
	15:  {"Q8_K", 256, 292},
	16:  {"IQ2_XXS", 256, 66},
	17:  {"IQ2_XS", 256, 74},
	18:  {"IQ3_XXS", 256, 98},
	19:  {"IQ1_S", 256, 50},
	20:  {"IQ4_NL", 32, 18},
	21:  {"IQ3_S", 256, 110},
	22:  {"IQ2_S", 256, 82},
	23:  {"IQ4_XS", 256, 136},
	24:  {"I8", 1, 1},
	25:  {"I16", 1, 2},
	26:  {"I32", 1, 4},
	27:  {"I64", 1, 8},
	28:  {"F64", 1, 8},
	29:  {"IQ1_M", 256, 56},
	30:  {"BF16", 1, 2},
	34:  {"TQ1_0", 256, 54},
	35:  {"TQ2_0", 256, 66},
	39:  {"MXFP4", 32, 17},
	40:  {"NVFP4", 64, 36},
	41:  {"Q1_0", 128, 18},
	42:  {"Q2_0", 64, 18},
	43:  {"F8_E4M3", 1, 1},
	143: {"PTQ1_0", 128, 28},
}

// ggmlTypeName 返回类型编号对应的名称; 未知编号返回空字符串。
func ggmlTypeName(id uint32) string {
	if t, ok := ggmlTypes[id]; ok {
		return t.Name
	}
	return ""
}

// ---------------------------------------------------------------------------
// llama.cpp 文件类型表 (general.file_type 元数据)
//
// 注意: general.file_type 使用的不是 ggml 类型枚举, 而是 llama.cpp 的
// llama_ftype 枚举。依据: llama.cpp include/llama.h (enum llama_ftype) 与
// src/llama-model-loader.cpp (llama_ftype_name)。
// 值 1024 (LLAMA_FTYPE_GUESSED) 为"推测"标志位, 与具体类型按位组合。
// ---------------------------------------------------------------------------

const llamaFtypeGuessed = 1024

var llamaFileTypes = map[uint32]string{
	0:   "all F32",
	1:   "F16",
	32:  "BF16",
	2:   "Q4_0",
	3:   "Q4_1",
	8:   "Q5_0",
	9:   "Q5_1",
	7:   "Q8_0",
	38:  "MXFP4 MoE",
	39:  "NVFP4",
	10:  "Q2_K - Medium",
	21:  "Q2_K - Small",
	11:  "Q3_K - Small",
	12:  "Q3_K - Medium",
	13:  "Q3_K - Large",
	14:  "Q4_K - Small",
	15:  "Q4_K - Medium",
	16:  "Q5_K - Small",
	17:  "Q5_K - Medium",
	18:  "Q6_K",
	36:  "TQ1_0",
	37:  "TQ2_0",
	143: "PTQ1_0",
	19:  "IQ2_XXS",
	20:  "IQ2_XS",
	28:  "IQ2_S",
	29:  "IQ2_M",
	22:  "IQ3_XS",
	23:  "IQ3_XXS",
	24:  "IQ1_S",
	31:  "IQ1_M",
	25:  "IQ4_NL",
	30:  "IQ4_XS",
	26:  "IQ3_S",
	27:  "IQ3_S mix",
	40:  "Q1_0",
	41:  "Q2_0",
	42:  "F8_E4M3",
}

// llamaFileTypeLabel 返回 general.file_type 值对应的量化标签。
// 未知值返回 "file_type=N" 形式; 带 GUESSED 标志时加 "(推测) " 前缀。
func llamaFileTypeLabel(u uint32) string {
	base, ok := llamaFileTypes[u & ^uint32(llamaFtypeGuessed)]
	if !ok {
		return fmt.Sprintf("file_type=%d", u)
	}
	if u&llamaFtypeGuessed != 0 {
		return "(推测) " + base
	}
	return base
}

// llamaFileTypeBase 返回量化标签的基础类型名(去掉 " - Small/Medium/Large" 等后缀
// 与 "all " 前缀), 用于与张量类型分布做交叉校验; 未知值返回空字符串。
func llamaFileTypeBase(u uint32) string {
	name := llamaFileTypes[u & ^uint32(llamaFtypeGuessed)]
	if name == "" {
		return ""
	}
	if i := strings.Index(name, " - "); i >= 0 {
		name = name[:i]
	}
	name = strings.TrimPrefix(name, "all ")
	return name
}

// ---------------------------------------------------------------------------
// safetensors 数据类型表
//
// 依据: huggingface/safetensors safetensors/src/tensor.rs (Dtype 枚举)
// 值为每个元素的位数(bitsize)。
// ---------------------------------------------------------------------------

var stDtypeBits = map[string]uint{
	"BOOL":        8,
	"F4":          4, // MXFP4
	"F6_E2M3":     6, // MXFP6
	"F6_E3M2":     6, // MXFP6
	"U8":          8,
	"I8":          8,
	"F8_E5M2":     8,
	"F8_E4M3":     8,
	"F8_E8M0":     8,
	"F8_E4M3FNUZ": 8,
	"F8_E5M2FNUZ": 8,
	"I16":         16,
	"U16":         16,
	"F16":         16,
	"BF16":        16,
	"I32":         32,
	"U32":         32,
	"F32":         32,
	"C64":         64,
	"F64":         64,
	"I64":         64,
	"U64":         64,
}

var fp8Dtypes = map[string]bool{
	"F8_E5M2": true, "F8_E4M3": true, "F8_E4M3FNUZ": true,
	"F8_E5M2FNUZ": true, "E4M3": true, "E5M2": true,
}

// ---------------------------------------------------------------------------
// 报告数据结构
// ---------------------------------------------------------------------------

// CheckItem 是一条完整性检查项。
type CheckItem struct {
	Name   string `json:"name"`
	Status string `json:"status"` // pass | warn | fail | skip
	Detail string `json:"detail,omitempty"`
}

// TypeStat 是某种数据类型(量化格式)的统计。
type TypeStat struct {
	Type     string `json:"type"`
	Tensors  int    `json:"tensors"`
	Elements uint64 `json:"elements"`
	Bytes    uint64 `json:"bytes"`
}

// ModelMeta 是模型信息汇总。
type ModelMeta struct {
	Name            string         `json:"name,omitempty"`
	Architecture    string         `json:"architecture,omitempty"`
	Params          uint64         `json:"params"`
	ParamsEstimated bool           `json:"params_estimated,omitempty"` // 是否按打包规则估算(如 GPTQ 4bit)
	Layers          int64          `json:"layers,omitempty"`
	EmbedDim        int64          `json:"embedding_dim,omitempty"`
	FFNDim          int64          `json:"ffn_dim,omitempty"`
	ContextLength   int64          `json:"context_length,omitempty"`
	VocabSize       int64          `json:"vocab_size,omitempty"`
	WeightBytes     uint64         `json:"weight_bytes"`
	BitsPerWeight   float64        `json:"bits_per_weight"`
	ShardNo         int64          `json:"shard_no,omitempty"`
	ShardCount      int64          `json:"shard_count,omitempty"`
	Extra           map[string]any `json:"extra,omitempty"`
}

// QuantInfo 是量化信息。
type QuantInfo struct {
	Primary   string     `json:"primary,omitempty"`
	Method    string     `json:"method,omitempty"` // safetensors 启发式检测出的量化方法
	Breakdown []TypeStat `json:"breakdown,omitempty"`
}

// FileReport 是单个模型文件的检查结果。
type FileReport struct {
	Path          string         `json:"path"`
	Format        string         `json:"format"` // gguf | safetensors | unknown
	FormatVersion string         `json:"format_version,omitempty"`
	SizeBytes     int64          `json:"size_bytes"`
	SHA256        string         `json:"sha256,omitempty"`
	Model         *ModelMeta     `json:"model,omitempty"`
	Quantization  *QuantInfo     `json:"quantization,omitempty"`
	Checks        []CheckItem    `json:"checks"`
	Tensors       []TensorEntry  `json:"tensors,omitempty"`  // 仅 -v
	Metadata      map[string]any `json:"metadata,omitempty"` // 仅 -v
	OK            bool           `json:"ok"`

	stFile *stFile `json:"-"` // 内部: safetensors 解析结果(目录交叉校验用)

	tensorCount      int   // 内部: 张量数(目录分片交叉校验用)
	shardTensorCount int64 // 内部: split.tensors.count 元数据(全部分片的张量总数)
}

// TensorEntry 是张量明细(-v 模式)。
type TensorEntry struct {
	Name   string   `json:"name"`
	Shape  []uint64 `json:"shape"`
	Type   string   `json:"type"`
	Bytes  uint64   `json:"bytes"`
	Offset uint64   `json:"offset"`
}

// DirReport 是目录(多分片模型)的检查结果。
type DirReport struct {
	Path   string        `json:"path"`
	Files  []*FileReport `json:"files"`
	Total  DirTotals     `json:"totals"`
	Checks []CheckItem   `json:"checks"`
	OK     bool          `json:"ok"`
}

// DirTotals 是目录汇总。
type DirTotals struct {
	FileCount   int    `json:"file_count"`
	SizeBytes   int64  `json:"size_bytes"`
	Params      uint64 `json:"params"`
	WeightBytes uint64 `json:"weight_bytes"`
}

// ---------------------------------------------------------------------------
// 格式化辅助
// ---------------------------------------------------------------------------

// formatBytes 返回人类可读的文件大小。
func formatBytes(n int64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(unit), 1
	for v := n / unit; v >= unit && exp < 5; v /= unit {
		div *= unit
		exp++
	}
	units := []string{"", "K", "M", "G", "T", "P"}
	return fmt.Sprintf("%.2f %siB", float64(n)/float64(div), units[exp])
}

// formatParams 返回人类可读的参数量, 如 7.24B。
func formatParams(n uint64) string {
	switch {
	case n >= 1_000_000_000_000:
		return fmt.Sprintf("%.2fT", float64(n)/1e12)
	case n >= 1_000_000_000:
		return fmt.Sprintf("%.2fB", float64(n)/1e9)
	case n >= 1_000_000:
		return fmt.Sprintf("%.1fM", float64(n)/1e6)
	case n >= 1_000:
		return fmt.Sprintf("%.1fK", float64(n)/1e3)
	default:
		return fmt.Sprintf("%d", n)
	}
}

// formatInt 千分位格式化。
func formatInt(n uint64) string {
	s := fmt.Sprintf("%d", n)
	if len(s) <= 3 {
		return s
	}
	var parts []string
	for i := len(s); i > 0; i -= 3 {
		start := i - 3
		if start < 0 {
			start = 0
		}
		parts = append([]string{s[start:i]}, parts...)
	}
	return strings.Join(parts, ",")
}

// clampF32 将 float64 安全转为 float32 显示值。
func clampF32(f float64) float64 {
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return 0
	}
	return f
}
