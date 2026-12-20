package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
)

// ANSI 颜色(仅终端启用)。
type painter struct{ enabled bool }

func (p painter) color(code, s string) string {
	if !p.enabled {
		return s
	}
	return "\033[" + code + "m" + s + "\033[0m"
}

func (p painter) green(s string) string  { return p.color("32", s) }
func (p painter) red(s string) string    { return p.color("31", s) }
func (p painter) yellow(s string) string { return p.color("33", s) }
func (p painter) cyan(s string) string   { return p.color("36", s) }
func (p painter) dim(s string) string    { return p.color("2", s) }

var paint = painter{enabled: isTerminal(os.Stdout)}

func statusIcon(status string) string {
	switch status {
	case "pass":
		return paint.green("✓")
	case "warn":
		return paint.yellow("⚠")
	case "fail":
		return paint.red("✗")
	default:
		return paint.dim("-")
	}
}

func section(title string) string {
	runeLen := len([]rune(title))
	pad := 46 - runeLen - 3
	if pad < 0 {
		pad = 0
	}
	return paint.cyan("── " + title + " " + strings.Repeat("─", pad))
}

// renderFileText 渲染单个文件的文本报告。
func renderFileText(rep *FileReport, verbose bool) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s %s\n", paint.cyan("文件:"), rep.Path)
	fmt.Fprintf(&b, "%s %s (%s 字节)\n", paint.cyan("大小:"), formatBytes(rep.SizeBytes), formatInt(uint64(rep.SizeBytes)))
	if rep.Format == "gguf" {
		fmt.Fprintf(&b, "%s GGUF %s\n", paint.cyan("格式:"), rep.FormatVersion)
	} else if rep.Format == "safetensors" {
		fmt.Fprintf(&b, "%s safetensors\n", paint.cyan("格式:"))
	} else {
		fmt.Fprintf(&b, "%s 未知格式\n", paint.cyan("格式:"))
	}
	if rep.SHA256 != "" {
		fmt.Fprintf(&b, "%s %s\n", paint.cyan("SHA256:"), rep.SHA256)
	}

	if rep.Model != nil && rep.Model.Params > 0 {
		b.WriteString(section("模型信息") + "\n")
		m := rep.Model
		if m.Name != "" {
			fmt.Fprintf(&b, "  %-10s %s\n", "名称:", m.Name)
		}
		if m.Architecture != "" {
			fmt.Fprintf(&b, "  %-10s %s\n", "架构:", m.Architecture)
		}
		paramLabel := formatParams(m.Params)
		if m.ParamsEstimated {
			paramLabel += " (估算)"
		}
		fmt.Fprintf(&b, "  %-10s %s  (%s)\n", "参数规模:", paint.green(paramLabel), formatInt(m.Params))
		if m.WeightBytes > 0 {
			bpw := ""
			if m.BitsPerWeight > 0 {
				bpw = fmt.Sprintf(", 平均 %.2f bit/权重", m.BitsPerWeight)
			}
			fmt.Fprintf(&b, "  %-10s %s%s\n", "权重大小:", formatBytes(int64(m.WeightBytes)), bpw)
		}
		if rep.Quantization != nil {
			q := rep.Quantization.Primary
			if q == "" {
				q = "未量化"
			}
			if rep.Quantization.Method != "" && rep.Format == "safetensors" {
				q = rep.Quantization.Method
			}
			fmt.Fprintf(&b, "  %-10s %s\n", "量化:", paint.green(q))
		}
		if m.Layers > 0 {
			fmt.Fprintf(&b, "  %-10s %d\n", "层数:", m.Layers)
		}
		if m.EmbedDim > 0 {
			fmt.Fprintf(&b, "  %-10s %d\n", "嵌入维度:", m.EmbedDim)
		}
		if m.FFNDim > 0 {
			fmt.Fprintf(&b, "  %-10s %d\n", "FFN 维度:", m.FFNDim)
		}
		if m.ContextLength > 0 {
			fmt.Fprintf(&b, "  %-10s %d\n", "上下文长度:", m.ContextLength)
		}
		if m.VocabSize > 0 {
			fmt.Fprintf(&b, "  %-10s %s\n", "词表大小:", formatInt(uint64(m.VocabSize)))
		}
		if m.ShardCount > 0 {
			if m.ShardNo > 0 {
				fmt.Fprintf(&b, "  %-10s 第 %d/%d 片\n", "分片:", m.ShardNo, m.ShardCount)
			} else {
				fmt.Fprintf(&b, "  %-10s 第 1/%d 片 (元数据 split.no 为 0 基)\n", "分片:", m.ShardCount)
			}
		}
	}

	if rep.Quantization != nil && len(rep.Quantization.Breakdown) > 0 {
		b.WriteString(section("量化/类型分布") + "\n")
		totalBytes := uint64(0)
		for _, st := range rep.Quantization.Breakdown {
			totalBytes += st.Bytes
		}
		for _, st := range rep.Quantization.Breakdown {
			pct := 0.0
			if totalBytes > 0 {
				pct = float64(st.Bytes) / float64(totalBytes) * 100
			}
			fmt.Fprintf(&b, "  %-12s %6d 个张量  %10s  %6.2f%%  %s 个元素\n",
				st.Type, st.Tensors, formatBytes(int64(st.Bytes)), pct, formatParams(st.Elements))
		}
	}

	if verbose {
		if len(rep.Tensors) > 0 {
			b.WriteString(section("张量明细") + "\n")
			for _, t := range rep.Tensors {
				shape := make([]string, len(t.Shape))
				for i, d := range t.Shape {
					shape[i] = fmt.Sprintf("%d", d)
				}
				fmt.Fprintf(&b, "  %-60s %-16s [%s]  %s\n",
					trunc(t.Name, 60), t.Type, strings.Join(shape, "×"), formatBytes(int64(t.Bytes)))
			}
		}
		if len(rep.Metadata) > 0 {
			b.WriteString(section("元数据") + "\n")
			keys := make([]string, 0, len(rep.Metadata))
			for k := range rep.Metadata {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			for _, k := range keys {
				v := rep.Metadata[k]
				s := fmt.Sprintf("%v", v)
				if len(s) > 120 {
					s = s[:120] + "..."
				}
				fmt.Fprintf(&b, "  %s = %s\n", k, s)
			}
		}
	}

	b.WriteString(section("完整性检查") + "\n")
	for _, c := range rep.Checks {
		line := fmt.Sprintf("  %s %-12s %s", statusIcon(c.Status), c.Name, c.Detail)
		b.WriteString(line + "\n")
	}

	b.WriteString("\n")
	switch {
	case !rep.OK:
		b.WriteString(paint.red("结果: 未通过 ✗") + "\n")
	case hasWarn(rep.Checks):
		b.WriteString(paint.yellow("结果: 通过(有警告) ⚠") + "\n")
	default:
		b.WriteString(paint.green("结果: 通过 ✓") + "\n")
	}
	return b.String()
}

// renderDirText 渲染目录报告。
func renderDirText(dr *DirReport, verbose bool) string {
	var b strings.Builder
	for _, rep := range dr.Files {
		b.WriteString(renderFileText(rep, verbose))
		b.WriteString("\n")
	}
	b.WriteString(section("目录汇总") + "\n")
	fmt.Fprintf(&b, "  文件数: %d, 总大小: %s\n", dr.Total.FileCount, formatBytes(dr.Total.SizeBytes))
	if dr.Total.Params > 0 {
		fmt.Fprintf(&b, "  参数合计: %s (%s)\n", formatParams(dr.Total.Params), formatInt(dr.Total.Params))
	}
	for _, c := range dr.Checks {
		fmt.Fprintf(&b, "  %s %-12s %s\n", statusIcon(c.Status), c.Name, c.Detail)
	}
	b.WriteString("\n")
	switch {
	case !dr.OK:
		b.WriteString(paint.red("结果: 未通过 ✗") + "\n")
	case hasWarn(dr.Checks):
		b.WriteString(paint.yellow("结果: 通过(有警告) ⚠") + "\n")
	default:
		b.WriteString(paint.green("结果: 通过 ✓") + "\n")
	}
	return b.String()
}

// renderJSON 渲染 JSON 报告。
func renderJSON(v any) (string, error) {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return "", err
	}
	return string(data), nil
}

func hasWarn(checks []CheckItem) bool {
	for _, c := range checks {
		if c.Status == "warn" {
			return true
		}
	}
	return false
}

func trunc(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}
