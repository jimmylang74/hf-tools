package main

import (
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// quantRe 匹配常见量化标签: Q4_K_M, Q4_K, Q3, IQ4_XS, Q2_K_XL, BF16, FP16, F16, F32 等。
// 使用单词边界避免误匹配型号名 (如 "Qwen3" 中的 Q3 不会匹配, 因为 Q 后面是字母)。
var quantRe = regexp.MustCompile(`(?i)\b((?:[Ii][Qq][0-9]+(?:_[A-Za-z0-9]+)*|[Qq][0-9]+(?:_[A-Za-z0-9]+)*|BF16|FP16|F16|F32))\b`)

// otherGroupTag 是"其他文件"分组的特殊标签, 用于收纳文件夹即量化布局中
// 根目录的辅助文件 (mtp-*, mmproj-* 等), 避免它们混入同名量化分组或凭空制造分组。
const otherGroupTag = "\x00other"

// QuantGroup 是同一量化级别的文件分组。
type QuantGroup struct {
	Tag   string // 量化标签, 如 "Q4_K_M"; 未识别的文件归入 ""; 其他文件归入 otherGroupTag
	Files []FileEntry
}

// quantTagOf 从文件名提取量化标签, 未识别返回 ""。
func quantTagOf(name string) string {
	base := name
	if i := strings.LastIndexByte(base, '/'); i >= 0 {
		base = base[i+1:]
	}
	m := quantRe.FindString(base)
	if m == "" {
		return ""
	}
	return strings.ToUpper(m)
}

// quantDirTagOf 从文件路径的目录分量中提取量化标签 (由内向外, 取最靠近文件的
// 量化目录分量), 无量化目录分量返回 ""。用于识别"文件夹即量化级别"的仓库布局。
func quantDirTagOf(path string) string {
	dir := path
	if i := strings.LastIndexByte(dir, '/'); i >= 0 {
		dir = dir[:i]
	} else {
		return "" // 根目录文件, 无目录分量
	}
	comps := strings.Split(dir, "/")
	for i := len(comps) - 1; i >= 0; i-- {
		if t := quantTagOf(comps[i]); t != "" {
			return t
		}
	}
	return ""
}

// isFolderQuantLayout 检测仓库是否为"文件夹即量化级别"布局:
// 至少有一个文件的路径中存在量化目录分量 (如 Q2_0/、Q4_K_M/ 下的文件)。
func isFolderQuantLayout(files []FileEntry) bool {
	for _, f := range files {
		if quantDirTagOf(f.Path) != "" {
			return true
		}
	}
	return false
}

// quantTagsOf 返回文件名列表中出现的全部量化标签 (去重、排序)。
// 文件夹即量化布局下只统计目录分量上的量化标签, 避免根目录辅助文件
// (mtp-*, mmproj-* 等) 凭空制造出实际不存在的量化分组。
func quantTagsOf(files []FileEntry) []string {
	folderLayout := isFolderQuantLayout(files)
	seen := map[string]bool{}
	var tags []string
	for _, f := range files {
		var t string
		if folderLayout {
			t = quantDirTagOf(f.Path)
		} else {
			t = quantTagOf(f.Path)
		}
		if t != "" && !seen[t] {
			seen[t] = true
			tags = append(tags, t)
		}
	}
	sort.Slice(tags, func(i, j int) bool { return quantSortKey(tags[i]) < quantSortKey(tags[j]) })
	return tags
}

// groupByQuantization 把文件按量化级别分组。
//
// 两种布局:
//   - 平铺布局: 按文件名中的量化标签分组 (原行为);
//   - 文件夹即量化布局 (存在量化目录分量): 按目录分量分组, 根目录等
//     无量化目录分量的文件 (mtp-*、mmproj-* 等辅助文件) 剥离到单独的
//     "其他文件"分组 (Tag = otherGroupTag), 不再混入量化分组。
func groupByQuantization(files []FileEntry) []QuantGroup {
	folderLayout := isFolderQuantLayout(files)
	byTag := map[string][]FileEntry{}
	order := []string{}
	for _, f := range files {
		var tag string
		if folderLayout {
			tag = quantDirTagOf(f.Path)
			if tag == "" {
				tag = otherGroupTag // 根目录辅助文件等 → "其他文件"分组
			}
		} else {
			tag = quantTagOf(f.Path)
		}
		if _, ok := byTag[tag]; !ok {
			order = append(order, tag)
		}
		byTag[tag] = append(byTag[tag], f)
	}
	sort.Slice(order, func(i, j int) bool { return quantSortKey(order[i]) < quantSortKey(order[j]) })

	groups := make([]QuantGroup, 0, len(order))
	for _, tag := range order {
		groups = append(groups, QuantGroup{Tag: tag, Files: byTag[tag]})
	}
	return groups
}

// quantSortKey 用于对量化标签排序: 位宽小的在前 (Q2 < Q4 < Q8 < F16), 未识别的最后。
func quantSortKey(tag string) int {
	if tag == "" {
		return 9999
	}
	t := strings.ToUpper(tag)
	t = strings.TrimPrefix(t, "IQ")
	t = strings.TrimPrefix(t, "Q")
	t = strings.TrimPrefix(t, "F")
	digits := make([]rune, 0, 2)
	for _, r := range t {
		if r >= '0' && r <= '9' {
			digits = append(digits, r)
		} else {
			break
		}
	}
	if len(digits) == 0 {
		return 9999
	}
	n := 0
	for _, r := range digits {
		n = n*10 + int(r-'0')
	}
	return n
}

// quantLabelMatches 判断量化标签是否匹配用户的 -quant 过滤条件
// (不区分大小写, 子串匹配)。仓库级过滤 (filterHitsByQuant) 与仓库内
// 分组过滤 (groupMatchesQuant) 共用此逻辑, 保证两处语义一致。
func quantLabelMatches(tag, quant string) bool {
	return strings.Contains(strings.ToUpper(tag), strings.ToUpper(strings.TrimSpace(quant)))
}

// groupMatchesQuant 判断分组的量化标签是否匹配用户的 -quant 过滤条件。
// "其他文件"分组不匹配任何量化过滤条件。
func groupMatchesQuant(g QuantGroup, quant string) bool {
	if g.Tag == otherGroupTag {
		return false
	}
	return quantLabelMatches(g.Tag, quant)
}

// filterHitsByQuant 仓库级 -quant 过滤: 只保留量化摘要中存在匹配标签的仓库
// (不区分大小写, 子串匹配, 与 groupMatchesQuant 语义一致)。
// 摘要为空的仓库 (文件列表获取失败, 或仓库中没有任何量化文件) 不保留。
// quant 为空时原样返回 hits。
func filterHitsByQuant(hits []ModelHit, summaries map[string][]string, quant string) []ModelHit {
	if strings.TrimSpace(quant) == "" {
		return hits
	}
	filtered := make([]ModelHit, 0, len(hits))
	for _, h := range hits {
		for _, tag := range summaries[h.ID] {
			if quantLabelMatches(tag, quant) {
				filtered = append(filtered, h)
				break
			}
		}
	}
	return filtered
}

func fmtSize(n int64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(unit), 0
	for m := n / unit; m >= unit; m /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %cB", float64(n)/float64(div), "KMGTPE"[exp])
}

// fmtCount 给整数加千分位, 便于阅读下载量/点赞数。
func fmtCount(n int) string {
	s := strconv.Itoa(n)
	if len(s) <= 3 {
		return s
	}
	var parts []string
	for len(s) > 3 {
		parts = append([]string{s[len(s)-3:]}, parts...)
		s = s[:len(s)-3]
	}
	return strings.Join(append([]string{s}, parts...), ",")
}
