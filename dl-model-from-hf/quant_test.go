package main

import (
	"strings"
	"testing"
)

func fe(path string, size int64) FileEntry {
	return FileEntry{Type: "file", Path: path, Size: size}
}

func groupsByTag(t *testing.T, groups []QuantGroup) map[string]QuantGroup {
	t.Helper()
	byTag := map[string]QuantGroup{}
	for _, g := range groups {
		if _, dup := byTag[g.Tag]; dup {
			t.Fatalf("重复的分组标签: %q", g.Tag)
		}
		byTag[g.Tag] = g
	}
	return byTag
}

// TestGroupByQuantizationFolderLayout 复现 README BUG 1:
// "文件夹即量化"布局下, 根目录辅助文件 (mtp-* / mmproj-*) 不得混入同名量化
// 分组, 也不得凭空制造量化分组; 它们应被剥离到单独的"其他文件"分组。
func TestGroupByQuantizationFolderLayout(t *testing.T) {
	// 模拟 SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF 的仓库布局
	files := []FileEntry{
		fe("Q2_0/model-00001-of-00002.gguf", 35<<30),
		fe("Q2_0/model-00002-of-00002.gguf", 27<<30),
		fe("Q8_0/model-00001-of-00001.gguf", 10<<30),
		fe("mtp-q2_0.gguf", 1<<30),                       // 本会混入 Q2_0 分组
		fe("mtp-Qwen3.8-Flash-Next-Q4_0.gguf", 2<<30),    // 本会凭空制造 Q4_0 分组
		fe("mtp-Qwen3.8-Flash-Next-Q8_0.gguf", 3<<30),    // 本会并入 Q8_0 分组
		fe("mmproj-Qwen3.8-Flash-Next-BF16.gguf", 1<<30), // 本会凭空制造 BF16 分组
		fe("README.md", 100),
	}

	groups := groupByQuantization(files)
	byTag := groupsByTag(t, groups)

	// 只应有 Q2_0、Q8_0 两个真实量化分组 + 一个"其他文件"分组
	if len(groups) != 3 {
		t.Fatalf("期望 3 个分组 (Q2_0, Q8_0, 其他文件), 实际 %d 个", len(groups))
	}
	if _, ok := byTag["Q4_0"]; ok {
		t.Error("凭空制造了 Q4_0 分组 (仓库中不存在 Q4_0/ 目录)")
	}
	if _, ok := byTag["BF16"]; ok {
		t.Error("凭空制造了 BF16 分组 (仓库中不存在 BF16/ 目录)")
	}

	// Q2_0 分组只含分片, 不混入根目录 mtp-q2_0.gguf
	q2, ok := byTag["Q2_0"]
	if !ok {
		t.Fatal("缺少 Q2_0 分组")
	}
	if len(q2.Files) != 2 {
		t.Errorf("Q2_0 分组应含 2 个分片文件, 实际 %d 个", len(q2.Files))
	}
	for _, f := range q2.Files {
		if !strings.HasPrefix(f.Path, "Q2_0/") {
			t.Errorf("Q2_0 分组混入了 Q2_0/ 目录之外的文件: %s", f.Path)
		}
	}

	// Q8_0 分组只含分片, 不混入 mtp-Qwen3.8-Flash-Next-Q8_0.gguf
	q8 := byTag["Q8_0"]
	if len(q8.Files) != 1 {
		t.Errorf("Q8_0 分组应含 1 个分片文件, 实际 %d 个", len(q8.Files))
	}

	// 根目录辅助文件 + README 归入"其他文件"分组 (仍可选择下载)
	other, ok := byTag[otherGroupTag]
	if !ok {
		t.Fatal("缺少\"其他文件\"分组")
	}
	if len(other.Files) != 5 {
		t.Errorf("\"其他文件\"分组应含 4 个辅助文件 + README 共 5 个, 实际 %d 个", len(other.Files))
	}

	// "其他文件"分组应排在量化分组之后
	if groups[len(groups)-1].Tag != otherGroupTag {
		t.Error("\"其他文件\"分组应排在最后")
	}

	// 量化摘要只含真实存在的量化目录, 不含 mtp/mmproj 文件名里的标签
	tags := quantTagsOf(files)
	if got := strings.Join(tags, ","); got != "Q2_0,Q8_0" {
		t.Errorf("quantTagsOf = %q, 期望 \"Q2_0,Q8_0\"", got)
	}

	// -quant 过滤: Q2_0 分组匹配 (含大小写/子串形式), "其他文件"分组不匹配任何量化条件
	if !groupMatchesQuant(q2, "Q2_0") || !groupMatchesQuant(q2, "q2") || !groupMatchesQuant(q2, "Q2") {
		t.Error("Q2_0 分组应匹配 -quant Q2_0/q2/Q2")
	}
	if groupMatchesQuant(other, "Q2_0") || groupMatchesQuant(other, "BF16") || groupMatchesQuant(other, "Q8_0") {
		t.Error("\"其他文件\"分组不应匹配任何量化过滤条件")
	}

	// 模拟 selectFiles 的 -quant Q2_0 选文件逻辑: 只应选中 Q2_0/ 下 2 个分片
	var selected []FileEntry
	for _, g := range groups {
		if groupMatchesQuant(g, "Q2_0") {
			selected = append(selected, g.Files...)
		}
	}
	if len(selected) != 2 {
		t.Fatalf("-quant Q2_0 应选中 2 个文件, 实际 %d 个", len(selected))
	}
	for _, f := range selected {
		if !strings.HasPrefix(f.Path, "Q2_0/") {
			t.Errorf("-quant Q2_0 选中了 Q2_0/ 之外的文件: %s", f.Path)
		}
	}
}

// TestGroupByQuantizationFlatLayout 确保平铺仓库 (文件直接在根目录, 文件名含量化标签)
// 的分组行为不受本次修复影响。
func TestGroupByQuantizationFlatLayout(t *testing.T) {
	files := []FileEntry{
		fe("qwen2.5-0.5b-instruct-q2_k.gguf", 1<<30),
		fe("qwen2.5-0.5b-instruct-q4_k_m.gguf", 2<<30),
		fe("README.md", 100),
	}

	groups := groupByQuantization(files)
	byTag := groupsByTag(t, groups)

	if len(groups) != 3 {
		t.Fatalf("期望 3 个分组 (Q2_K, Q4_K_M, 未识别), 实际 %d 个", len(groups))
	}
	if len(byTag["Q2_K"].Files) != 1 || len(byTag["Q4_K_M"].Files) != 1 {
		t.Error("平铺布局量化分组文件数不正确")
	}
	if _, ok := byTag[otherGroupTag]; ok {
		t.Error("平铺布局不应出现\"其他文件\"分组")
	}

	tags := quantTagsOf(files)
	if got := strings.Join(tags, ","); got != "Q2_K,Q4_K_M" {
		t.Errorf("quantTagsOf = %q, 期望 \"Q2_K,Q4_K_M\"", got)
	}

	// -quant Q4 子串匹配 Q4_K_M 分组 (平铺布局原有行为)
	if !groupMatchesQuant(byTag["Q4_K_M"], "Q4") {
		t.Error("Q4_K_M 分组应匹配 -quant Q4")
	}
}

// TestFilterHitsByQuant 验证仓库级 -quant 过滤: 只保留量化摘要中含匹配标签的仓库。
// 匹配语义与 groupMatchesQuant 一致 (不区分大小写, 子串匹配)。
func TestFilterHitsByQuant(t *testing.T) {
	hits := []ModelHit{
		{ID: "ggml-org/Qwen3.8-Flash-Next-GGUF"},
		{ID: "unsloth/Qwen3.8-Flash-Next-GGUF"},
		{ID: "someone/no-quant-repo"},
	}
	summaries := map[string][]string{
		"ggml-org/Qwen3.8-Flash-Next-GGUF": {"Q2_K", "IQ4_NL", "Q4_0", "Q8_0", "BF16"},
		"unsloth/Qwen3.8-Flash-Next-GGUF":  {"IQ2_XS", "Q2_0", "IQ4_XS"},
		// someone/no-quant-repo: 摘要为空 (获取失败或无量化文件), 过滤时不应保留
	}

	ids := func(hs []ModelHit) string {
		parts := make([]string, len(hs))
		for i, h := range hs {
			parts[i] = h.ID
		}
		return strings.Join(parts, ",")
	}

	// -quant Q2: Q2_K/Q2_0/IQ2_XS 均匹配 (子串), 两个仓库都保留; 无量化仓库被排除
	if got, want := ids(filterHitsByQuant(hits, summaries, "Q2")),
		"ggml-org/Qwen3.8-Flash-Next-GGUF,unsloth/Qwen3.8-Flash-Next-GGUF"; got != want {
		t.Errorf("-quant Q2 过滤结果 = %q, 期望 %q", got, want)
	}

	// -quant Q4: Q4_0/IQ4_NL/IQ4_XS 匹配; BF16/Q8_0 不影响
	if got, want := ids(filterHitsByQuant(hits, summaries, "Q4")),
		"ggml-org/Qwen3.8-Flash-Next-GGUF,unsloth/Qwen3.8-Flash-Next-GGUF"; got != want {
		t.Errorf("-quant Q4 过滤结果 = %q, 期望 %q", got, want)
	}

	// 大小写不敏感
	if got := len(filterHitsByQuant(hits, summaries, "q2_k")); got != 1 {
		t.Errorf("-quant q2_k 应只匹配 ggml-org (Q2_K), got %d 个", got)
	}

	// -quant Q9: 无匹配 → 空
	if got := len(filterHitsByQuant(hits, summaries, "Q9")); got != 0 {
		t.Errorf("-quant Q9 无匹配应为空, got %d 个", got)
	}

	// quant 为空: 原样返回全部候选
	if got := len(filterHitsByQuant(hits, summaries, "")); got != len(hits) {
		t.Errorf("quant 为空应原样返回 %d 个候选, got %d 个", len(hits), got)
	}
}

// TestQuantDirTagOf 验证路径目录分量的量化标签识别。
func TestQuantDirTagOf(t *testing.T) {
	cases := []struct {
		path string
		want string
	}{
		{"Q4_K_M/model.gguf", "Q4_K_M"},
		{"Q2_0/sub/model.gguf", "Q2_0"},    // 嵌套目录: 取含量化标签的分量
		{"UD/Q4_K_M/model.gguf", "Q4_K_M"}, // 多层目录: 由内向外
		{"mtp-q2_0.gguf", ""},              // 根目录文件: 无目录分量
		{"mmproj-model-BF16.gguf", ""},     // 同上
		{"README.md", ""},                  // 同上
	}
	for _, c := range cases {
		if got := quantDirTagOf(c.path); got != c.want {
			t.Errorf("quantDirTagOf(%q) = %q, 期望 %q", c.path, got, c.want)
		}
	}
}

// TestIsFolderQuantLayout 验证布局检测。
func TestIsFolderQuantLayout(t *testing.T) {
	folder := []FileEntry{fe("Q2_0/a.gguf", 1), fe("mtp-q2_0.gguf", 1)}
	flat := []FileEntry{fe("model-q4_k_m.gguf", 1), fe("README.md", 1)}
	if !isFolderQuantLayout(folder) {
		t.Error("含 Q2_0/ 目录的仓库应识别为文件夹即量化布局")
	}
	if isFolderQuantLayout(flat) {
		t.Error("平铺仓库不应识别为文件夹即量化布局")
	}
}
