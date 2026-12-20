package main

import (
	"strings"
	"testing"
)

// TestColoredRepoLabel 验证带色标记输出: ★官方 红色, ★知名量化 绿色;
// 未启用颜色 (管道/重定向场景) 时不应出现 ANSI 转义码。
func TestColoredRepoLabel(t *testing.T) {
	orig := colorEnabled
	defer func() { colorEnabled = orig }()

	colorEnabled = true
	cases := []struct {
		id   string
		want string
	}{
		{"ggml-org/x-GGUF", "ggml-org/x-GGUF " + ansiRed + "★官方" + ansiReset},
		{"Qwen/Qwen3-8B", "Qwen/Qwen3-8B " + ansiRed + "★官方" + ansiReset},
		{"unsloth/x-GGUF", "unsloth/x-GGUF " + ansiGreen + "★知名量化" + ansiReset},
		{"bartowski/x-GGUF", "bartowski/x-GGUF " + ansiGreen + "★知名量化" + ansiReset},
		{"someone/x", "someone/x"},
	}
	for _, c := range cases {
		if got := coloredRepoLabel(c.id); got != c.want {
			t.Errorf("coloredRepoLabel(%q) = %q, 期望 %q", c.id, got, c.want)
		}
	}

	// 颜色关闭时与 repoLabel 一致 (无转义码)。
	colorEnabled = false
	if got, want := coloredRepoLabel("ggml-org/x-GGUF"), repoLabel("ggml-org/x-GGUF"); got != want {
		t.Errorf("关闭颜色后 coloredRepoLabel 应与 repoLabel 一致, got %q, 期望 %q", got, want)
	}
}

// TestPadDisplay 验证按终端显示宽度填充: CJK 全角字符按 2 列计。
func TestPadDisplay(t *testing.T) {
	cases := []struct {
		in, want string
	}{
		{"MoE", "MoE "},
		{"稠密", "稠密"},
		{"-", "-   "},
		{"8B", "8B  "},
		{"Qwen3-8B", "Qwen3-8B"}, // 超过宽度, 原样返回
	}
	for _, c := range cases {
		if got := padDisplay(c.in, 4); got != c.want {
			t.Errorf("padDisplay(%q, 4) = %q, 期望 %q", c.in, got, c.want)
		}
	}
}

// TestParseFileSpec 验证 -file 参数解析: 内嵌仓库 (org/name/...) 的拆分、
// 相对路径原样保留、规范化与去重。
func TestParseFileSpec(t *testing.T) {
	cases := []struct {
		name  string
		spec  string
		rel   []string // 期望的相对路径列表
		repos []string // 期望的内嵌仓库列表 (去重, 按首次出现顺序)
	}{
		{
			name:  "完整路径: 仓库+根目录文件",
			spec:  "ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
			rel:   []string{"Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"},
			repos: []string{"ggml-org/Qwen4-35B-A3B-GGUF"},
		},
		{
			name:  "完整路径: 仓库+子目录文件",
			spec:  "org/name/Q4_K_M/model-00001.gguf",
			rel:   []string{"Q4_K_M/model-00001.gguf"},
			repos: []string{"org/name"},
		},
		{
			name:  "两段按相对路径处理 (目录/文件), 不视为仓库",
			spec:  "Q4_K_M/model-00001.gguf",
			rel:   []string{"Q4_K_M/model-00001.gguf"},
			repos: nil,
		},
		{
			name:  "单段根目录文件",
			spec:  "README.md",
			rel:   []string{"README.md"},
			repos: nil,
		},
		{
			name:  "混合: 内嵌仓库 + 相对路径条目",
			spec:  "ggml-org/x-GGUF/convert.log,README.md",
			rel:   []string{"convert.log", "README.md"},
			repos: []string{"ggml-org/x-GGUF"},
		},
		{
			name:  "同仓库重复出现只记一次",
			spec:  "org/name/a.gguf,org/name/b.gguf",
			rel:   []string{"a.gguf", "b.gguf"},
			repos: []string{"org/name"},
		},
		{
			name:  "规范化: 空白与前导 ./ /",
			spec:  " ./org/name/a.gguf , /README.md ",
			rel:   []string{"a.gguf", "README.md"},
			repos: []string{"org/name"},
		},
		{
			name:  "空条目过滤",
			spec:  " , , ",
			rel:   nil,
			repos: nil,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			rel, repos := parseFileSpec(c.spec)
			if len(rel) != len(c.rel) {
				t.Fatalf("相对路径 %v, 期望 %v", rel, c.rel)
			}
			for i := range rel {
				if rel[i] != c.rel[i] {
					t.Errorf("相对路径[%d] = %q, 期望 %q", i, rel[i], c.rel[i])
				}
			}
			if len(repos) != len(c.repos) {
				t.Fatalf("内嵌仓库 %v, 期望 %v", repos, c.repos)
			}
			for i := range repos {
				if repos[i] != c.repos[i] {
					t.Errorf("内嵌仓库[%d] = %q, 期望 %q", i, repos[i], c.repos[i])
				}
			}
		})
	}

	// 多个不同仓库: 按首次出现顺序全部返回 (main 据此报错)
	_, repos := parseFileSpec("org1/name1/a.gguf,org2/name2/b.gguf")
	if len(repos) != 2 || repos[0] != "org1/name1" || repos[1] != "org2/name2" {
		t.Errorf("多仓库应全部返回, got %v", repos)
	}
}

// TestMatchFilesByPath 验证 -file 路径匹配: 精确路径、逗号分隔多文件、
// 路径规范化、基名唯一/歧义命中、无匹配候选提示、重复路径去重。
func TestMatchFilesByPath(t *testing.T) {
	files := []FileEntry{
		{Type: "file", Path: "Q4_K_M/model-00001-of-00002.gguf", Size: 100},
		{Type: "file", Path: "Q4_K_M/model-00002-of-00002.gguf", Size: 100},
		{Type: "file", Path: "Q8_0/model-00001-of-00002.gguf", Size: 100}, // 与 Q4_K_M 首个分片同名
		{Type: "file", Path: "README.md", Size: 10},
	}
	paths := func(fs []FileEntry) []string {
		got := make([]string, len(fs))
		for i, f := range fs {
			got[i] = f.Path
		}
		return got
	}
	eq := func(got, want []string) bool {
		if len(got) != len(want) {
			return false
		}
		for i := range got {
			if got[i] != want[i] {
				return false
			}
		}
		return true
	}

	// 精确路径匹配
	got, err := matchFilesByPath(files, "Q4_K_M/model-00001-of-00002.gguf")
	if err != nil || !eq(paths(got), []string{"Q4_K_M/model-00001-of-00002.gguf"}) {
		t.Errorf("精确路径匹配失败: got %v, err %v", paths(got), err)
	}

	// 忽略首尾空白、"./" 前缀与前导 "/"
	got, err = matchFilesByPath(files, "/Q4_K_M/model-00002-of-00002.gguf")
	if err != nil || !eq(paths(got), []string{"Q4_K_M/model-00002-of-00002.gguf"}) {
		t.Errorf("前导 / 应被忽略: got %v, err %v", paths(got), err)
	}
	got, err = matchFilesByPath(files, " ./Q4_K_M/model-00002-of-00002.gguf ")
	if err != nil || !eq(paths(got), []string{"Q4_K_M/model-00002-of-00002.gguf"}) {
		t.Errorf("空白与 ./ 前缀应被忽略: got %v, err %v", paths(got), err)
	}

	// 逗号分隔多文件 (按请求顺序)
	got, err = matchFilesByPath(files, "README.md,Q4_K_M/model-00001-of-00002.gguf")
	if err != nil || !eq(paths(got), []string{"README.md", "Q4_K_M/model-00001-of-00002.gguf"}) {
		t.Errorf("多文件匹配失败: got %v, err %v", paths(got), err)
	}

	// 重复路径去重
	got, err = matchFilesByPath(files, "README.md, README.md")
	if err != nil || !eq(paths(got), []string{"README.md"}) {
		t.Errorf("重复路径应去重: got %v, err %v", paths(got), err)
	}

	// 基名唯一命中 (不区分大小写)
	got, err = matchFilesByPath(files, "readme.md")
	if err != nil || !eq(paths(got), []string{"README.md"}) {
		t.Errorf("基名唯一命中失败: got %v, err %v", paths(got), err)
	}

	// 基名歧义 (多个目录同名分片): 报错并列出全部候选
	_, err = matchFilesByPath(files, "model-00001-of-00002.gguf")
	if err == nil {
		t.Fatal("基名歧义应报错")
	}
	for _, want := range []string{"Q4_K_M/model-00001-of-00002.gguf", "Q8_0/model-00001-of-00002.gguf"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("歧义报错应包含候选 %q: %v", want, err)
		}
	}

	// 无精确匹配但有子串候选: 报错并列出相似文件
	_, err = matchFilesByPath(files, "model-00001")
	if err == nil {
		t.Fatal("无匹配应报错")
	}
	if !strings.Contains(err.Error(), "Q4_K_M/model-00001-of-00002.gguf") {
		t.Errorf("报错应包含子串候选: %v", err)
	}

	// 完全无候选: 报错并列出仓库文件列表
	_, err = matchFilesByPath(files, "no-such-file.bin")
	if err == nil {
		t.Fatal("无匹配应报错")
	}
	if !strings.Contains(err.Error(), "README.md") {
		t.Errorf("报错应列出仓库文件: %v", err)
	}

	// 空 spec / 只有逗号: 报错
	if _, err = matchFilesByPath(files, ""); err == nil {
		t.Error("空 spec 应报错")
	}
	if _, err = matchFilesByPath(files, " , , "); err == nil {
		t.Error("只有逗号的 spec 应报错")
	}
}
