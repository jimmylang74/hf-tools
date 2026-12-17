package main

import "testing"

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
