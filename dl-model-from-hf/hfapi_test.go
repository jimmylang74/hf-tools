package main

import (
	"fmt"
	"testing"
)

// TestSortHitsByOrg 验证官方/知名组织仓库置顶, 同档内保持下载量顺序。
// 复现 BUG 2 场景: ggml-org 下载量远低于衍生仓库, 排序后必须排到最前。
func TestSortHitsByOrg(t *testing.T) {
	hits := []ModelHit{
		{ID: "someone/Qwen3.8-Flash-Next-GGUF", Downloads: 900},
		{ID: "ggml-org/Qwen3.8-Flash-Next-GGUF", Downloads: 70},
		{ID: "other/Qwen3.8-Flash-Next-GGUF", Downloads: 800},
		{ID: "bartowski/Qwen3.8-Flash-Next-GGUF", Downloads: 113},
		{ID: "Qwen/Qwen3.8-Flash-Next", Downloads: 382},
		{ID: "zzz/Qwen3.8-Flash-Next-GGUF", Downloads: 50},
	}
	sortHitsByOrg(hits)

	got := make([]string, len(hits))
	for i, h := range hits {
		got[i] = h.ID
	}
	want := []string{
		"ggml-org/Qwen3.8-Flash-Next-GGUF",  // ★官方 (llama.cpp) rank 0
		"Qwen/Qwen3.8-Flash-Next",           // ★官方 (模型作者) rank 1
		"bartowski/Qwen3.8-Flash-Next-GGUF", // ★知名量化
		"someone/Qwen3.8-Flash-Next-GGUF",   // 未知组织: 保持下载量顺序
		"other/Qwen3.8-Flash-Next-GGUF",
		"zzz/Qwen3.8-Flash-Next-GGUF",
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("位置 %d: got %q, 期望 %q", i, got[i], want[i])
		}
	}
}

// TestOrgBadgeOf 验证组织标记与 repoLabel。
func TestOrgBadgeOf(t *testing.T) {
	cases := []struct {
		id    string
		badge string
	}{
		{"ggml-org/Qwen3.8-Flash-Next-GGUF", "★官方"},
		{"Qwen/Qwen3.8-Flash-Next", "★官方"},
		{"unsloth/Qwen3.8-Flash-Next-GGUF", "★知名量化"},
		{"mradermacher/Qwen3.8-Flash-Next-Uncensored-i1-GGUF", "★知名量化"},
		{"QWEN/Qwen3.8-Flash-Next", "★官方"}, // 组织名大小写不敏感
		{"someone/random-repo", ""},
		{"no-slash-repo-id", ""},
	}
	for _, c := range cases {
		if got := orgBadgeOf(c.id); got != c.badge {
			t.Errorf("orgBadgeOf(%q) = %q, 期望 %q", c.id, got, c.badge)
		}
	}

	if got, want := repoLabel("ggml-org/x-GGUF"), "ggml-org/x-GGUF ★官方"; got != want {
		t.Errorf("repoLabel = %q, 期望 %q", got, want)
	}
	if got, want := repoLabel("someone/x"), "someone/x"; got != want {
		t.Errorf("repoLabel 未知组织应原样返回, got %q, 期望 %q", got, want)
	}
}

// TestListFilesRecursive 验证递归列出子目录内文件 (真实 API)。
func TestListFilesRecursive(t *testing.T) {
	c := newHFClient("https://huggingface.co", "")
	files, err := c.listFiles("SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF")
	if err != nil {
		t.Fatalf("listFiles: %v", err)
	}
	byTag := groupByQuantization(files)
	for _, g := range byTag {
		fmt.Printf("tag=%q files=%d\n", g.Tag, len(g.Files))
		for _, f := range g.Files {
			fmt.Printf("  %s (%d bytes) repo=%s\n", f.Path, f.Size, f.Repo)
		}
	}
	if len(files) < 10 {
		t.Fatalf("expected recursive listing to find nested files, got %d", len(files))
	}
}

// TestListFilesFlat 验证平铺仓库仍正常。
func TestListFilesFlat(t *testing.T) {
	c := newHFClient("https://huggingface.co", "")
	files, err := c.listFiles("Qwen/Qwen2.5-0.5B-Instruct-GGUF")
	if err != nil {
		t.Fatalf("listFiles: %v", err)
	}
	if len(files) == 0 {
		t.Fatal("expected files")
	}
	fmt.Printf("flat repo files=%d\n", len(files))
}
