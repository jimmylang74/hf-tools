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

// TestModelSizeOf 验证从仓库名解析模型参数规模。
func TestModelSizeOf(t *testing.T) {
	cases := []struct {
		id   string
		want string
	}{
		{"ggml-org/Qwen3-8B-GGUF", "8B"},
		{"Qwen/Qwen2.5-0.5B-Instruct-GGUF", "0.5B"},
		{"unsloth/Qwen3-30B-A3B-GGUF", "30B"}, // MoE 取总参数, 不误匹配激活参数后缀
		{"bartowski/Llama-3.1-8B-GGUF", "8B"}, // 不误匹配版本号
		{"Qwen/Qwen3-235B-A22B", "235B"},
		{"TheBloke/llama-2-7b-chat-GGUF", "7B"}, // 大小写不敏感
		{"microsoft/Phi-4-mini-instruct", ""},   // 无规模信息, 不误匹配版本号
		{"Hunyuan-A13B-Instruct", ""},           // A 前缀为激活参数, 非总规模
		{"someone/random-repo", ""},
	}
	for _, c := range cases {
		if got := modelSizeOf(c.id); got != c.want {
			t.Errorf("modelSizeOf(%q) = %q, 期望 %q", c.id, got, c.want)
		}
	}
}

// TestModelTypeOf 验证 MoE/稠密 类型判断。
func TestModelTypeOf(t *testing.T) {
	cases := []struct {
		id   string
		want string
	}{
		{"unsloth/Qwen3-30B-A3B-GGUF", "MoE"}, // 激活参数记法
		{"ggml-org/Qwen3-235B-A22B-GGUF", "MoE"},
		{"Qwen/Qwen1.5-MoE-A2.7B", "MoE"},                    // 字面 MoE + 激活参数
		{"bartowski/Mixtral-8x7B-Instruct-v0.1-GGUF", "MoE"}, // 专家记法
		{"unsloth/Llama-4-Scout-17B-16E-GGUF", "MoE"},        // 专家数记法
		{"ggml-org/Qwen3-8B-GGUF", "稠密"},
		{"Qwen/Qwen2.5-0.5B-Instruct-GGUF", "稠密"},
		{"microsoft/Phi-4-mini-instruct", ""}, // 规模未知 → 类型未知
		{"someone/random-repo", ""},
	}
	for _, c := range cases {
		if got := modelTypeOf(c.id); got != c.want {
			t.Errorf("modelTypeOf(%q) = %q, 期望 %q", c.id, got, c.want)
		}
	}
}

// TestParamSizeOf 验证模型规模优先取 API safetensors 元数据, 缺失时回退仓库名解析。
func TestParamSizeOf(t *testing.T) {
	// safetensors 仓库: API 元数据优先 (总参数量)
	h := ModelHit{ID: "Qwen/Qwen3-8B", Safetensors: &SafetensorsInfo{Total: 8190735360}}
	if got, want := paramSizeOf(h), "8.19B"; got != want {
		t.Errorf("paramSizeOf = %q, 期望 %q", got, want)
	}
	// MoE 模型: total 为总参数而非激活参数
	h = ModelHit{ID: "Qwen/Qwen3-30B-A3B", Safetensors: &SafetensorsInfo{Total: 30532122624}}
	if got, want := paramSizeOf(h), "30.53B"; got != want {
		t.Errorf("paramSizeOf = %q, 期望 %q", got, want)
	}
	// GGUF 仓库: 无 safetensors → 回退仓库名解析
	h = ModelHit{ID: "ggml-org/Qwen3-8B-GGUF"}
	if got, want := paramSizeOf(h), "8B"; got != want {
		t.Errorf("paramSizeOf = %q, 期望 %q", got, want)
	}
	// 均无法识别 → 空串
	h = ModelHit{ID: "someone/random-repo"}
	if got := paramSizeOf(h); got != "" {
		t.Errorf("paramSizeOf = %q, 期望空串", got)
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
