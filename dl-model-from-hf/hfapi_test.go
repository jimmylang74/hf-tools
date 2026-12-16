package main

import (
	"fmt"
	"testing"
)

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
