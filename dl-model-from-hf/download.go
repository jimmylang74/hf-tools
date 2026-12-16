package main

import (
	"fmt"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// downloadAll 使用 aria2c 多线程下载所有选中的文件。
func downloadAll(c *hfClient, files []FileEntry, outDir string) error {
	checkAria2()

	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return fmt.Errorf("创建目录 %s 失败: %v", outDir, err)
	}

	// 生成 aria2c 输入文件: 每行一个 URL, 紧跟 out= 指定保存文件名
	inputFile, err := os.CreateTemp("", "dl-model-from-hf-*.txt")
	if err != nil {
		return err
	}
	defer os.Remove(inputFile.Name())

	ref := "main" // 仓库默认分支; 若仓库使用其他分支名, 可改用 -endpoint 指向镜像或后续扩展
	for _, f := range files {
		fileURL := resolveURL(c.endpoint, f.Repo, ref, f.Path)
		name := safeOutName(f.Path)
		fmt.Fprintf(inputFile, "%s\n  out=%s\n", fileURL, name)
	}
	inputFile.Close()

	args := []string{
		"-i", inputFile.Name(),
		"--dir=" + outDir,
		"-x", "16", // 每个服务器最大连接数
		"-s", "16", // 分片数
		"-k", "1M", // 分片大小
		"-j", "3", // 同时下载的文件数
		"--continue=true", // 断点续传
		"--auto-file-renaming=false",
		"--allow-overwrite=true",
		"--max-tries=5",
		"--retry-wait=5",
		"--connect-timeout=30",
		"--timeout=60",
		"--summary-interval=5",
		"--console-log-level=warn",
	}
	if c.token != "" {
		args = append(args, "--header=Authorization: Bearer "+c.token)
	}

	fmt.Printf("\n开始下载 %d 个文件到 %s ...\n\n", len(files), outDir)
	cmd := exec.Command("aria2c", args...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("aria2c 执行失败: %v", err)
	}
	return nil
}

// resolveURL 构造文件下载链接: https://huggingface.co/<repo>/resolve/<ref>/<path>
func resolveURL(endpoint, repo, ref, path string) string {
	segs := strings.Split(strings.TrimPrefix(path, "/"), "/")
	for i, s := range segs {
		segs[i] = url.PathEscape(s)
	}
	return fmt.Sprintf("%s/%s/resolve/%s/%s?download=true",
		endpoint, repo, ref, strings.Join(segs, "/"))
}

// safeOutName 把仓库内路径转换为本地文件名 (保留子目录结构)。
func safeOutName(path string) string {
	p := strings.TrimPrefix(path, "/")
	p = filepath.Clean(p)
	return p
}
