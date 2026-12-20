package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// 已知校验值 (由 sha256sum / git hash-object 独立计算):
//   - "hello\n" 的 SHA256
//   - "hello\n" 的 git blob SHA1: sha1("blob 6\x00hello\n")
//   - 空内容的 git blob SHA1: sha1("blob 0\x00")
const (
	helloSHA256      = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"
	helloGitBlobSHA1 = "ce013625030ba8dba906f756967f9e9ca394464a"
	emptyGitBlobSHA1 = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
)

// TestChecksumOf 验证校验算法选择:
// LFS 文件用 SHA256 (lfs.oid), 普通文件用 git blob SHA1 (oid);
// LFS 文件缺少 lfs.oid 时不回退到顶层 oid (那是指针文件的 SHA1, 校验不了内容)。
func TestChecksumOf(t *testing.T) {
	// LFS 文件: SHA256 + lfs.oid
	lfs := FileEntry{Path: "model-Q4_K_M.gguf", OID: "aaaa1111"}
	lfs.LFS = &struct {
		Size int64  `json:"size"`
		OID  string `json:"oid"`
	}{Size: 100, OID: strings.Repeat("b", 64)}
	if algo, want := checksumOf(lfs); algo != algorithmSHA256 || want != strings.Repeat("b", 64) {
		t.Errorf("LFS 文件应使用 SHA256 + lfs.oid, got (%q, %q)", algo, want)
	}

	// 普通文件: git blob SHA1 + oid
	plain := FileEntry{Path: "README.md", OID: strings.Repeat("c", 40)}
	if algo, want := checksumOf(plain); algo != algorithmGitSHA1 || want != strings.Repeat("c", 40) {
		t.Errorf("普通文件应使用 git-blob-SHA1 + oid, got (%q, %q)", algo, want)
	}

	// LFS 文件缺少 lfs.oid: 无法校验, 不回退到指针文件的 SHA1
	lfsNoOID := FileEntry{Path: "x.gguf", OID: strings.Repeat("a", 40)}
	lfsNoOID.LFS = &struct {
		Size int64  `json:"size"`
		OID  string `json:"oid"`
	}{Size: 100}
	if algo, want := checksumOf(lfsNoOID); algo != "" || want != "" {
		t.Errorf("LFS 文件缺少 lfs.oid 应跳过校验, got (%q, %q)", algo, want)
	}

	// 无任何校验值: 跳过
	if algo, want := checksumOf(FileEntry{Path: "x"}); algo != "" || want != "" {
		t.Errorf("无校验值应跳过, got (%q, %q)", algo, want)
	}
}

// TestFileEntryChecksumJSON 验证 tree API 真实返回结构能正确解析出校验字段
// (样例取自 ggml-org/gpt-oss-20b-GGUF 的 /api/models/.../tree/main 响应)。
func TestFileEntryChecksumJSON(t *testing.T) {
	const sample = `[
	  {"type":"file","oid":"6ae0455ad6b61fa54e436a2d24c953186831e66d","size":1767,"path":".gitattributes"},
	  {"type":"file","oid":"10c32c8b6f1777161b1088bf28dd383d8212be59","size":1722588800,
	   "lfs":{"oid":"b82e890aa1a5bc6270ea39434e8995e9039b2d706aed4e6a9346e5cc60ab65aa",
	          "size":1722588800,"pointerSize":135},
	   "path":"eagle3-gpt-oss-20b-BF16.gguf"}
	]`
	var files []FileEntry
	if err := json.Unmarshal([]byte(sample), &files); err != nil {
		t.Fatalf("解析失败: %v", err)
	}
	if len(files) != 2 {
		t.Fatalf("期望 2 个文件, 实际 %d", len(files))
	}
	// 普通文件: oid 解析为 blob SHA1
	if files[0].OID != "6ae0455ad6b61fa54e436a2d24c953186831e66d" {
		t.Errorf("普通文件 oid 解析错误: %q", files[0].OID)
	}
	if algo, _ := checksumOf(files[0]); algo != algorithmGitSHA1 {
		t.Errorf("普通文件校验算法应为 git-blob-SHA1, got %q", algo)
	}
	// LFS 文件: lfs.oid 解析为 SHA256
	if files[1].LFS == nil || files[1].LFS.OID != "b82e890aa1a5bc6270ea39434e8995e9039b2d706aed4e6a9346e5cc60ab65aa" {
		t.Errorf("LFS 文件 lfs.oid 解析错误: %+v", files[1].LFS)
	}
	if algo, _ := checksumOf(files[1]); algo != algorithmSHA256 {
		t.Errorf("LFS 文件校验算法应为 SHA256, got %q", algo)
	}
}

func TestSHA256File(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "hello.txt")
	if err := os.WriteFile(p, []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := sha256File(p)
	if err != nil {
		t.Fatal(err)
	}
	if got != helloSHA256 {
		t.Errorf("sha256File = %q, 期望 %q", got, helloSHA256)
	}
	// 文件不存在应报错
	if _, err := sha256File(filepath.Join(dir, "missing")); err == nil {
		t.Error("缺失文件应返回错误")
	}
}

func TestGitBlobSHA1File(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "hello.txt")
	if err := os.WriteFile(p, []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := gitBlobSHA1File(p, 6)
	if err != nil {
		t.Fatal(err)
	}
	if got != helloGitBlobSHA1 {
		t.Errorf("gitBlobSHA1File = %q, 期望 %q", got, helloGitBlobSHA1)
	}

	// 空文件: sha1("blob 0\x00")
	ep := filepath.Join(dir, "empty")
	if err := os.WriteFile(ep, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	got, err = gitBlobSHA1File(ep, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got != emptyGitBlobSHA1 {
		t.Errorf("空文件 gitBlobSHA1File = %q, 期望 %q", got, emptyGitBlobSHA1)
	}
}

// lfsEntry 构造带 SHA256 校验值的 LFS 文件条目。
func lfsEntry(path string, size int64, sha256 string) FileEntry {
	f := FileEntry{Type: "file", Path: path, Size: size, OID: strings.Repeat("a", 40)}
	f.LFS = &struct {
		Size int64  `json:"size"`
		OID  string `json:"oid"`
	}{Size: size, OID: sha256}
	return f
}

// plainEntry 构造带 git blob SHA1 校验值的普通文件条目。
func plainEntry(path string, size int64, blobSHA1 string) FileEntry {
	return FileEntry{Type: "file", Path: path, Size: size, OID: blobSHA1}
}

// TestVerifyAllPass 验证校验值一致时通过 (含子目录文件、LFS 与普通文件混合)。
func TestVerifyAllPass(t *testing.T) {
	dir := t.TempDir()

	content := []byte("hello\n")
	if err := os.WriteFile(filepath.Join(dir, "model-Q4_K_M.gguf"), content, 0o644); err != nil {
		t.Fatal(err)
	}
	sub := filepath.Join(dir, "Q8_0")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sub, "README.md"), content, 0o644); err != nil {
		t.Fatal(err)
	}

	files := []FileEntry{
		lfsEntry("model-Q4_K_M.gguf", int64(len(content)), helloSHA256),
		plainEntry("Q8_0/README.md", int64(len(content)), helloGitBlobSHA1),
	}
	if err := verifyAll(files, dir, ""); err != nil {
		t.Errorf("校验值一致时应通过, got: %v", err)
	}
}

// TestVerifyAllFail 验证各类不完整情况都能被检出:
// 内容被篡改 (SHA256 不一致)、文件缺失、大小不符、无校验值跳过。
func TestVerifyAllFail(t *testing.T) {
	dir := t.TempDir()

	content := []byte("hello\n")
	// 篡改: 实际内容校验值与登记的 helloSHA256 不一致
	if err := os.WriteFile(filepath.Join(dir, "corrupt.gguf"), []byte("world\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// 大小不符: 内容正确但登记 size 偏大
	if err := os.WriteFile(filepath.Join(dir, "short.gguf"), content, 0o644); err != nil {
		t.Fatal(err)
	}
	// missing.gguf 不创建 (文件缺失)

	files := []FileEntry{
		lfsEntry("corrupt.gguf", int64(len(content)), helloSHA256),
		lfsEntry("short.gguf", int64(len(content))+100, helloSHA256),
		lfsEntry("missing.gguf", int64(len(content)), helloSHA256),
	}
	err := verifyAll(files, dir, "./dl-model-from-hf -yes")
	if err == nil {
		t.Fatal("校验失败时应返回错误")
	}
	msg := err.Error()
	for _, name := range []string{"corrupt.gguf", "short.gguf", "missing.gguf"} {
		if !strings.Contains(msg, name) {
			t.Errorf("错误信息应包含失败文件 %q: %s", name, msg)
		}
	}
	// 不自动删除文件: 损坏文件仍保留在磁盘上, 由用户判断是否删除
	for _, name := range []string{"corrupt.gguf", "short.gguf"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			t.Errorf("不应自动删除文件: %s 被删除了", name)
		}
	}
	// 错误信息应给出删除命令与重新运行命令; 删除命令只列出实际存在的文件
	// (missing.gguf 本来就不存在, 无需删除)
	rmLine := ""
	for _, line := range strings.Split(msg, "\n") {
		if strings.Contains(line, "rm -f") {
			rmLine = line
		}
	}
	if !strings.Contains(rmLine, "corrupt.gguf") || !strings.Contains(rmLine, "short.gguf") {
		t.Errorf("删除命令应包含损坏文件: %q", rmLine)
	}
	if strings.Contains(rmLine, "missing.gguf") {
		t.Errorf("删除命令不应包含不存在的文件: %q", rmLine)
	}
	if !strings.Contains(msg, "./dl-model-from-hf -yes") {
		t.Errorf("错误信息应包含重新运行命令: %s", msg)
	}

	// 无校验值的文件: 跳过, 不算失败
	skipDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(skipDir, "x.bin"), content, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := verifyAll([]FileEntry{{Type: "file", Path: "x.bin", Size: int64(len(content))}}, skipDir, ""); err != nil {
		t.Errorf("无校验值应跳过而非失败, got: %v", err)
	}
}

// TestShellQuote 验证命令行引号: 安全字符原样返回, 特殊字符单引号包裹,
// 内部单引号按 shell 惯例转义。
func TestShellQuote(t *testing.T) {
	cases := []struct{ in, want string }{
		{"", "''"},
		{"/tmp/x/model-Q4_K_M.gguf", "/tmp/x/model-Q4_K_M.gguf"},
		{"has space.gguf", "'has space.gguf'"},
		{"it's.gguf", `'it'\''s.gguf'`},
		{"a;b.gguf", "'a;b.gguf'"},
	}
	for _, c := range cases {
		if got := shellQuote(c.in); got != c.want {
			t.Errorf("shellQuote(%q) = %q, 期望 %q", c.in, got, c.want)
		}
	}
}
