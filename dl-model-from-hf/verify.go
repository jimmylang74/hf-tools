package main

import (
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

// 校验算法名称 (用于输出展示)。
const (
	algorithmSHA256  = "SHA256"
	algorithmGitSHA1 = "git-blob-SHA1"
)

// checksumOf 返回服务器为文件提供的校验算法与期望值:
//   - LFS 文件: SHA256, 期望值为 lfs.oid (实际文件内容的 SHA256);
//   - 普通文件 (git 直接存储): SHA1, 期望值为 oid
//     (git blob 哈希: sha1("blob <size>\0" + 内容));
//   - 服务器未提供校验值时返回 ("", "")。
//
// 注意: LFS 文件的顶层 oid 是 LFS 指针文件的 SHA1, 不能用于校验实际内容,
// 因此 LFS 文件缺少 lfs.oid 时视为无法校验, 不回退到顶层 oid。
func checksumOf(f FileEntry) (algo, want string) {
	if f.LFS != nil {
		if f.LFS.OID != "" {
			return algorithmSHA256, f.LFS.OID
		}
		return "", ""
	}
	if f.OID != "" {
		return algorithmGitSHA1, f.OID
	}
	return "", ""
}

// verifyAll 下载完成后逐个校验文件完整性: 计算本地文件的校验值,
// 与服务器 (tree API) 提供的值比对, 见 checksumOf。
// 每个文件打印一行结果; 全部通过返回 nil。
// 有失败时: 不自动删除文件 (模型文件可能有几十 GB, 是否删除由用户判断),
// 返回的汇总错误中包含失败文件列表、删除命令与重新运行命令
// (rerunCmd 由调用方按当前参数重建), 调用方只需将错误报出。
func verifyAll(files []FileEntry, outDir, rerunCmd string) error {
	fmt.Printf("\n开始校验 %d 个文件的完整性...\n", len(files))

	var failed []string
	for i, f := range files {
		algo, want := checksumOf(f)
		local := filepath.Join(outDir, safeOutName(f.Path))

		if algo == "" {
			fmt.Printf("  [%d/%d] %s ... 跳过 (服务器未提供校验值)\n", i+1, len(files), f.Path)
			continue
		}

		st, err := os.Stat(local)
		if err != nil {
			fmt.Printf("  [%d/%d] %s ... 失败 (文件缺失: %v)\n", i+1, len(files), f.Path, err)
			failed = append(failed, f.Path)
			continue
		}
		// 大小不符必然不完整, 直接判失败, 无需再哈希
		if st.Size() != f.Size {
			fmt.Printf("  [%d/%d] %s ... 失败 (大小不符: 期望 %d, 实际 %d)\n",
				i+1, len(files), f.Path, f.Size, st.Size())
			failed = append(failed, f.Path)
			continue
		}

		var got string
		switch algo {
		case algorithmSHA256:
			got, err = sha256File(local)
		default:
			got, err = gitBlobSHA1File(local, f.Size)
		}
		if err != nil {
			fmt.Printf("  [%d/%d] %s ... 失败 (读取失败: %v)\n", i+1, len(files), f.Path, err)
			failed = append(failed, f.Path)
			continue
		}
		if !strings.EqualFold(got, want) {
			fmt.Printf("  [%d/%d] %s ... 失败 (%s 不一致: 期望 %s, 实际 %s)\n",
				i+1, len(files), f.Path, algo, want, got)
			failed = append(failed, f.Path)
			continue
		}
		fmt.Printf("  [%d/%d] %s ... 通过 (%s, %s)\n", i+1, len(files), f.Path, algo, fmtSize(f.Size))
	}

	if len(failed) > 0 {
		// 不自动删除文件: 模型文件可能有几十 GB, 贸然删除代价大, 由用户
		// 自行判断; 只给出删除命令 (仅列出实际存在的文件) 与重新运行命令。
		var targets []string
		for _, rel := range failed {
			local := absPath(filepath.Join(outDir, safeOutName(rel)))
			if _, err := os.Stat(local); err == nil {
				targets = append(targets, local)
			}
		}

		var msg strings.Builder
		fmt.Fprintf(&msg, "%d 个文件完整性校验失败: %s", len(failed), strings.Join(failed, ", "))
		if len(targets) > 0 {
			fmt.Fprintf(&msg, "\n删除命令 (请确认后执行): %s", rmCommandOf(targets))
		}
		if rerunCmd != "" {
			fmt.Fprintf(&msg, "\n删除后重新运行以断点续传重新下载: %s", rerunCmd)
		}
		return errors.New(msg.String())
	}
	fmt.Println("全部文件完整性校验通过。")
	return nil
}

// rmCommandOf 生成删除文件的完整命令行: rm -f <绝对路径...>, 含特殊字符时加引号。
func rmCommandOf(paths []string) string {
	quoted := make([]string, len(paths))
	for i, p := range paths {
		quoted[i] = shellQuote(p)
	}
	return "rm -f " + strings.Join(quoted, " ")
}

// shellQuote 给 shell 命令行的单个参数加引号: 仅含安全字符 (字母/数字与
// ._/=-:+,@% 等) 时原样返回, 否则整体用单引号包裹, 其中出现的单引号
// 按 shell 惯例转义。
func shellQuote(s string) string {
	if s == "" {
		return "''"
	}
	safe := true
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') ||
			strings.ContainsRune("._/-=:+,@%", r) {
			continue
		}
		safe = false
		break
	}
	if safe {
		return s
	}
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

// sha256File 流式计算文件内容的 SHA256, 返回小写十六进制。
func sha256File(path string) (string, error) {
	fh, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer fh.Close()
	h := sha256.New()
	if _, err := io.Copy(h, fh); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// gitBlobSHA1File 流式计算 git blob 对象的 SHA1:
// sha1("blob <size>\0" + 内容), 与 tree API 普通文件的 oid 对应。
// size 必须使用服务器记录的大小 (构造 blob 头部), 而非本地文件大小。
func gitBlobSHA1File(path string, size int64) (string, error) {
	fh, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer fh.Close()
	h := sha1.New()
	if _, err := fmt.Fprintf(h, "blob %d\x00", size); err != nil {
		return "", err
	}
	if _, err := io.Copy(h, fh); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
