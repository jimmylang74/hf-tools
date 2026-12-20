package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"time"
)

// sha256File 计算文件的 SHA256, 大文件在终端上显示进度。
func sha256File(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()

	fi, err := f.Stat()
	if err != nil {
		return "", err
	}
	showProgress := isTerminal(os.Stderr) && fi.Size() > 64<<20

	h := sha256.New()
	buf := make([]byte, 1<<20)
	var total int64
	lastPrint := time.Time{}

	for {
		n, rerr := f.Read(buf)
		if n > 0 {
			h.Write(buf[:n])
			total += int64(n)
			if showProgress && time.Since(lastPrint) > 200*time.Millisecond {
				lastPrint = time.Now()
				pct := float64(total) / float64(fi.Size()) * 100
				fmt.Fprintf(os.Stderr, "\r计算 SHA256: %.1f%% (%s / %s)   ", pct, formatBytes(total), formatBytes(fi.Size()))
			}
		}
		if rerr != nil {
			if rerr == io.EOF {
				break
			}
			return "", rerr
		}
	}
	if showProgress {
		fmt.Fprint(os.Stderr, "\r\033[K")
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// isTerminal 粗略判断 fd 是否为终端。
func isTerminal(f *os.File) bool {
	fi, err := f.Stat()
	if err != nil {
		return false
	}
	return fi.Mode()&os.ModeCharDevice != 0
}
