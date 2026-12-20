package main

import (
	"strings"
	"testing"
)

// TestRerunCommand 验证重新运行命令的重建: 保留关键参数, -token 不回显。
func TestRerunCommand(t *testing.T) {
	// 备份并恢复全局 flag 值, 避免影响其他测试
	savedModel, savedRepo, savedQuant, savedFile := *flagModel, *flagRepo, *flagQuant, *flagFile
	savedOut, savedLimit, savedEndpoint, savedYes, savedToken :=
		*flagOutDir, *flagLimit, *flagEndpoint, *flagYes, *flagToken
	defer func() {
		*flagModel, *flagRepo, *flagQuant, *flagFile = savedModel, savedRepo, savedQuant, savedFile
		*flagOutDir, *flagLimit, *flagEndpoint, *flagYes, *flagToken =
			savedOut, savedLimit, savedEndpoint, savedYes, savedToken
	}()

	*flagModel = "Qwen3-8B"
	*flagQuant = "Q4_K_M"
	*flagOutDir = "/data/models"
	*flagLimit = 20
	*flagEndpoint = "https://huggingface.co"
	*flagYes = true
	*flagToken = "hf_secret_token"

	cmd := rerunCommand()
	for _, want := range []string{"-model Qwen3-8B", "-quant Q4_K_M", "-o /data/models", "-yes"} {
		if !strings.Contains(cmd, want) {
			t.Errorf("重新运行命令应包含 %q: %s", want, cmd)
		}
	}
	if strings.Contains(cmd, "hf_secret_token") {
		t.Errorf("重新运行命令不应回显 token: %s", cmd)
	}
	if !strings.Contains(cmd, "-token") {
		t.Errorf("使用过 -token 时应附加提示: %s", cmd)
	}
}
