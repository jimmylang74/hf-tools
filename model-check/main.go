package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
)

const version = "0.1.0"

func main() {
	var (
		jsonOut  = flag.Bool("json", false, "以 JSON 格式输出")
		withHash = flag.Bool("hash", false, "计算 SHA256 校验和")
		deep     = flag.Bool("deep", false, "深度校验: 完整读取文件全部字节(较慢)")
		verbose  = flag.Bool("v", false, "显示张量明细与元数据")
		showVer  = flag.Bool("version", false, "显示版本号")
	)
	flag.Usage = func() { usage(os.Stderr) }
	flag.Parse()

	if *showVer {
		fmt.Printf("model-check %s\n", version)
		return
	}

	opts := Options{JSON: *jsonOut, Hash: *withHash, Deep: *deep, Verbose: *verbose}
	args := flag.Args()

	if len(args) == 0 {
		usage(os.Stdout)
		os.Exit(2)
	}

	// 子命令: hash
	if args[0] == "hash" {
		if len(args) < 2 {
			fmt.Fprintln(os.Stderr, "用法: model-check hash <文件>")
			os.Exit(2)
		}
		sum, err := sha256File(args[1])
		if err != nil {
			fmt.Fprintln(os.Stderr, "错误:", err)
			os.Exit(1)
		}
		if opts.JSON {
			out, _ := json.Marshal(map[string]string{"path": args[1], "sha256": sum})
			fmt.Println(string(out))
		} else {
			fmt.Printf("%s  %s\n", sum, args[1])
		}
		return
	}

	path := args[0]
	fi, err := os.Stat(path)
	if err != nil {
		fmt.Fprintln(os.Stderr, "错误:", err)
		os.Exit(2)
	}

	exitCode := 0
	if fi.IsDir() {
		dr := checkDirectory(path, opts)
		if opts.JSON {
			s, err := renderJSON(dr)
			if err != nil {
				fmt.Fprintln(os.Stderr, "错误:", err)
				os.Exit(2)
			}
			fmt.Println(s)
		} else {
			fmt.Print(renderDirText(dr, opts.Verbose))
		}
		if !dr.OK {
			exitCode = 1
		}
	} else {
		rep := checkFile(path, opts)
		if opts.JSON {
			s, err := renderJSON(rep)
			if err != nil {
				fmt.Fprintln(os.Stderr, "错误:", err)
				os.Exit(2)
			}
			fmt.Println(s)
		} else {
			fmt.Print(renderFileText(rep, opts.Verbose))
		}
		if !rep.OK {
			exitCode = 1
		}
	}
	os.Exit(exitCode)
}

func usage(w *os.File) {
	fmt.Fprintf(w, `model-check %s — 模型文件完整性检查工具

用法:
  model-check [选项] <模型文件或目录>
  model-check hash <文件>

支持 GGUF (llama.cpp / Ollama) 与 safetensors (HuggingFace) 格式,
检查模型文件完整性, 并输出参数规模、量化方式等信息。
目录参数会检查其中的所有模型文件(支持多分片模型)。

选项:
`, version)
	flag.PrintDefaults()
	fmt.Fprintf(w, `
示例:
  model-check Qwen3-8B-Q4_K_M.gguf        检查单个 GGUF 文件
  model-check ./model-dir                  检查目录(含分片完整性)
  model-check -json -v model.safetensors   JSON 输出并显示张量明细
  model-check -hash large-model.gguf       检查并计算 SHA256
  model-check hash model.gguf              仅计算 SHA256

退出码:
  0  检查通过    1  检查未通过    2  用法/文件错误
`)
}
