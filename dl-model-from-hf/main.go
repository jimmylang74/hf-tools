package main

import (
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"
)

const version = "0.5.0"

var (
	flagModel    = flag.String("model", "", "要搜索的模型名称, 例如 Qwen3-8B (与 -repo / -file 内嵌仓库三选一, 优先级最低)")
	flagRepo     = flag.String("repo", "", "直接指定仓库 ID, 跳过搜索与仓库选择, 例如 ggml-org/gpt-oss-20b-GGUF; -file 内嵌仓库优先于它")
	flagQuant    = flag.String("quant", "", "按量化级别过滤, 例如 Q4 或 Q4_K_M (可选): 只保留含该量化的候选仓库, 且只下载匹配的量化文件")
	flagFile     = flag.String("file", "", "只下载指定文件: 仓库内相对路径, 逗号分隔可多个, 例如 Q4_K_M/model-00001-of-00002.gguf; 也可用完整路径内嵌仓库 (org/name/文件路径), 此时无需 -model/-repo; 指定后跳过文件选择, 优先于 -quant")
	flagOutDir   = flag.String("o", "./downloads", "模型保存目录")
	flagLimit    = flag.Int("limit", 20, "候选仓库列表展示数量上限 (搜索内部至少拉取 100 条, 官方/知名组织仓库优先)")
	flagToken    = flag.String("token", "", "HF Access Token (下载受限模型时需要, 也可用环境变量 HF_TOKEN)")
	flagEndpoint = flag.String("endpoint", "https://huggingface.co", "HF 地址 (镜像可改为 https://hf-mirror.com)")
	flagYes      = flag.Bool("yes", false, "非交互模式: 自动选择第一个仓库和全部量化文件")
	flagVersion  = flag.Bool("version", false, "显示版本号")
)

func main() {
	flag.Parse()

	if *flagVersion {
		fmt.Println("dl-model-from-hf", version)
		return
	}

	warnIfNotUbuntu()

	// -file 可用完整路径 (org/name/...) 内嵌仓库: 先解析, 内嵌仓库作为仓库来源之一
	fileSpec := strings.TrimSpace(*flagFile)
	var fileRelPaths, embeddedRepos []string
	if fileSpec != "" {
		fileRelPaths, embeddedRepos = parseFileSpec(fileSpec)
		if len(embeddedRepos) > 1 {
			fatal("-file 包含多个不同仓库 (%s) 的文件, 一次运行只支持一个仓库, 请分开运行", strings.Join(embeddedRepos, ", "))
		}
	}

	repoID := strings.TrimSpace(*flagRepo)
	if len(embeddedRepos) == 1 {
		// -file 内嵌仓库优先级最高
		repoID = embeddedRepos[0]
	} else if repoID == "" && strings.TrimSpace(*flagModel) == "" {
		fmt.Fprintln(os.Stderr, "错误: 必须使用 -model 指定要搜索的模型名称, 或使用 -repo 直接指定仓库 ID, 或在 -file 中包含仓库 (如 org/name/文件路径)")
		flag.Usage()
		os.Exit(1)
	}
	if repoID != "" && strings.TrimSpace(*flagModel) != "" {
		fmt.Fprintln(os.Stderr, "提示: 已指定 -repo 或 -file 内嵌仓库, 忽略 -model")
	}
	if *flagLimit <= 0 {
		*flagLimit = 20
	}

	token := *flagToken
	if token == "" {
		token = os.Getenv("HF_TOKEN")
	}

	client := newHFClient(*flagEndpoint, token)

	var hits []ModelHit
	var quantSummary map[string][]string
	if repoID != "" {
		// -repo 直接指定仓库: 跳过搜索与仓库级量化过滤, 后续自动选中该仓库
		hits = []ModelHit{{ID: repoID}}
	} else {
		fmt.Printf("正在搜索模型: %s\n", *flagModel)
		fetchLimit := *flagLimit
		if fetchLimit < minSearchFetch {
			fetchLimit = minSearchFetch
		}
		var err error
		hits, err = client.searchModels(*flagModel, fetchLimit)
		if err != nil {
			fatal("搜索失败: %v", err)
		}
		if len(hits) == 0 {
			fatal("没有找到匹配的模型, 换个关键词试试 (Hugging Face: https://huggingface.co/models?search=%s)", *flagModel)
		}

		// 官方/知名组织仓库置顶 (稳定排序, 同档内保持下载量顺序)
		sortHitsByOrg(hits)

		if strings.TrimSpace(*flagQuant) != "" {
			// 仓库级量化过滤: 需要先拉取全部候选的量化摘要, 只保留含匹配量化的仓库
			quantSummary = fetchQuantSummaries(client, hits)
			checked := len(hits)
			hits = filterHitsByQuant(hits, quantSummary, *flagQuant)
			if len(hits) == 0 {
				fatal("%d 个候选仓库中没有包含量化 %q 的仓库, 可尝试增大 -limit (扩大搜索范围) 或更换关键词", checked, *flagQuant)
			}
			fmt.Printf("按量化 %q 过滤: 保留 %d / %d 个仓库\n", *flagQuant, len(hits), checked)
		}

		if len(hits) > *flagLimit {
			hits = hits[:*flagLimit]
		}
		if quantSummary == nil {
			// 并发获取每个仓库的文件列表, 统计量化级别 (尽力而为, 失败不影响主流程)
			quantSummary = fetchQuantSummaries(client, hits)
		}
	}

	// 仓库选择 → 文件选择 → 下载; 文件选择阶段可回退 (b) 到仓库选择菜单
	for {
		// -repo / -file 内嵌仓库已显式指定, 不再展示仓库选择菜单
		pick := selectRepo(hits, quantSummary, *flagYes || repoID != "")

		fmt.Printf("\n已选择仓库: %s\n", coloredRepoLabel(pick.ID))
		files, err := client.listFiles(pick.ID)
		if err != nil {
			fatal("获取文件列表失败: %v", err)
		}
		if len(files) == 0 {
			fatal("仓库 %s 没有任何文件", pick.ID)
		}

		var selected []FileEntry
		var back bool
		if fileSpec != "" {
			// -file 指定了具体文件 (内嵌仓库的路径已去前缀): 直接按路径挑选,
			// 跳过交互式文件选择。当前仓库没有该文件时列出候选并返回仓库选择
			// (-yes 模式直接退出)。
			selected, err = matchFilesByPath(files, strings.Join(fileRelPaths, ","))
			if err != nil {
				// 仓库由 -repo/-file 内嵌指定 (自动选中) 时无处可退, 直接报错退出;
				// 仓库来自搜索结果时返回仓库选择菜单让用户换一个仓库。
				if *flagYes || repoID != "" {
					fatal("%v", err)
				}
				fmt.Fprintf(os.Stderr, "错误: %v\n", err)
				fmt.Println("请重新选择仓库 (q 退出):")
				continue
			}
			fmt.Printf("按 -file 选择 %d 个文件:\n", len(selected))
			for _, f := range selected {
				fmt.Printf("  %s (%s)\n", f.Path, fmtSize(f.Size))
			}
		} else {
			groups := groupByQuantization(files)
			printGroups(groups)

			selected, back = selectFiles(groups, *flagQuant, *flagYes)
			if back {
				fmt.Println("已返回仓库选择。")
				continue
			}
		}
		if len(selected) == 0 {
			fmt.Println("没有选择任何文件, 退出。")
			return
		}

		if err := downloadAll(client, selected, *flagOutDir); err != nil {
			fatal("下载失败: %v", err)
		}

		// 下载完成后逐个校验文件与服务器校验值, 保证完整性;
		// 校验失败时给出删除命令与重新运行命令, 是否删除由用户判断
		if err := verifyAll(selected, *flagOutDir, rerunCommand()); err != nil {
			fatal("%v", err)
		}

		total := int64(0)
		for _, f := range selected {
			total += f.Size
		}
		fmt.Printf("\n完成! 共 %d 个文件, 约 %.2f GB, 保存到: %s\n",
			len(selected), float64(total)/1024/1024/1024, absPath(*flagOutDir))
		return
	}
}

// rerunCommand 按当前命令行参数重建一条可重新运行的命令, 用于校验失败提示
// (aria2c 始终开启断点续传, 重新运行即自动续传未完成文件、重下被删除的损坏文件)。
// 保留除 -token 外的全部参数; 使用过 -token 时以注释形式提示自行附加
// (令牌属敏感信息, 不回显)。
func rerunCommand() string {
	args := []string{shellQuote(os.Args[0])}
	add := func(flag, value string) {
		if value != "" {
			args = append(args, flag, shellQuote(value))
		}
	}
	add("-model", *flagModel)
	add("-repo", *flagRepo)
	add("-quant", *flagQuant)
	add("-file", *flagFile)
	if *flagOutDir != "./downloads" {
		add("-o", *flagOutDir)
	}
	if *flagLimit != 20 {
		args = append(args, "-limit", strconv.Itoa(*flagLimit))
	}
	if *flagEndpoint != "https://huggingface.co" {
		add("-endpoint", *flagEndpoint)
	}
	if *flagYes {
		args = append(args, "-yes")
	}
	cmd := strings.Join(args, " ")
	if *flagToken != "" {
		cmd += "  # 本次运行使用了 -token, 请自行附加 (敏感信息不回显)"
	}
	return cmd
}

func fatal(format string, args ...interface{}) {
	fmt.Fprintf(os.Stderr, "错误: "+format+"\n", args...)
	os.Exit(1)
}
