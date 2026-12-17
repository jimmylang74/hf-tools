package main

import (
	"flag"
	"fmt"
	"os"
	"strings"
)

const version = "0.2.0"

var (
	flagModel    = flag.String("model", "", "要搜索的模型名称, 例如 Qwen3-8B (必填)")
	flagQuant    = flag.String("quant", "", "按量化级别过滤, 例如 Q4 或 Q4_K_M (可选): 只保留含该量化的候选仓库, 且只下载匹配的量化文件")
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

	if strings.TrimSpace(*flagModel) == "" {
		fmt.Fprintln(os.Stderr, "错误: 必须使用 -model 指定要搜索的模型名称")
		flag.Usage()
		os.Exit(1)
	}
	if *flagLimit <= 0 {
		*flagLimit = 20
	}

	token := *flagToken
	if token == "" {
		token = os.Getenv("HF_TOKEN")
	}

	client := newHFClient(*flagEndpoint, token)

	fmt.Printf("正在搜索模型: %s\n", *flagModel)
	fetchLimit := *flagLimit
	if fetchLimit < minSearchFetch {
		fetchLimit = minSearchFetch
	}
	hits, err := client.searchModels(*flagModel, fetchLimit)
	if err != nil {
		fatal("搜索失败: %v", err)
	}
	if len(hits) == 0 {
		fatal("没有找到匹配的模型, 换个关键词试试 (Hugging Face: https://huggingface.co/models?search=%s)", *flagModel)
	}

	// 官方/知名组织仓库置顶 (稳定排序, 同档内保持下载量顺序)
	sortHitsByOrg(hits)

	var quantSummary map[string][]string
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

	pick := selectRepo(hits, quantSummary, *flagYes)

	fmt.Printf("\n已选择仓库: %s\n", coloredRepoLabel(pick.ID))
	files, err := client.listFiles(pick.ID)
	if err != nil {
		fatal("获取文件列表失败: %v", err)
	}
	if len(files) == 0 {
		fatal("仓库 %s 没有任何文件", pick.ID)
	}

	groups := groupByQuantization(files)
	printGroups(groups)

	selected := selectFiles(groups, *flagQuant, *flagYes)
	if len(selected) == 0 {
		fmt.Println("没有选择任何文件, 退出。")
		return
	}

	if err := downloadAll(client, selected, *flagOutDir); err != nil {
		fatal("下载失败: %v", err)
	}

	total := int64(0)
	for _, f := range selected {
		total += f.Size
	}
	fmt.Printf("\n完成! 共 %d 个文件, 约 %.2f GB, 保存到: %s\n",
		len(selected), float64(total)/1024/1024/1024, absPath(*flagOutDir))
}

func fatal(format string, args ...interface{}) {
	fmt.Fprintf(os.Stderr, "错误: "+format+"\n", args...)
	os.Exit(1)
}
