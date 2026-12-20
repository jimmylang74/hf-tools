package main

import (
	"bufio"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"
)

var stdinReader = bufio.NewReader(os.Stdin)

// ANSI 终端颜色: ★官方 用红色、★知名量化 用绿色, 模型规模用蓝色、模型类型用黄色,
// 在候选列表中醒目标识。
// 仅当 stdout 是终端且未设置 NO_COLOR 环境变量时启用,
// 避免管道/重定向输出和测试断言被转义字符污染。
const (
	ansiRed    = "\033[31m"
	ansiGreen  = "\033[32m"
	ansiYellow = "\033[33m"
	ansiBlue   = "\033[34m"
	ansiReset  = "\033[0m"
)

var colorEnabled = detectColor()

func detectColor() bool {
	if os.Getenv("NO_COLOR") != "" {
		return false
	}
	fi, err := os.Stdout.Stat()
	return err == nil && fi.Mode()&os.ModeCharDevice != 0
}

// colorize 用 ANSI 颜色码包裹 s; 未启用颜色时原样返回。
func colorize(color, s string) string {
	if !colorEnabled || color == "" {
		return s
	}
	return color + s + ansiReset
}

// displayWidth 返回 s 的终端显示宽度: CJK 全角字符按 2 列计, 其余按 1 列计。
// Go 的 fmt 宽度填充按 rune 计数, "稠密" (2 个 rune 占 4 列) 会导致列错位,
// 因此含 CJK 的单元格需要按显示宽度自行填充。
func displayWidth(s string) int {
	w := 0
	for _, r := range s {
		switch {
		case r >= 0x2E80 && r <= 0x9FFF, // CJK 部首/康熙部首/CJK 统一表意文字
			r >= 0xF900 && r <= 0xFAFF,   // CJK 兼容表意文字
			r >= 0xFF00 && r <= 0xFF60,   // 全角字符
			r >= 0xFFE0 && r <= 0xFFE6,   // 全角符号
			r >= 0x20000 && r <= 0x2FA1F: // CJK 扩展 B 及以上
			w += 2
		default:
			w++
		}
	}
	return w
}

// padDisplay 用空格将 s 填充到目标显示宽度。
func padDisplay(s string, width int) string {
	if w := displayWidth(s); w < width {
		return s + strings.Repeat(" ", width-w)
	}
	return s
}

// badgeColorOf 返回组织标记的显示颜色: ★官方 红色, ★知名量化 绿色。
// 需要调换配色时改这里即可。
func badgeColorOf(badge string) string {
	switch badge {
	case "★官方":
		return ansiRed
	case "★知名量化":
		return ansiGreen
	}
	return ""
}

// coloredBadgeOf 返回带色的组织标记; 未知组织返回空串。
func coloredBadgeOf(repoID string) string {
	badge := orgBadgeOf(repoID)
	if badge == "" {
		return ""
	}
	return colorize(badgeColorOf(badge), badge)
}

// coloredRepoLabel 是 repoLabel 的带色版本: 标记部分按 badgeColorOf 着色。
func coloredRepoLabel(repoID string) string {
	badge := coloredBadgeOf(repoID)
	if badge == "" {
		return repoID
	}
	return repoID + " " + badge
}

// warnIfNotUbuntu 检查系统是否为 Ubuntu, 不是则提示 (目前仅支持 Ubuntu)。
func warnIfNotUbuntu() {
	data, err := os.ReadFile("/etc/os-release")
	if err != nil {
		fmt.Fprintln(os.Stderr, "警告: 无法读取 /etc/os-release, 请确认系统为 Ubuntu")
		return
	}
	id := ""
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(line, "ID=") {
			id = strings.Trim(strings.TrimPrefix(line, "ID="), `"`)
			break
		}
	}
	if id != "ubuntu" {
		fmt.Fprintf(os.Stderr, "警告: 当前系统 ID=%q 不是 Ubuntu, 本工具目前仅支持 Ubuntu, 继续运行但可能行为异常\n", id)
	}
}

// checkAria2 确认 aria2c 可用, 否则给出安装提示并退出。
func checkAria2() error {
	if _, err := exec.LookPath("aria2c"); err == nil {
		return nil
	}
	fmt.Fprintln(os.Stderr, "错误: 未找到 aria2c, 请先安装:")
	fmt.Fprintln(os.Stderr, "  sudo apt update && sudo apt install -y aria2")
	os.Exit(1)
	return nil
}

func readLine() string {
	line, _, err := stdinReader.ReadLine()
	if err != nil {
		fmt.Println()
		os.Exit(0) // 用户 Ctrl+C / EOF, 静默退出
	}
	return strings.TrimSpace(string(line))
}

// selectRepo 交互式选择模型仓库; -yes 时直接选第一个。
func selectRepo(hits []ModelHit, summaries map[string][]string, auto bool) ModelHit {
	if auto {
		return hits[0]
	}

	fmt.Printf("\n找到 %d 个仓库 (官方/知名组织置顶, 同档按下载量排序):\n", len(hits))
	for i, h := range hits {
		quants := summaries[h.ID]
		qs := "-"
		if len(quants) > 0 {
			if len(quants) > 8 {
				qs = strings.Join(quants[:8], ", ") + ", ..."
			} else {
				qs = strings.Join(quants, ", ")
			}
		}
		// 仓库 ID 先单独补齐宽度再拼接带色标记:
		// ANSI 转义码也计入 %-50s 的宽度, 直接整体填充会导致带色行列错位。
		label := fmt.Sprintf("%-50s", h.ID)
		if badge := coloredBadgeOf(h.ID); badge != "" {
			label += " " + badge
		}
		// 规模 (蓝色) / 类型 (黄色): 规模优先取 API safetensors 元数据, 无则按仓库名解析;
		// 类型按仓库名命名特征判断。纯文本先按显示宽度填充再着色, 保证各列对齐。
		size := paramSizeOf(h)
		if size == "" {
			size = "-"
		}
		typ := modelTypeOf(h.ID)
		if typ == "" {
			typ = "-"
		}
		fmt.Printf("  [%2d] %s 下载:%-12s 点赞:%-6d 规模:%s 类型:%s 量化: %s\n",
			i+1, label, fmtCount(h.Downloads), h.Likes,
			colorize(ansiBlue, padDisplay(size, 6)),
			colorize(ansiYellow, padDisplay(typ, 4)),
			qs)
	}
	fmt.Printf("  注: %s = 模型/工具官方组织的仓库, %s = 知名第三方量化组织的仓库, 均已置顶; 规模/类型 由 API 元数据或仓库名解析, 无法识别时显示 -\n",
		colorize(ansiRed, "★官方"), colorize(ansiGreen, "★知名量化"))
	fmt.Println()

	for {
		fmt.Print("请输入要下载的仓库编号 [1-", len(hits), "] (q 退出): ")
		s := readLine()
		if s == "q" || s == "quit" {
			fmt.Println("已取消。")
			os.Exit(0)
		}
		n, err := strconv.Atoi(s)
		if err == nil && n >= 1 && n <= len(hits) {
			return hits[n-1]
		}
		fmt.Println("输入无效, 请重新输入。")
	}
}

// groupLabel 返回量化分组的可读标签。
func groupLabel(g QuantGroup) string {
	if g.Tag == otherGroupTag {
		return "(其他文件)"
	}
	if g.Tag == "" {
		return "(未识别量化)"
	}
	return g.Tag
}

// selectFiles 交互式选择量化文件; 支持编号、q、全部 (a)、返回上一级 (b)
// 以及量化标签名。
// 返回 (选中的文件, 是否请求返回上一级仓库列表): 用户在文件选择阶段输入
// b/back 时返回 (nil, true), 由调用方回到仓库选择菜单。
func selectFiles(groups []QuantGroup, quantFilter string, auto bool) ([]FileEntry, bool) {
	if quantFilter != "" {
		// 按分组整体匹配量化标签 (子串、不区分大小写):
		// 文件夹即量化布局下, 根目录辅助文件所在的"其他文件"分组不会匹配,
		// 避免 mtp-q2_0.gguf 之类文件因子串匹配完整路径而混入下载。
		var files []FileEntry
		for _, g := range groups {
			if groupMatchesQuant(g, quantFilter) {
				files = append(files, g.Files...)
			}
		}
		if len(files) > 0 {
			if !auto {
				fmt.Printf("\n-quant %q 匹配到 %d 个文件, 共 %s:\n", quantFilter, len(files), fmtSize(totalSize(files)))
				for _, f := range files {
					fmt.Printf("  %s (%s)\n", f.Path, fmtSize(f.Size))
				}
				fmt.Print("确认下载全部? [Y/n/b/q]: ")
				switch strings.ToLower(readLine()) {
				case "q", "quit":
					fmt.Println("已取消。")
					os.Exit(0)
				case "b", "back":
					return nil, true
				case "n", "no":
					fmt.Println("已取消。")
					os.Exit(0)
				}
			}
			return files, false
		}
		// 没有匹配的文件: 列出可用的量化级别供用户参考
		available := groupLabels(groups)
		if auto {
			fatal("没有找到匹配量化 %q 的文件。可用的量化级别: %s", quantFilter, strings.Join(available, ", "))
		}
		fmt.Printf("\n警告: 没有找到匹配量化 %q 的文件。可用的量化级别: %s\n请手动选择:\n", quantFilter, strings.Join(available, ", "))
	}

	if auto {
		return allFiles(groups), false
	}

	fmt.Println("\n量化级别分组:")
	for i, g := range groups {
		fmt.Printf("  [%2d] %-20s %d 个文件, 共 %s\n", i+1, groupLabel(g), len(g.Files), fmtSize(totalSize(g.Files)))
	}
	fmt.Println()

	var selected []FileEntry
	for {
		fmt.Print("请输入要下载的分组编号 (可多选, 逗号分隔; a=全部; b=返回上一级; q 退出): ")
		s := readLine()
		if s == "q" || s == "quit" {
			fmt.Println("已取消。")
			os.Exit(0)
		}
		if strings.EqualFold(s, "b") || strings.EqualFold(s, "back") {
			return nil, true
		}
		if strings.EqualFold(s, "a") || strings.EqualFold(s, "all") || strings.EqualFold(s, "全部") {
			return allFiles(groups), false
		}

		bad := false
		for _, part := range strings.Split(s, ",") {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			n, err := strconv.Atoi(part)
			if err != nil || n < 1 || n > len(groups) {
				bad = true
				break
			}
			selected = append(selected, groups[n-1].Files...)
		}
		if !bad {
			return selected, false
		}
		fmt.Println("输入无效, 请重新输入。")
	}
}

// parseFileSpec 解析 -file 参数 (逗号分隔)。每个条目可以是:
//   - 仓库内相对路径, 如 Q4_K_M/model-00001.gguf;
//   - 内嵌仓库的完整路径: HF 仓库 ID 恒为 org/name 两段, 因此条目含 3 段及以上
//     时前两段视为仓库, 其余为相对路径, 如
//     ggml-org/X-GGUF/Q4_K_M/model-00001.gguf。
//
// 返回相对路径列表 (已去仓库前缀并规范化, 过滤空条目) 与出现过的内嵌仓库
// (去重, 按首次出现顺序)。
func parseFileSpec(spec string) (relPaths []string, repos []string) {
	seenRepo := map[string]bool{}
	for _, part := range strings.Split(spec, ",") {
		p := normalizeRepoPath(part)
		if p == "" {
			continue
		}
		segs := strings.Split(p, "/")
		if len(segs) >= 3 {
			repo := segs[0] + "/" + segs[1]
			relPaths = append(relPaths, strings.Join(segs[2:], "/"))
			if !seenRepo[repo] {
				seenRepo[repo] = true
				repos = append(repos, repo)
			}
			continue
		}
		// 两段及以下按仓库内相对路径处理 (如 Q4_K_M/model.gguf),
		// 仓库归属由 -repo / -model 搜索确定。
		relPaths = append(relPaths, p)
	}
	return relPaths, repos
}

// matchFilesByPath 按仓库内相对路径挑选文件 (逗号分隔, 可多个), 用于 -file。
// 匹配规则 (逐个请求路径):
//  1. 精确匹配文件路径 (忽略首尾空白、"./" 前缀与前导 "/", 区分大小写);
//  2. 无精确匹配时按基名 (文件名, 不区分大小写) 匹配: 唯一命中才采用,
//     多个同名文件时报错列出候选 (避免误下载其他量化目录的同名分片);
//  3. 仍无匹配则报错, 给出不区分大小写的子串候选帮助定位正确路径。
//
// 重复请求的路径会去重。
func matchFilesByPath(files []FileEntry, spec string) ([]FileEntry, error) {
	var matched []FileEntry
	seen := map[string]bool{}
	var problems []string

	for _, part := range strings.Split(spec, ",") {
		req := normalizeRepoPath(part)
		if req == "" {
			continue
		}

		// 1) 精确路径匹配
		var found []FileEntry
		for _, f := range files {
			if f.Path == req {
				found = append(found, f)
			}
		}

		// 2) 基名匹配: 唯一命中才采用
		if len(found) == 0 {
			base := strings.ToLower(baseNameOf(req))
			for _, f := range files {
				if strings.ToLower(baseNameOf(f.Path)) == base {
					found = append(found, f)
				}
			}
			if len(found) > 1 {
				problems = append(problems, fmt.Sprintf("%q 匹配到多个同名文件, 请用完整路径指定:\n%s",
					req, indentLines(strings.Join(filePathsOf(found), "\n"))))
				continue
			}
		}

		// 3) 无匹配: 给出候选提示
		if len(found) == 0 {
			problems = append(problems, fileMatchProblem(req, files))
			continue
		}

		for _, f := range found {
			if !seen[f.Path] {
				seen[f.Path] = true
				matched = append(matched, f)
			}
		}
	}

	if len(problems) > 0 {
		return nil, fmt.Errorf("文件匹配失败:\n%s", strings.Join(problems, "\n"))
	}
	if len(matched) == 0 {
		return nil, fmt.Errorf("未指定有效文件路径")
	}
	return matched, nil
}

// maxSuggest 是匹配失败时候选/文件列表的最大提示条数。
const maxSuggest = 50

// normalizeRepoPath 规范化用户输入的文件路径: 去首尾空白、"./" 前缀与前导 "/"。
func normalizeRepoPath(p string) string {
	p = strings.TrimSpace(p)
	for strings.HasPrefix(p, "./") {
		p = p[2:]
	}
	return strings.TrimPrefix(p, "/")
}

// baseNameOf 返回路径的基名 (最后一个 "/" 之后的部分)。
func baseNameOf(p string) string {
	if i := strings.LastIndexByte(p, '/'); i >= 0 {
		return p[i+1:]
	}
	return p
}

// filePathsOf 返回文件路径列表。
func filePathsOf(files []FileEntry) []string {
	paths := make([]string, 0, len(files))
	for _, f := range files {
		paths = append(paths, f.Path)
	}
	return paths
}

// indentLines 给 s 的每行加两个空格缩进, 用于报错信息中的候选列表。
func indentLines(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	for i := range lines {
		lines[i] = "  " + lines[i]
	}
	return strings.Join(lines, "\n")
}

// fileMatchProblem 生成文件路径无匹配时的报错信息: 优先给出不区分大小写的
// 子串候选 (fileMatchCandidates); 无候选时列出仓库前 maxSuggest 个文件帮助定位。
func fileMatchProblem(req string, files []FileEntry) string {
	cands := fileMatchCandidates(req, files)

	if len(cands) == 0 {
		head := filePathsOf(files)
		shown := len(head)
		if shown > maxSuggest {
			head = head[:maxSuggest]
		}
		msg := fmt.Sprintf("仓库中找不到文件 %q, 仓库文件列表 (前 %d 个):\n%s",
			req, shown, indentLines(strings.Join(head, "\n")))
		if n := len(files) - shown; n > 0 {
			msg += fmt.Sprintf("\n  ... 另有 %d 个文件", n)
		}
		return msg
	}

	shown := len(cands)
	if shown > maxSuggest {
		cands = cands[:maxSuggest]
	}
	msg := fmt.Sprintf("仓库中找不到文件 %q, 相似文件:\n%s",
		req, indentLines(strings.Join(cands, "\n")))
	if n := shown - maxSuggest; n > 0 {
		msg += fmt.Sprintf("\n  ... 另有 %d 个相似文件", n)
	}
	return msg
}

// fileMatchCandidates 返回 req 的不区分大小写子串候选文件路径:
// 完整路径或基名包含 req (或 req 的基名) 即视为候选。
func fileMatchCandidates(req string, files []FileEntry) []string {
	low := strings.ToLower(req)
	lowBase := strings.ToLower(baseNameOf(req))
	var cands []string
	for _, f := range files {
		if strings.Contains(strings.ToLower(f.Path), low) ||
			strings.Contains(strings.ToLower(baseNameOf(f.Path)), lowBase) {
			cands = append(cands, f.Path)
		}
	}
	return cands
}

func allFiles(groups []QuantGroup) []FileEntry {
	var files []FileEntry
	for _, g := range groups {
		files = append(files, g.Files...)
	}
	return files
}

func totalSize(files []FileEntry) int64 {
	var n int64
	for _, f := range files {
		n += f.Size
	}
	return n
}

// groupLabels 返回各量化分组的可读描述, 用于提示信息。
func groupLabels(groups []QuantGroup) []string {
	labels := make([]string, 0, len(groups))
	for _, g := range groups {
		labels = append(labels, fmt.Sprintf("%s[%d个文件,%s]", groupLabel(g), len(g.Files), fmtSize(totalSize(g.Files))))
	}
	return labels
}

// printGroups 打印量化分组摘要。
func printGroups(groups []QuantGroup) {
	fmt.Println("\n仓库内文件按量化级别分组:")
	for _, g := range groups {
		fmt.Printf("  %-20s %d 个文件, 共 %s\n", groupLabel(g), len(g.Files), fmtSize(totalSize(g.Files)))
	}
}
