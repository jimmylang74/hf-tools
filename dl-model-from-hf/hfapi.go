package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ModelHit 是 /api/models?search= 返回的单个搜索结果。
type ModelHit struct {
	ID        string   `json:"id"`
	Author    string   `json:"author"`
	Likes     int      `json:"likes"`
	Downloads int      `json:"downloads"`
	Tags      []string `json:"tags"`
	GGUF      bool     `json:"gguf"`

	// Safetensors 是搜索 API expand[]=safetensors 带出的元数据;
	// GGUF 仓库没有该字段 (为 null), 模型规模需回退到仓库名解析。
	Safetensors *SafetensorsInfo `json:"safetensors"`
}

// SafetensorsInfo 是搜索 API 返回的 safetensors 元数据。
// Total 为模型总参数量 (MoE 模型也是总参数, 不是激活参数)。
type SafetensorsInfo struct {
	Total int64 `json:"total"`
}

// FileEntry 是 /api/models/<repo>/tree/main 返回的单个文件。
type FileEntry struct {
	Repo string `json:"-"` // 所属仓库, 由 listFiles 填充
	Type string `json:"type"`
	Path string `json:"path"`
	Size int64  `json:"size"`
	// OID 是 git 对象 ID: 普通文件为文件内容的 blob SHA1 (可用于完整性校验);
	// LFS 文件为 LFS 指针文件的 SHA1 (不是实际内容的 SHA1, 校验须用 LFS.OID)。
	OID string `json:"oid"`
	LFS *struct {
		Size int64 `json:"size"`
		// OID 是 LFS 文件实际内容的 SHA256 校验值。
		OID string `json:"oid"`
	} `json:"lfs"`
}

type hfClient struct {
	endpoint string
	token    string
	http     *http.Client
}

func newHFClient(endpoint, token string) *hfClient {
	return &hfClient{
		endpoint: strings.TrimRight(endpoint, "/"),
		token:    token,
		http:     &http.Client{Timeout: 60 * time.Second},
	}
}

func (c *hfClient) get(path string, out interface{}) error {
	req, err := http.NewRequest("GET", c.endpoint+path, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "dl-model-from-hf/"+version)
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}

	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		return fmt.Errorf("资源不存在 (404): %s", path)
	}
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return fmt.Errorf("需要认证 (HTTP %d), 请用 -token 或环境变量 HF_TOKEN 提供访问令牌", resp.StatusCode)
	}
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

// searchModels 调用 HF 搜索 API, 按下载量降序返回。
func (c *hfClient) searchModels(query string, limit int) ([]ModelHit, error) {
	var hits []ModelHit
	// expand[]=safetensors 让每条结果带出 safetensors 元数据 (total 为总参数量),
	// 用于显示模型规模; GGUF 仓库没有该字段, 由仓库名解析兜底。
	path := "/api/models?search=" + url.QueryEscape(query) +
		"&limit=" + fmt.Sprintf("%d", limit) +
		"&sort=downloads&direction=-1" +
		"&expand[]=safetensors"
	if err := c.get(path, &hits); err != nil {
		return nil, err
	}
	return hits, nil
}

// minSearchFetch 是搜索 API 拉取候选仓库的最小数量。
// 官方/知名组织的仓库可能下载量排名靠后 (如 ggml-org 被大量衍生仓库挤到后面),
// 先拉取足够多的候选, 经官方置顶排序后再按 -limit 截断, 避免它们被 -limit 截掉。
const minSearchFetch = 100

// knownOrgs 是官方/知名组织表: badge 为候选列表中的标记, rank 为排序优先级
// (越小越靠前, 同档内保持下载量顺序)。需要调整组织范围时改这张表即可。
var knownOrgs = map[string]struct {
	badge string
	rank  int
}{
	"ggml-org":     {"★官方", 0},    // llama.cpp 团队官方 GGUF 组织
	"qwen":         {"★官方", 1},    // 模型官方作者
	"unsloth":      {"★知名量化", 10}, // 知名第三方量化组织
	"bartowski":    {"★知名量化", 11},
	"mradermacher": {"★知名量化", 12},
}

// unknownOrgRank 是未知组织的排序档位 (排在所有已知组织之后)。
const unknownOrgRank = 100

// orgOf 从仓库 ID 中取出组织名 ("/" 之前的部分, 如 "ggml-org")。
func orgOf(repoID string) string {
	if i := strings.IndexByte(repoID, '/'); i >= 0 {
		return repoID[:i]
	}
	return repoID
}

// orgBadgeOf 返回已知组织的标记 ("★官方" / "★知名量化"), 未知组织返回空串。
// 组织名大小写不敏感。
func orgBadgeOf(repoID string) string {
	if info, ok := knownOrgs[strings.ToLower(orgOf(repoID))]; ok {
		return info.badge
	}
	return ""
}

// orgRankOf 返回仓库所属组织的排序档位 (越小越靠前), 未知组织为 unknownOrgRank。
func orgRankOf(repoID string) int {
	if info, ok := knownOrgs[strings.ToLower(orgOf(repoID))]; ok {
		return info.rank
	}
	return unknownOrgRank
}

// sortHitsByOrg 把官方/知名组织的仓库排到候选列表最前面。
// 使用稳定排序: 同档内保持原有 (下载量降序) 顺序。
func sortHitsByOrg(hits []ModelHit) {
	sort.SliceStable(hits, func(i, j int) bool {
		return orgRankOf(hits[i].ID) < orgRankOf(hits[j].ID)
	})
}

// repoLabel 返回 "仓库ID 标记" 字符串, 如 "ggml-org/xxx ★官方";
// 未知组织则原样返回仓库 ID。
func repoLabel(repoID string) string {
	if badge := orgBadgeOf(repoID); badge != "" {
		return repoID + " " + badge
	}
	return repoID
}

// modelSizeRe 匹配仓库名中的参数规模: 数字+B, 前后需有分隔符或首尾。
// 前后限定可避免误匹配版本号 ("Llama-3.1") 和 MoE 激活参数后缀
// ("Qwen3-30B-A3B" 取 30B 而非 3B)。
var modelSizeRe = regexp.MustCompile(`(?i)(?:^|[-_/.])(\d+(?:\.\d+)?)B(?:$|[-_/.])`)

// modelSizeOf 从仓库 ID 中提取模型参数规模 (如 "8B"、"0.5B"、"235B");
// 无法识别时返回空串。
func modelSizeOf(repoID string) string {
	m := modelSizeRe.FindStringSubmatch(repoID)
	if m == nil {
		return ""
	}
	return m[1] + "B"
}

// moeNameRe 匹配仓库名中的 MoE 命名特征: 字面 MoE、激活参数记法
// (A\d+B, 如 Qwen3-30B-A3B)、专家记法 (8x7B 如 Mixtral; 16E 如 Llama-4)。
var moeNameRe = regexp.MustCompile(`(?i)(?:^|[-_/.])(?:MoE|A\d+(?:\.\d+)?B|\d+x\d+B|\d+E)(?:$|[-_/.])`)

// modelTypeOf 根据仓库名中的命名特征判断模型架构类型:
// 匹配 MoE 特征返回 "MoE"; 能识别参数规模且无 MoE 特征返回 "稠密";
// 其余返回空串 (未知)。
func modelTypeOf(repoID string) string {
	if moeNameRe.MatchString(repoID) {
		return "MoE"
	}
	if modelSizeOf(repoID) != "" {
		return "稠密"
	}
	return ""
}

// paramSizeOf 返回模型参数规模: 优先取搜索 API safetensors 元数据中的总参数量
// (safetensors 仓库精确, MoE 模型为总参数而非激活参数); GGUF 仓库没有该字段,
// 回退到仓库名解析。
func paramSizeOf(h ModelHit) string {
	if h.Safetensors != nil && h.Safetensors.Total > 0 {
		return formatParamCount(h.Safetensors.Total)
	}
	return modelSizeOf(h.ID)
}

// formatParamCount 将参数量格式化为 "B" (十亿) 单位, 最多保留两位小数并去除末尾的 0:
// 8190735360 → "8.19B", 235000000000 → "235B", 500000000 → "0.5B"。
func formatParamCount(n int64) string {
	s := strconv.FormatFloat(float64(n)/1e9, 'f', 2, 64)
	s = strings.TrimRight(s, "0")
	s = strings.TrimSuffix(s, ".")
	return s + "B"
}

// listFiles 列出仓库 main 分支下的全部文件 (递归遍历子目录)。
// 很多 GGUF 仓库把不同量化级别放在各自子目录里 (如 Q4_K_M/), 只列顶层
// 会漏掉主模型文件, 因此需要递归。
func (c *hfClient) listFiles(repo string) ([]FileEntry, error) {
	files, err := c.listFilesIn(repo, "main")
	if err != nil {
		return nil, err
	}
	return files, nil
}

// listFilesIn 列出 /tree/main/<dir> 下的条目, 对目录递归展开。
func (c *hfClient) listFilesIn(repo, dir string) ([]FileEntry, error) {
	apiPath := "/api/models/" + repo + "/tree/main"
	if dir != "" && dir != "main" {
		apiPath += "/" + dir
	}

	var entries []FileEntry
	if err := c.get(apiPath, &entries); err != nil {
		return nil, err
	}

	var files []FileEntry
	var dirs []string
	for _, e := range entries {
		switch e.Type {
		case "file":
			e.Repo = repo
			// 注意: HF tree API 返回的 path 始终是相对仓库根目录的完整路径,
			// 即使请求的是子目录, 无需补前缀。
			files = append(files, e)
		case "directory":
			dirs = append(dirs, e.Path)
		}
	}

	for _, d := range dirs {
		sub, err := c.listFilesIn(repo, d)
		if err != nil {
			return nil, err
		}
		files = append(files, sub...)
	}
	return files, nil
}

// fetchQuantSummaries 并发查询每个仓库的量化级别摘要 (尽力而为)。
// 返回 map[仓库ID][]string, 失败的仓库对应空切片。
func fetchQuantSummaries(c *hfClient, hits []ModelHit) map[string][]string {
	result := make(map[string][]string, len(hits))
	var mu sync.Mutex
	var wg sync.WaitGroup

	sem := make(chan struct{}, 6) // 并发上限, 避免触发限流
	for _, h := range hits {
		wg.Add(1)
		go func(h ModelHit) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()

			files, err := c.listFiles(h.ID)
			if err != nil {
				return // 尽力而为: 失败时摘要为空
			}
			quants := quantTagsOf(files)
			mu.Lock()
			result[h.ID] = quants
			mu.Unlock()
		}(h)
	}
	wg.Wait()
	return result
}

func absPath(p string) string {
	abs, err := os.Getwd()
	if err != nil {
		return p
	}
	if p == "" {
		return abs
	}
	if p[0] == '/' {
		return p
	}
	return abs + "/" + p
}
