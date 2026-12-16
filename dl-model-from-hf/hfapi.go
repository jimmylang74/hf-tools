package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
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
}

// FileEntry 是 /api/models/<repo>/tree/main 返回的单个文件。
type FileEntry struct {
	Repo string `json:"-"` // 所属仓库, 由 listFiles 填充
	Type string `json:"type"`
	Path string `json:"path"`
	Size int64  `json:"size"`
	LFS  *struct {
		Size int64 `json:"size"`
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
	path := "/api/models?search=" + url.QueryEscape(query) +
		"&limit=" + fmt.Sprintf("%d", limit) +
		"&sort=downloads&direction=-1"
	if err := c.get(path, &hits); err != nil {
		return nil, err
	}
	return hits, nil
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
