package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Options 是命令行选项。
type Options struct {
	JSON    bool
	Hash    bool
	Deep    bool
	Verbose bool
}

// detectFormat 通过文件头判断格式。
func detectFormat(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return "unknown"
	}
	defer f.Close()
	buf := make([]byte, 16)
	n, err := f.Read(buf)
	if err != nil || n < 8 {
		return "unknown"
	}
	if string(buf[:4]) == "GGUF" {
		return "gguf"
	}
	// safetensors: 前 8 字节为头部长度, 第 9 字节应为 '{'
	hdrSize := uint64(buf[0]) | uint64(buf[1])<<8 | uint64(buf[2])<<16 |
		uint64(buf[3])<<24 | uint64(buf[4])<<32 | uint64(buf[5])<<40 |
		uint64(buf[6])<<48 | uint64(buf[7])<<56
	if hdrSize >= 2 && hdrSize < stMaxHeaderSize && buf[8] == '{' {
		return "safetensors"
	}
	return "unknown"
}

// checkFile 检查单个模型文件。
func checkFile(path string, opts Options) *FileReport {
	format := detectFormat(path)
	var rep *FileReport
	switch format {
	case "gguf":
		rep = parseGGUF(path, opts)
	case "safetensors":
		rep = parseSafetensors(path, opts)
	default:
		rep = &FileReport{
			Path:   path,
			Format: "unknown",
			Checks: []CheckItem{{
				Name:   "格式识别",
				Status: "fail",
				Detail: "无法识别的文件格式(支持 GGUF 与 safetensors)",
			}},
			OK: false,
		}
		if fi, err := os.Stat(path); err == nil {
			rep.SizeBytes = fi.Size()
		}
		return rep
	}

	if opts.Verbose {
		fillVerbose(rep)
	}
	if opts.Hash || opts.Deep {
		if opts.Hash {
			sum, err := sha256File(path)
			if err != nil {
				rep.Checks = append(rep.Checks, CheckItem{Name: "SHA256", Status: "fail", Detail: err.Error()})
				rep.OK = false
			} else {
				rep.SHA256 = sum
			}
		}
		if opts.Deep {
			if err := deepRead(path); err != nil {
				rep.Checks = append(rep.Checks, CheckItem{Name: "深度读取", Status: "fail", Detail: err.Error()})
				rep.OK = false
			} else {
				rep.Checks = append(rep.Checks, CheckItem{Name: "深度读取", Status: "pass", Detail: "全部字节可读"})
			}
		}
	}
	return rep
}

// fillVerbose 填充 -v 模式下的张量明细与元数据。
func fillVerbose(rep *FileReport) {
	if rep.stFile != nil {
		for _, t := range rep.stFile.tensors {
			shape := t.Shape
			if shape == nil {
				shape = []uint64{}
			}
			rep.Tensors = append(rep.Tensors, TensorEntry{
				Name: t.Name, Shape: shape, Type: t.Dtype,
				Bytes: t.Bytes, Offset: t.Begin,
			})
		}
		sort.Slice(rep.Tensors, func(i, j int) bool { return rep.Tensors[i].Offset < rep.Tensors[j].Offset })
		if len(rep.stFile.metadata) > 0 {
			rep.Metadata = make(map[string]any, len(rep.stFile.metadata))
			for k, v := range rep.stFile.metadata {
				rep.Metadata["__metadata__."+k] = v
			}
		}
		return
	}
	if rep.Format == "gguf" {
		tensors, meta := dumpGGUFHead(rep.Path)
		rep.Tensors = tensors
		rep.Metadata = meta
	}
}

// dumpGGUFHead 重新解析 GGUF 头部, 仅用于 -v 输出。
func dumpGGUFHead(path string) ([]TensorEntry, map[string]any) {
	g, err := openGGUF(path)
	if err != nil {
		return nil, nil
	}
	defer g.close()
	// 复用解析流程但只取头部信息: 直接调用完整解析太重, 这里做轻量解析
	if _, err := g.readAt(4); err != nil {
		return nil, nil
	}
	version, err := g.u32()
	if err != nil || (version != 2 && version != 3) {
		return nil, nil
	}
	nTensors, err := g.u64()
	if err != nil || nTensors > ggufMaxTensorCount {
		return nil, nil
	}
	nKV, err := g.u64()
	if err != nil || nKV > ggufMaxKVCount {
		return nil, nil
	}
	meta := make(map[string]any)
	for i := uint64(0); i < nKV; i++ {
		key, err := g.str()
		if err != nil {
			break
		}
		val, err := g.readMeta(0)
		if err != nil {
			break
		}
		meta[key] = metaToAny(val)
	}
	var tensors []TensorEntry
	for i := uint64(0); i < nTensors; i++ {
		name, err := g.str()
		if err != nil {
			break
		}
		nd, err := g.u32()
		if err != nil || nd > 64 {
			break
		}
		dims := make([]uint64, nd)
		ok := true
		for j := uint32(0); j < nd; j++ {
			if dims[j], err = g.u64(); err != nil {
				ok = false
				break
			}
		}
		if !ok {
			break
		}
		tid, err := g.u32()
		if err != nil {
			break
		}
		offset, err := g.u64()
		if err != nil {
			break
		}
		typeName := ggmlTypeName(tid)
		if typeName == "" {
			typeName = fmt.Sprintf("unknown(%d)", tid)
		}
		var size uint64
		if info, known := ggmlTypes[tid]; known {
			elems := uint64(1)
			for _, d := range dims {
				elems *= d
			}
			size = elems / info.BlckSize * info.TypeSize
		}
		tensors = append(tensors, TensorEntry{Name: name, Shape: dims, Type: typeName, Bytes: size, Offset: offset})
	}
	if tensors == nil {
		tensors = []TensorEntry{}
	}
	return tensors, meta
}

// metaToAny 将元数据值转为可 JSON 序列化的形式(大数组截断显示)。
func metaToAny(m *ggufMeta) any {
	switch m.Type {
	case ggufMetaUint8, ggufMetaUint16, ggufMetaUint32, ggufMetaUint64:
		return m.U
	case ggufMetaInt8, ggufMetaInt16, ggufMetaInt32, ggufMetaInt64:
		return m.I
	case ggufMetaFloat32, ggufMetaFloat64:
		return clampF32(m.F)
	case ggufMetaBool:
		return m.B
	case ggufMetaString:
		if len(m.S) > 200 {
			return m.S[:200] + "..."
		}
		return m.S
	case ggufMetaArray:
		if m.Skipped {
			return fmt.Sprintf("<数组, %d 个元素, 内容省略>", m.ArrLen)
		}
		const maxShow = 16
		arr := make([]any, 0, min(len(m.Items), maxShow+1))
		for i := range m.Items {
			if i >= maxShow {
				arr = append(arr, fmt.Sprintf("<...另有 %d 项>", len(m.Items)-maxShow))
				break
			}
			arr = append(arr, metaToAny(&m.Items[i]))
		}
		return arr
	}
	return nil
}

// checkDirectory 检查目录下的所有模型文件(支持多分片模型)。
func checkDirectory(dir string, opts Options) *DirReport {
	dr := &DirReport{Path: dir}
	var checks []CheckItem
	add := func(name, status, detail string) {
		checks = append(checks, CheckItem{Name: name, Status: status, Detail: detail})
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		add("读取目录", "fail", err.Error())
		dr.Checks = checks
		dr.OK = false
		return dr
	}

	var ggufFiles, stFiles []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		lower := strings.ToLower(name)
		switch {
		case strings.HasSuffix(lower, ".gguf"):
			ggufFiles = append(ggufFiles, filepath.Join(dir, name))
		case strings.HasSuffix(lower, ".safetensors"):
			stFiles = append(stFiles, filepath.Join(dir, name))
		}
	}
	sort.Strings(ggufFiles)
	sort.Strings(stFiles)

	if len(ggufFiles) == 0 && len(stFiles) == 0 {
		add("模型文件", "fail", "目录中没有找到 .gguf 或 .safetensors 文件")
		dr.Checks = checks
		dr.OK = false
		return dr
	}
	dr.OK = true

	// ---- GGUF 分片完整性 ----
	groups := make(map[string][]string) // 前缀 -> 文件列表
	if len(ggufFiles) > 0 {
		for _, p := range ggufFiles {
			if no, total, ok := ggufShardInfo(filepath.Base(p)); ok {
				key := strings.TrimSuffix(filepath.Base(p), fmt.Sprintf("-%05d-of-%05d.gguf", no, total))
				groups[key] = append(groups[key], p)
			}
		}
		shardOK := true
		for prefix, files := range groups {
			// 解析每个分片的编号
			shardNums := make(map[int]string)
			total := 0
			for _, p := range files {
				no, t, ok := ggufShardInfo(filepath.Base(p))
				if !ok {
					continue
				}
				if total == 0 {
					total = t
				} else if t != total {
					add("GGUF 分片", "fail", fmt.Sprintf("分片组 %s 的总分片数不一致", prefix))
					shardOK = false
				}
				shardNums[no] = p
			}
			missing := []int{}
			for i := 1; i <= total; i++ {
				if _, ok := shardNums[i]; !ok {
					missing = append(missing, i)
				}
			}
			if len(missing) > 0 {
				shardOK = false
				numStrs := make([]string, len(missing))
				for i, m := range missing {
					numStrs[i] = fmt.Sprintf("%05d", m)
				}
				add("GGUF 分片", "fail", fmt.Sprintf("分片组 %s 共声明 %d 片, 缺少: %s", prefix, total, strings.Join(numStrs, ", ")))
			} else {
				add("GGUF 分片", "pass", fmt.Sprintf("分片组 %s: %d/%d 片齐全", prefix, len(files), total))
			}
		}
		if !shardOK {
			dr.OK = false
		}
	}

	// ---- safetensors index 交叉校验 ----
	type stIndexData struct {
		TotalSize int64
		WeightMap map[string]string
	}
	var stIndex *stIndexData
	if len(stFiles) > 0 {
		indexPath := filepath.Join(dir, "model.safetensors.index.json")
		if _, err := os.Stat(indexPath); err == nil {
			data, err := os.ReadFile(indexPath)
			if err != nil {
				add("index 文件", "fail", err.Error())
			} else {
				var idx struct {
					Metadata struct {
						TotalSize int64 `json:"total_size"`
					} `json:"metadata"`
					WeightMap map[string]string `json:"weight_map"`
				}
				if err := json.Unmarshal(data, &idx); err != nil {
					add("index 文件", "fail", fmt.Sprintf("JSON 解析失败: %v", err))
				} else {
					stIndex = &stIndexData{TotalSize: idx.Metadata.TotalSize, WeightMap: idx.WeightMap}
					// 引用的分片文件是否都存在
					missingFiles := make(map[string]int)
					for _, f := range idx.WeightMap {
						if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
							missingFiles[f]++
						}
					}
					if len(missingFiles) > 0 {
						var names []string
						for f := range missingFiles {
							names = append(names, f)
						}
						sort.Strings(names)
						add("index 文件", "fail", fmt.Sprintf("weight_map 引用的文件缺失: %s", strings.Join(names, ", ")))
					} else {
						add("index 文件", "pass", fmt.Sprintf("weight_map 引用的 %d 个分片文件均存在", len(idx.WeightMap)))
					}
				}
			}
		} else if len(stFiles) > 1 {
			add("index 文件", "warn", "存在多个 safetensors 分片但缺少 model.safetensors.index.json")
		}
	}

	// ---- 逐个文件检查 ----
	allFiles := append(append([]string{}, ggufFiles...), stFiles...)
	for _, p := range allFiles {
		rep := checkFile(p, opts)
		dr.Files = append(dr.Files, rep)
		dr.Total.FileCount++
		dr.Total.SizeBytes += rep.SizeBytes
		if rep.Model != nil {
			dr.Total.Params += rep.Model.Params
			dr.Total.WeightBytes += rep.Model.WeightBytes
		}
		if !rep.OK {
			dr.OK = false
		}
	}

	// ---- GGUF 分片元数据交叉校验 ----
	if len(groups) > 0 {
		repByPath := make(map[string]*FileReport, len(dr.Files))
		for _, r := range dr.Files {
			repByPath[r.Path] = r
		}
		for prefix, files := range groups {
			declaredTotal := 0
			sumTensors := 0
			declaredTensorTotal := int64(-1)
			nos := make(map[int64]int)
			for _, p := range files {
				_, t, ok := ggufShardInfo(filepath.Base(p))
				if ok && declaredTotal == 0 {
					declaredTotal = t
				}
				rep := repByPath[p]
				if rep == nil {
					continue
				}
				sumTensors += rep.tensorCount
				if rep.Model != nil && rep.Model.ShardCount > 0 {
					if declaredTotal > 0 && rep.Model.ShardCount != int64(declaredTotal) {
						add("GGUF 分片", "fail", fmt.Sprintf("分片组 %s: %s 声明 split.count=%d, 与文件名的总分片数 %d 不一致",
							prefix, filepath.Base(p), rep.Model.ShardCount, declaredTotal))
						dr.OK = false
					}
					nos[rep.Model.ShardNo]++
				}
				if rep.shardTensorCount > 0 {
					if declaredTensorTotal < 0 {
						declaredTensorTotal = rep.shardTensorCount
					} else if declaredTensorTotal != rep.shardTensorCount {
						add("GGUF 分片", "fail", fmt.Sprintf("分片组 %s: 各分片的 split.tensors.count 不一致", prefix))
						dr.OK = false
					}
				}
			}
			if declaredTensorTotal >= 0 {
				if int64(sumTensors) != declaredTensorTotal {
					add("GGUF 分片", "fail", fmt.Sprintf("分片组 %s: split.tensors.count 声明共 %d 个张量, 各分片实际合计 %d 个(分片缺失或损坏)",
						prefix, declaredTensorTotal, sumTensors))
					dr.OK = false
				} else {
					add("GGUF 分片", "pass", fmt.Sprintf("分片组 %s: 张量总数与 split.tensors.count 一致 (%d)", prefix, declaredTensorTotal))
				}
			}
			for no, c := range nos {
				if c > 1 {
					add("GGUF 分片", "fail", fmt.Sprintf("分片组 %s: split.no=%d 出现在多个文件中", prefix, no))
					dr.OK = false
				}
			}
		}
	}

	// ---- safetensors index total_size 交叉校验 ----
	if stIndex != nil && stIndex.TotalSize > 0 {
		repByPath := make(map[string]*FileReport, len(dr.Files))
		for _, r := range dr.Files {
			repByPath[r.Path] = r
		}
		var sumWeightBytes uint64
		for _, p := range stFiles {
			if rep := repByPath[p]; rep != nil && rep.Model != nil {
				sumWeightBytes += rep.Model.WeightBytes
			}
		}
		if int64(sumWeightBytes) != stIndex.TotalSize {
			add("index 文件", "warn", fmt.Sprintf("total_size 声明 %d 字节, 各分片权重合计 %d 字节, 不一致",
				stIndex.TotalSize, sumWeightBytes))
		} else {
			add("index 文件", "pass", fmt.Sprintf("total_size 与各分片权重合计一致 (%s)", formatBytes(int64(sumWeightBytes))))
		}
	}

	dr.Checks = checks
	if dr.OK {
		add("总体", "pass", fmt.Sprintf("%d 个文件全部通过检查", dr.Total.FileCount))
	} else {
		add("总体", "fail", "存在未通过检查的文件, 详见各文件报告")
	}
	dr.OK = dr.OK && allPass(checks)
	return dr
}

// deepRead 完整读取文件, 验证所有字节可读(检测 IO 错误/稀疏文件问题)。
func deepRead(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return err
	}
	buf := make([]byte, 1<<20)
	var total int64
	for {
		n, rerr := f.Read(buf)
		total += int64(n)
		if rerr != nil {
			if errors.Is(rerr, io.EOF) {
				break
			}
			return fmt.Errorf("读取到偏移 %d 时出错: %w", total, rerr)
		}
	}
	if total != fi.Size() {
		return fmt.Errorf("读取字节数 %d 与文件大小 %d 不符", total, fi.Size())
	}
	return nil
}
