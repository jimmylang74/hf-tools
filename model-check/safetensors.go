package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
)

const (
	stMaxHeaderSize = 128 << 20 // 头部上限(官方实现约 100MB, 留些余量)
)

// stTensor 是一个 safetensors 张量的头部信息。
type stTensor struct {
	Name   string
	Dtype  string
	Shape  []uint64
	Elems  uint64
	Begin  uint64 // 数据区内偏移
	End    uint64
	Bytes  uint64 // End - Begin
	Pack   uint64 // 逻辑参数打包倍数(如 GPTQ 4bit 打包在 int32 中为 8)
	Params uint64 // 逻辑参数数 = Elems * Pack
}

// stFile 是一个已解析的 safetensors 文件。
type stFile struct {
	path       string
	size       int64
	headerSize int64
	dataStart  int64 // 8 + headerSize
	tensors    []stTensor
	metadata   map[string]string
	maxEnd     uint64
}

type stTensorInfo struct {
	Dtype       string   `json:"dtype"`
	Shape       []uint64 `json:"shape"`
	DataOffsets []uint64 `json:"data_offsets"`
}

// parseSafetensors 解析 safetensors 文件并执行完整性检查。
func parseSafetensors(path string, opts Options) *FileReport {
	rep := &FileReport{Path: path, Format: "safetensors"}
	var checks []CheckItem
	add := func(name, status, detail string) {
		checks = append(checks, CheckItem{Name: name, Status: status, Detail: detail})
	}
	finish := func(ok bool) *FileReport {
		rep.Checks = checks
		rep.OK = ok && allPass(checks)
		return rep
	}

	fi, err := os.Stat(path)
	if err != nil {
		add("打开文件", "fail", err.Error())
		return finish(false)
	}
	f, err := os.Open(path)
	if err != nil {
		add("打开文件", "fail", err.Error())
		return finish(false)
	}
	defer f.Close()
	size := fi.Size()
	st := &stFile{path: path, size: size, metadata: make(map[string]string)}
	rep.SizeBytes = size

	readAt := func(off, n int64) ([]byte, error) {
		if off < 0 || n < 0 || off+n > size {
			return nil, fmt.Errorf("读取越界: 偏移 %d 处需要 %d 字节, 文件仅 %d 字节(文件可能被截断)", off, n, size)
		}
		buf := make([]byte, n)
		if _, err := f.ReadAt(buf, off); err != nil {
			return nil, err
		}
		return buf, nil
	}

	// ---- 头部长度 ----
	if size < 8 {
		add("文件头", "fail", "文件过小, 不足 8 字节")
		return finish(false)
	}
	hb, err := readAt(0, 8)
	if err != nil {
		add("文件头", "fail", err.Error())
		return finish(false)
	}
	headerSize := int64(binary.LittleEndian.Uint64(hb))
	if headerSize < 2 || headerSize > stMaxHeaderSize {
		add("文件头", "fail", fmt.Sprintf("头部长度 %d 异常(应在 2 ~ %d 之间), 文件可能不是 safetensors 格式或已损坏", headerSize, stMaxHeaderSize))
		return finish(false)
	}
	st.headerSize = headerSize
	st.dataStart = 8 + headerSize

	// ---- 头部 JSON ----
	hdr, err := readAt(8, headerSize)
	if err != nil {
		add("文件头", "fail", err.Error())
		return finish(false)
	}
	if hdr[0] != '{' {
		add("文件头", "fail", fmt.Sprintf("头部未以 '{' 开头(实际 %q), 文件可能不是 safetensors 格式", string(hdr[:min(16, len(hdr))])))
		return finish(false)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(hdr, &raw); err != nil {
		add("头部 JSON", "fail", fmt.Sprintf("JSON 解析失败: %v", err))
		return finish(false)
	}
	add("文件头", "pass", fmt.Sprintf("头部长度 %d 字节", headerSize))

	// ---- 张量信息 ----
	dataSize := size - st.dataStart
	if dataSize < 0 {
		add("数据区", "fail", fmt.Sprintf("头部声明长度 %d 超过文件大小 %d (文件被截断?)", headerSize, size))
		return finish(false)
	}

	unknownDtypes := make(map[string]int)
	for name, v := range raw {
		if name == "__metadata__" {
			var md map[string]string
			if err := json.Unmarshal(v, &md); err == nil {
				st.metadata = md
			} else {
				add("元数据", "warn", "__metadata__ 解析失败, 已忽略")
			}
			continue
		}
		var ti stTensorInfo
		if err := json.Unmarshal(v, &ti); err != nil {
			add("张量信息", "fail", fmt.Sprintf("张量 %q 信息解析失败: %v", name, err))
			return finish(false)
		}
		if ti.Dtype == "" {
			add("张量信息", "fail", fmt.Sprintf("张量 %q 缺少 dtype 字段", name))
			return finish(false)
		}
		bits, known := stDtypeBits[ti.Dtype]
		if !known {
			unknownDtypes[ti.Dtype]++
			continue // 无法计算大小, 跳过大小的精确校验
		}
		if len(ti.DataOffsets) != 2 {
			add("张量信息", "fail", fmt.Sprintf("张量 %q 的 data_offsets 应为 2 个元素, 实际 %d 个", name, len(ti.DataOffsets)))
			return finish(false)
		}
		begin, end := ti.DataOffsets[0], ti.DataOffsets[1]
		if end < begin {
			add("张量信息", "fail", fmt.Sprintf("张量 %q 的 data_offsets [%d, %d) 起止颠倒", name, begin, end))
			return finish(false)
		}
		elems := uint64(1)
		overflow := false
		for _, d := range ti.Shape {
			if d > 1 {
				if elems > math.MaxUint64/d {
					overflow = true
					break
				}
				elems *= d
			}
		}
		if overflow {
			add("张量信息", "fail", fmt.Sprintf("张量 %q 元素数溢出", name))
			return finish(false)
		}
		// 期望字节数(子字节类型向上取整)
		expectBytes := (elems*uint64(bits) + 7) / 8
		t := stTensor{
			Name: name, Dtype: ti.Dtype, Shape: ti.Shape, Elems: elems,
			Begin: begin, End: end, Bytes: end - begin,
		}
		t.Pack, t.Params = logicalParams(name, ti.Dtype, elems)
		if expectBytes != t.Bytes {
			add("张量信息", "warn", fmt.Sprintf("张量 %q (%s, shape=%v) 声明字节数 %d 与按 shape 计算的 %d 不一致",
				name, ti.Dtype, ti.Shape, t.Bytes, expectBytes))
		}
		st.tensors = append(st.tensors, t)
		if end > st.maxEnd {
			st.maxEnd = end
		}
	}

	if len(unknownDtypes) > 0 {
		var names []string
		for d, n := range unknownDtypes {
			names = append(names, fmt.Sprintf("%s×%d", d, n))
		}
		sort.Strings(names)
		add("张量信息", "warn", "存在未知 dtype: "+strings.Join(names, ", ")+", 相应张量未纳入大小/参数统计")
	} else {
		add("张量信息", "pass", fmt.Sprintf("%d 个张量", len(st.tensors)))
	}

	// ---- 数据区校验 ----
	if st.maxEnd > uint64(dataSize) {
		add("数据区", "fail", fmt.Sprintf("张量数据最大偏移 %d 超出数据区大小 %d 字节 (文件被截断, 缺少 %d 字节)",
			st.maxEnd, dataSize, st.maxEnd-uint64(dataSize)))
	} else {
		trailing := uint64(dataSize) - st.maxEnd
		if trailing > 0 {
			add("数据区", "warn", fmt.Sprintf("数据区末尾有 %d 字节未被任何张量引用", trailing))
		} else {
			add("数据区", "pass", fmt.Sprintf("数据区 %s, 所有张量偏移均在文件范围内", formatBytes(int64(dataSize))))
		}
	}

	// ---- 偏移重叠检查 ----
	sorted := make([]stTensor, len(st.tensors))
	copy(sorted, st.tensors)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Begin < sorted[j].Begin })
	overlaps := 0
	for i := 1; i < len(sorted); i++ {
		if sorted[i].Begin < sorted[i-1].End {
			overlaps++
			if overlaps == 1 {
				add("偏移重叠", "warn", fmt.Sprintf("张量 %q 与 %q 的数据区重叠(可能是共享权重或文件损坏)", sorted[i-1].Name, sorted[i].Name))
			}
		}
	}
	if overlaps > 1 {
		add("偏移重叠", "warn", fmt.Sprintf("另有 %d 对张量数据区重叠", overlaps-1))
	} else if overlaps == 0 && len(sorted) > 1 {
		add("偏移重叠", "pass", "无重叠")
	}

	// ---- 汇总 ----
	var params, weightBytes uint64
	estimated := false
	statMap := make(map[string]*TypeStat)
	var breakdownPtrs []*TypeStat
	for _, t := range st.tensors {
		params += t.Params
		weightBytes += t.Bytes
		if t.Pack > 1 {
			estimated = true
		}
		stt := statMap[t.Dtype]
		if stt == nil {
			stt = &TypeStat{Type: t.Dtype}
			statMap[t.Dtype] = stt
			breakdownPtrs = append(breakdownPtrs, stt)
		}
		stt.Tensors++
		stt.Elements += t.Elems
		stt.Bytes += t.Bytes
	}
	sort.SliceStable(breakdownPtrs, func(i, j int) bool { return breakdownPtrs[i].Bytes > breakdownPtrs[j].Bytes })

	quant := &QuantInfo{Breakdown: nil}
	for _, stt := range breakdownPtrs {
		quant.Breakdown = append(quant.Breakdown, *stt)
	}
	method := detectQuantMethod(st.tensors, st.metadata)
	quant.Method = method
	if method != "" {
		quant.Primary = method
	} else if len(quant.Breakdown) > 0 {
		// 无量化特征时, 主类型即多数权重类型
		quant.Primary = quant.Breakdown[0].Type
	}

	model := &ModelMeta{
		Params:          params,
		ParamsEstimated: estimated,
		WeightBytes:     weightBytes,
		Extra:           make(map[string]any),
	}
	for k, v := range st.metadata {
		model.Extra["__metadata__."+k] = v
	}
	if params > 0 && weightBytes > 0 {
		model.BitsPerWeight = float64(weightBytes) * 8 / float64(params)
	}

	rep.Model = model
	rep.Quantization = quant
	rep.stFile = st
	rep.tensorCount = len(st.tensors)
	return finish(true)
}

// logicalParams 返回 (打包倍数, 逻辑参数数)。
// 针对常见量化格式的打包方式做启发式估算:
//   - GPTQ/AWQ: qweight 为 int32, 每个 int32 打包 8 个 4bit 权重
//   - bitsandbytes: NF4/FP4 权重以 uint8 存储, 每字节省 2 个 4bit 权重
//   - compressed-tensors: weight_packed 按 int32/uint8 打包
func logicalParams(name, dtype string, elems uint64) (pack, params uint64) {
	lower := strings.ToLower(name)
	switch {
	case strings.Contains(lower, "qweight") && (dtype == "I32" || dtype == "U32"):
		return 8, elems * 8
	case strings.Contains(lower, "weight_packed") && (dtype == "I32" || dtype == "U32"):
		return 8, elems * 8
	case strings.Contains(lower, "weight_packed") && (dtype == "U8" || dtype == "I8"):
		return 2, elems * 2
	case (dtype == "U8" || dtype == "I8") && (strings.Contains(lower, "nf4") || strings.Contains(lower, "fp4")):
		return 2, elems * 2
	}
	return 1, elems
}

// detectQuantMethod 基于张量命名/dtype 启发式识别量化方法。
func detectQuantMethod(tensors []stTensor, metadata map[string]string) string {
	var found []string
	has := func(substr string) bool {
		for _, t := range tensors {
			if strings.Contains(strings.ToLower(t.Name), substr) {
				return true
			}
		}
		return false
	}
	hasDtype := func(dt string) bool {
		for _, t := range tensors {
			if t.Dtype == dt {
				return true
			}
		}
		return false
	}
	hasAnyFP8 := false
	for _, t := range tensors {
		if fp8Dtypes[t.Dtype] {
			hasAnyFP8 = true
			break
		}
	}

	switch {
	case has("qweight"):
		if has("g_idx") {
			found = append(found, "GPTQ (4bit)")
		} else {
			found = append(found, "AWQ/GPTQ (4bit)")
		}
	case has("quant_state") || has("nf4") || has("fp4") || (hasAnyFP8 && has("absmax")):
		found = append(found, "bitsandbytes (NF4/FP4/INT8)")
	case has("weight_packed"):
		found = append(found, "compressed-tensors (低位宽打包)")
	}
	if hasAnyFP8 {
		found = append(found, "FP8")
	}
	if hasDtype("F4") || hasDtype("F6_E2M3") || hasDtype("F6_E3M2") {
		found = append(found, "MXFP4/MXFP6")
	}
	return strings.Join(found, " + ")
}
