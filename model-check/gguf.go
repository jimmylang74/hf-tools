package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"regexp"
	"sort"
	"strings"
)

// GGUF 元数据类型 (gguf_metadata_value_type)
const (
	ggufMetaUint8   = 0
	ggufMetaInt8    = 1
	ggufMetaUint16  = 2
	ggufMetaInt16   = 3
	ggufMetaUint32  = 4
	ggufMetaInt32   = 5
	ggufMetaFloat32 = 6
	ggufMetaBool    = 7
	ggufMetaString  = 8
	ggufMetaArray   = 9
	ggufMetaUint64  = 10
	ggufMetaInt64   = 11
	ggufMetaFloat64 = 12
)

const (
	ggufDefaultAlignment = 32
	ggufMaxDims          = 4
	ggufMaxTensorCount   = 1 << 24 // 合理性上限, 超过视为损坏
	ggufMaxKVCount       = 1 << 20
	ggufMaxStrLen        = 1 << 30 // 单个字符串长度上限
	ggufSkipArrayElems   = 512     // 超过该长度的字符串数组不展开(仅记录长度)
)

// ggufMeta 是一个元数据值。
type ggufMeta struct {
	Type    uint32
	U       uint64
	I       int64
	F       float64
	S       string
	B       bool
	Items   []ggufMeta
	ArrLen  uint64 // 数组元素数(未展开时)
	Skipped bool   // 大数组未展开读取内容
}

func (m *ggufMeta) asUint() (uint64, bool) {
	switch m.Type {
	case ggufMetaUint8, ggufMetaUint16, ggufMetaUint32, ggufMetaUint64:
		return m.U, true
	case ggufMetaInt8, ggufMetaInt16, ggufMetaInt32, ggufMetaInt64:
		if m.I >= 0 {
			return uint64(m.I), true
		}
	case ggufMetaBool:
		if m.B {
			return 1, true
		}
	}
	return 0, false
}

func (m *ggufMeta) asInt() (int64, bool) {
	switch m.Type {
	case ggufMetaUint8, ggufMetaUint16, ggufMetaUint32, ggufMetaUint64:
		if m.U <= math.MaxInt64 {
			return int64(m.U), true
		}
	case ggufMetaInt8, ggufMetaInt16, ggufMetaInt32, ggufMetaInt64:
		return m.I, true
	}
	return 0, false
}

func (m *ggufMeta) asStr() (string, bool) {
	if m.Type == ggufMetaString {
		return m.S, true
	}
	return "", false
}

// ggufTensor 是一个张量的头部信息。
type ggufTensor struct {
	Name      string
	Dims      []uint64
	Elems     uint64
	Type      uint32
	TypeName  string
	Offset    uint64 // 相对数据区起点
	Size      uint64 // 按类型表计算的字节数
	SizeKnown bool
}

// ggufFile 是一个已解析的 GGUF 文件。
type ggufFile struct {
	path        string
	f           *os.File
	pos         int64
	size        int64
	version     uint32
	alignment   uint64
	nTensors    uint64
	nKV         uint64
	tensors     []ggufTensor
	meta        map[string]*ggufMeta
	dataStart   int64 // 数据区在文件中的起始偏移
	expectedEnd int64 // 按头部声明推算的数据区结束偏移
	params      uint64
	unknownType map[uint32]int
	bigEndian   bool
}

// ggufReadError 表示读取越界(文件截断或头部声明异常)。
type ggufReadError struct {
	need int64
	pos  int64
	size int64
}

func (e *ggufReadError) Error() string {
	return fmt.Sprintf("读取越界: 偏移 %d 处需要 %d 字节, 文件仅 %d 字节(文件可能被截断)", e.pos, e.need, e.size)
}

func openGGUF(path string) (*ggufFile, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	return &ggufFile{
		path:        path,
		f:           f,
		size:        fi.Size(),
		meta:        make(map[string]*ggufMeta),
		unknownType: make(map[uint32]int),
	}, nil
}

func (g *ggufFile) close() {
	if g.f != nil {
		g.f.Close()
	}
}

func (g *ggufFile) readAt(n int64) ([]byte, error) {
	if n < 0 {
		return nil, &ggufReadError{need: n, pos: g.pos, size: g.size}
	}
	if g.pos+n > g.size {
		return nil, &ggufReadError{need: n, pos: g.pos, size: g.size}
	}
	buf := make([]byte, n)
	rn, err := g.f.ReadAt(buf, g.pos)
	g.pos += int64(rn)
	if err != nil {
		return nil, err
	}
	return buf, nil
}

func (g *ggufFile) u32() (uint32, error) {
	b, err := g.readAt(4)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b), nil
}

func (g *ggufFile) u64() (uint64, error) {
	b, err := g.readAt(8)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b), nil
}

func (g *ggufFile) str() (string, error) {
	n, err := g.u64()
	if err != nil {
		return "", err
	}
	if n > ggufMaxStrLen {
		return "", fmt.Errorf("字符串长度异常: %d (偏移 %d), 文件可能损坏", n, g.pos-8)
	}
	if n == 0 {
		return "", nil
	}
	b, err := g.readAt(int64(n))
	if err != nil {
		return "", err
	}
	return string(b), nil
}

// skipBytes 向前跳过 n 字节(用于跳过大数组内容)。
func (g *ggufFile) skipBytes(n int64) error {
	if g.pos+n > g.size {
		return &ggufReadError{need: n, pos: g.pos, size: g.size}
	}
	g.pos += n
	return nil
}

// readMeta 读取一个带类型前缀的元数据值。
func (g *ggufFile) readMeta(depth int) (*ggufMeta, error) {
	vt, err := g.u32()
	if err != nil {
		return nil, err
	}
	return g.readMetaValue(depth, vt)
}

// readMetaValue 读取指定类型的值(不带类型前缀; 数组元素复用此函数)。
func (g *ggufFile) readMetaValue(depth int, vt uint32) (*ggufMeta, error) {
	m := &ggufMeta{Type: vt}
	switch vt {
	case ggufMetaUint8:
		b, err := g.readAt(1)
		if err != nil {
			return nil, err
		}
		m.U = uint64(b[0])
	case ggufMetaInt8:
		b, err := g.readAt(1)
		if err != nil {
			return nil, err
		}
		m.I = int64(int8(b[0]))
	case ggufMetaUint16:
		b, err := g.readAt(2)
		if err != nil {
			return nil, err
		}
		m.U = uint64(binary.LittleEndian.Uint16(b))
	case ggufMetaInt16:
		b, err := g.readAt(2)
		if err != nil {
			return nil, err
		}
		m.I = int64(int16(binary.LittleEndian.Uint16(b)))
	case ggufMetaUint32:
		v, err := g.u32()
		if err != nil {
			return nil, err
		}
		m.U = uint64(v)
	case ggufMetaInt32:
		v, err := g.u32()
		if err != nil {
			return nil, err
		}
		m.I = int64(int32(v))
	case ggufMetaFloat32:
		v, err := g.u32()
		if err != nil {
			return nil, err
		}
		m.F = float64(math.Float32frombits(v))
	case ggufMetaBool:
		b, err := g.readAt(1)
		if err != nil {
			return nil, err
		}
		m.B = b[0] != 0
	case ggufMetaUint64:
		v, err := g.u64()
		if err != nil {
			return nil, err
		}
		m.U = v
	case ggufMetaInt64:
		v, err := g.u64()
		if err != nil {
			return nil, err
		}
		m.I = int64(v)
	case ggufMetaFloat64:
		v, err := g.u64()
		if err != nil {
			return nil, err
		}
		m.F = math.Float64frombits(v)
	case ggufMetaString:
		s, err := g.str()
		if err != nil {
			return nil, err
		}
		m.S = s
	case ggufMetaArray:
		if depth > 4 {
			return nil, fmt.Errorf("元数据数组嵌套过深(偏移 %d)", g.pos)
		}
		et, err := g.u32()
		if err != nil {
			return nil, err
		}
		n, err := g.u64()
		if err != nil {
			return nil, err
		}
		// 大型字符串数组(如词表)只记录长度, 跳过内容以节省时间和内存
		if et == ggufMetaString && n > ggufSkipArrayElems {
			m.ArrLen = n
			m.Skipped = true
			for i := uint64(0); i < n; i++ {
				l, err := g.u64()
				if err != nil {
					return nil, fmt.Errorf("读取数组第 %d 个字符串长度失败: %w", i, err)
				}
				if l > ggufMaxStrLen {
					return nil, fmt.Errorf("数组第 %d 个字符串长度异常: %d", i, l)
				}
				if err := g.skipBytes(int64(l)); err != nil {
					return nil, fmt.Errorf("跳过数组第 %d 个字符串失败: %w", i, err)
				}
			}
			return m, nil
		}
		if n > ggufMaxKVCount {
			return nil, fmt.Errorf("数组长度异常: %d (偏移 %d)", n, g.pos-8)
		}
		items := make([]ggufMeta, 0, min(n, 64))
		for i := uint64(0); i < n; i++ {
			it, err := g.readMetaValue(depth+1, et)
			if err != nil {
				return nil, fmt.Errorf("读取数组 %s 第 %d 个元素失败: %w", metaTypeName(et), i, err)
			}
			items = append(items, *it)
		}
		m.Items = items
		m.ArrLen = n
	default:
		return nil, fmt.Errorf("未知元数据值类型 %d (偏移 %d)", vt, g.pos)
	}
	return m, nil
}

func metaTypeName(t uint32) string {
	switch t {
	case ggufMetaUint8:
		return "uint8"
	case ggufMetaInt8:
		return "int8"
	case ggufMetaUint16:
		return "uint16"
	case ggufMetaInt16:
		return "int16"
	case ggufMetaUint32:
		return "uint32"
	case ggufMetaInt32:
		return "int32"
	case ggufMetaFloat32:
		return "float32"
	case ggufMetaBool:
		return "bool"
	case ggufMetaString:
		return "string"
	case ggufMetaArray:
		return "array"
	case ggufMetaUint64:
		return "uint64"
	case ggufMetaInt64:
		return "int64"
	case ggufMetaFloat64:
		return "float64"
	}
	return fmt.Sprintf("type%d", t)
}

// parseGGUF 解析 GGUF 文件并执行完整性检查, 返回文件报告。
func parseGGUF(path string, opts Options) *FileReport {
	rep := &FileReport{Path: path, Format: "gguf"}
	var checks []CheckItem
	add := func(name, status, detail string) {
		checks = append(checks, CheckItem{Name: name, Status: status, Detail: detail})
	}

	g, err := openGGUF(path)
	if err != nil {
		add("打开文件", "fail", err.Error())
		rep.Checks = checks
		rep.OK = false
		return rep
	}
	defer g.close()
	rep.SizeBytes = g.size

	// ---- magic ----
	magic, err := g.readAt(4)
	if err != nil {
		add("文件头", "fail", "文件过小: "+err.Error())
		rep.Checks = checks
		rep.OK = false
		return rep
	}
	if string(magic) != "GGUF" {
		add("魔数", "fail", fmt.Sprintf("期望 'GGUF', 实际 %q", magic))
		rep.Checks = checks
		rep.OK = false
		return rep
	}
	add("魔数", "pass", "GGUF")

	// ---- version ----
	version, err := g.u32()
	if err != nil {
		add("版本号", "fail", err.Error())
		rep.Checks = checks
		rep.OK = false
		return rep
	}
	if version&0x0000FFFF == 0 {
		add("版本号", "fail", fmt.Sprintf("版本号 %d 异常, 可能是大端序文件与本工具(小端)不匹配", version))
		rep.Checks = checks
		rep.OK = false
		return rep
	}
	if version != 2 && version != 3 {
		add("版本号", "fail", fmt.Sprintf("不支持的 GGUF 版本 %d (支持 v2/v3)", version))
		rep.Checks = checks
		rep.OK = false
		return rep
	}
	g.version = version
	rep.FormatVersion = fmt.Sprintf("v%d", version)
	add("版本号", "pass", fmt.Sprintf("GGUF v%d", version))

	// ---- counts ----
	nTensors, err := g.u64()
	if err != nil {
		add("头部计数", "fail", err.Error())
		rep.Checks = checks
		rep.OK = false
		return rep
	}
	nKV, err := g.u64()
	if err != nil {
		add("头部计数", "fail", err.Error())
		rep.Checks = checks
		rep.OK = false
		return rep
	}
	if nTensors > ggufMaxTensorCount || nKV > ggufMaxKVCount {
		add("头部计数", "fail", fmt.Sprintf("计数异常: tensors=%d, kv=%d (文件可能损坏)", nTensors, nKV))
		rep.Checks = checks
		rep.OK = false
		return rep
	}
	g.nTensors = nTensors
	g.nKV = nKV

	// ---- metadata KV ----
	for i := uint64(0); i < nKV; i++ {
		key, err := g.str()
		if err != nil {
			add("元数据解析", "fail", fmt.Sprintf("第 %d 个键读取失败(偏移 %d): %v", i+1, g.pos, err))
			rep.Checks = checks
			rep.OK = false
			return rep
		}
		if key == "" {
			add("元数据解析", "fail", fmt.Sprintf("第 %d 个键为空(偏移 %d)", i+1, g.pos))
			rep.Checks = checks
			rep.OK = false
			return rep
		}
		val, err := g.readMeta(0)
		if err != nil {
			add("元数据解析", "fail", fmt.Sprintf("键 %q 解析失败: %v", key, err))
			rep.Checks = checks
			rep.OK = false
			return rep
		}
		if _, dup := g.meta[key]; dup {
			add("元数据解析", "warn", fmt.Sprintf("键 %q 重复出现", key))
		}
		g.meta[key] = val
	}
	add("元数据解析", "pass", fmt.Sprintf("%d 个键值对", nKV))

	// ---- alignment ----
	alignment := uint64(ggufDefaultAlignment)
	if v, ok := g.meta["general.alignment"]; ok {
		if u, ok := v.asUint(); ok {
			alignment = u
		} else {
			add("对齐方式", "warn", "general.alignment 类型异常, 使用默认值 32")
		}
	}
	if alignment == 0 || alignment&(alignment-1) != 0 {
		add("对齐方式", "fail", fmt.Sprintf("对齐值 %d 不是 2 的幂", alignment))
		rep.Checks = checks
		rep.OK = false
		return rep
	}
	g.alignment = alignment
	add("对齐方式", "pass", fmt.Sprintf("%d 字节", alignment))

	// ---- tensor infos ----
	tensors := make([]ggufTensor, 0, min(nTensors, 4096))
	for i := uint64(0); i < nTensors; i++ {
		name, err := g.str()
		if err != nil {
			add("张量信息", "fail", fmt.Sprintf("第 %d 个张量名读取失败(偏移 %d): %v", i+1, g.pos, err))
			rep.Checks = checks
			rep.OK = false
			return rep
		}
		nd, err := g.u32()
		if err != nil {
			add("张量信息", "fail", fmt.Sprintf("张量 %q 维度数读取失败: %v", name, err))
			rep.Checks = checks
			rep.OK = false
			return rep
		}
		if nd > 64 {
			add("张量信息", "fail", fmt.Sprintf("张量 %q 维度数异常: %d", name, nd))
			rep.Checks = checks
			rep.OK = false
			return rep
		}
		if nd > ggufMaxDims {
			add("张量信息", "warn", fmt.Sprintf("张量 %q 有 %d 个维度, 超过 GGUF 规范上限 %d", name, nd, ggufMaxDims))
		}
		dims := make([]uint64, nd)
		elems := uint64(1)
		overflow := false
		for j := uint32(0); j < nd; j++ {
			d, err := g.u64()
			if err != nil {
				add("张量信息", "fail", fmt.Sprintf("张量 %q 维度读取失败: %v", name, err))
				rep.Checks = checks
				rep.OK = false
				return rep
			}
			dims[j] = d
			if d > 1 {
				if elems > math.MaxUint64/d {
					overflow = true
				} else {
					elems *= d
				}
			}
		}
		if overflow {
			add("张量信息", "fail", fmt.Sprintf("张量 %q 元素数溢出", name))
			rep.Checks = checks
			rep.OK = false
			return rep
		}
		tid, err := g.u32()
		if err != nil {
			add("张量信息", "fail", fmt.Sprintf("张量 %q 类型读取失败: %v", name, err))
			rep.Checks = checks
			rep.OK = false
			return rep
		}
		offset, err := g.u64()
		if err != nil {
			add("张量信息", "fail", fmt.Sprintf("张量 %q 偏移读取失败: %v", name, err))
			rep.Checks = checks
			rep.OK = false
			return rep
		}

		t := ggufTensor{Name: name, Dims: dims, Elems: elems, Type: tid, Offset: offset}
		if info, ok := ggmlTypes[tid]; ok {
			t.TypeName = info.Name
			nblocks := elems / info.BlckSize
			if nd > 0 && dims[0]%info.BlckSize != 0 {
				add("张量信息", "warn", fmt.Sprintf("张量 %q (%s) 首维 %d 不是块大小 %d 的倍数", name, info.Name, dims[0], info.BlckSize))
				nblocks = (elems + info.BlckSize - 1) / info.BlckSize
			}
			if nblocks > math.MaxUint64/info.TypeSize {
				add("张量信息", "fail", fmt.Sprintf("张量 %q 字节数溢出", name))
				rep.Checks = checks
				rep.OK = false
				return rep
			}
			t.Size = nblocks * info.TypeSize
			t.SizeKnown = true
		} else {
			g.unknownType[tid]++
			add("张量信息", "warn", fmt.Sprintf("张量 %q 使用未知类型 %d, 无法计算其大小", name, tid))
		}
		if offset%alignment != 0 {
			add("张量信息", "warn", fmt.Sprintf("张量 %q 偏移 %d 不是对齐值 %d 的倍数", name, offset, alignment))
		}
		tensors = append(tensors, t)
	}
	g.tensors = tensors

	if len(g.unknownType) > 0 {
		var names []string
		for id, n := range g.unknownType {
			names = append(names, fmt.Sprintf("type%d×%d", id, n))
		}
		sort.Strings(names)
		add("未知类型", "warn", "存在未知 ggml 类型: "+strings.Join(names, ", ")+" (可能是更新格式, 大小校验已跳过)")
	} else {
		add("张量信息", "pass", fmt.Sprintf("%d 个张量", nTensors))
	}

	// ---- 数据区 ----
	dataStart := g.pos
	if nTensors > 0 {
		dataStart = alignUp(g.pos, int64(alignment))
	}
	if dataStart > g.size {
		add("数据区", "fail", fmt.Sprintf("头部结束位置 %d 超过文件大小 %d (文件被截断?)", dataStart, g.size))
		rep.Checks = checks
		rep.OK = false
		return rep
	}
	g.dataStart = dataStart
	dataSize := uint64(g.size - dataStart)

	// 越界检查: 每个已知大小的张量都必须完整落在文件内
	outOfBounds := 0
	for _, t := range tensors {
		if t.SizeKnown && (t.Offset > dataSize || t.Size > dataSize-t.Offset) {
			outOfBounds++
			if outOfBounds == 1 {
				add("数据区", "fail", fmt.Sprintf("张量 %q 的数据范围 [%d, %d) 超出文件数据区 %d 字节 (文件被截断?)",
					t.Name, t.Offset, t.Offset+t.Size, dataSize))
			}
		}
	}
	if outOfBounds > 1 {
		add("数据区", "fail", fmt.Sprintf("另有 %d 个张量数据超出文件范围", outOfBounds-1))
	} else if outOfBounds == 0 {
		add("数据区", "pass", fmt.Sprintf("数据区 %s, %d 个张量均在文件范围内", formatBytes(int64(dataSize)), len(tensors)))
	}

	// 张量数据区应连续排列: 第 i 个张量的偏移 = 之前所有张量(含对齐填充)的字节数之和。
	// 存在未知类型时无法精确推算, 降级为警告。
	var expectedOffset uint64
	layoutOK := true
	for _, t := range tensors {
		if t.Offset != expectedOffset {
			layoutOK = false
			if len(g.unknownType) == 0 {
				add("数据区布局", "fail", fmt.Sprintf("张量 %q 偏移 %d, 期望 %d (数据区不连续或文件损坏)", t.Name, t.Offset, expectedOffset))
			} else {
				add("数据区布局", "warn", fmt.Sprintf("张量 %q 偏移 %d, 与按序推算的 %d 不一致(存在未知类型, 无法精确校验)", t.Name, t.Offset, expectedOffset))
			}
			break
		}
		if t.SizeKnown {
			expectedOffset += alignUp64(t.Size, alignment)
		}
	}
	if layoutOK && len(g.unknownType) == 0 {
		add("数据区布局", "pass", "张量数据连续排列")
	}

	expectedEnd := dataStart + int64(expectedOffset)
	g.expectedEnd = expectedEnd

	// ---- 文件大小校验 ----
	if len(g.unknownType) == 0 {
		if expectedEnd > g.size {
			add("文件大小", "fail", fmt.Sprintf("按头部声明需要 %d 字节, 实际只有 %d 字节, 缺少 %d 字节(文件被截断)",
				expectedEnd, g.size, expectedEnd-g.size))
		} else {
			trailing := g.size - expectedEnd
			if trailing > 0 {
				add("文件大小", "warn", fmt.Sprintf("文件末尾有 %d 字节超出声明的数据区范围", trailing))
			} else {
				add("文件大小", "pass", fmt.Sprintf("%s, 与头部声明一致", formatBytes(g.size)))
			}
		}
	}

	// ---- 分片张量交叉校验 ----
	if v, ok := g.meta["split.tensors"]; ok && v.Type == ggufMetaArray {
		have := make(map[string]bool, len(tensors))
		for _, t := range tensors {
			have[t.Name] = true
		}
		missing := 0
		for _, it := range v.Items {
			if s, ok := it.asStr(); ok && !have[s] {
				missing++
			}
		}
		if missing > 0 {
			add("分片张量", "fail", fmt.Sprintf("split.tensors 声明的张量中有 %d 个不在本文件中", missing))
		} else {
			add("分片张量", "pass", fmt.Sprintf("split.tensors 声明的 %d 个张量均存在", v.ArrLen))
		}
	}

	// ---- 参数规模统计 ----
	var params uint64
	for _, t := range tensors {
		params += t.Elems
	}
	g.params = params

	// ---- 分片信息 ----
	extra := make(map[string]any)
	model := &ModelMeta{Extra: extra}
	if v, ok := g.meta["split.no"]; ok {
		if u, ok := v.asInt(); ok {
			model.ShardNo = u
			extra["split.no"] = u
		}
	}
	if v, ok := g.meta["split.count"]; ok {
		if u, ok := v.asInt(); ok {
			model.ShardCount = u
			extra["split.count"] = u
		}
	}
	if v, ok := g.meta["split.tensors"]; ok && v.Type == ggufMetaArray {
		names := make([]string, 0, min(len(v.Items), 8))
		for i, it := range v.Items {
			if i >= 8 {
				names = append(names, fmt.Sprintf("...共 %d 个", v.ArrLen))
				break
			}
			if s, ok := it.asStr(); ok {
				names = append(names, s)
			}
		}
		extra["split.tensors"] = names
	}

	// ---- 汇总模型信息 ----
	if v, ok := g.meta["general.name"]; ok {
		if s, ok := v.asStr(); ok {
			model.Name = s
		}
	}
	arch := ""
	if v, ok := g.meta["general.architecture"]; ok {
		if s, ok := v.asStr(); ok {
			arch = s
			model.Architecture = s
		}
	}
	// 架构相关超参数: 优先 <arch>.xxx, 其次任意 *.xxx
	model.ContextLength = findArchMeta(g.meta, arch, "context_length")
	model.Layers = findArchMeta(g.meta, arch, "block_count")
	model.EmbedDim = findArchMeta(g.meta, arch, "embedding_length")
	model.FFNDim = findArchMeta(g.meta, arch, "feed_forward_length")
	if v, ok := g.meta["tokenizer.ggml.tokens"]; ok && v.Type == ggufMetaArray {
		model.VocabSize = int64(v.ArrLen)
	}

	// 量化信息
	quant := &QuantInfo{}
	var breakdownPtrs []*TypeStat
	statMap := make(map[string]*TypeStat)
	var weightBytes uint64
	for _, t := range tensors {
		key := t.TypeName
		if key == "" {
			key = fmt.Sprintf("unknown(%d)", t.Type)
		}
		st := statMap[key]
		if st == nil {
			st = &TypeStat{Type: key}
			statMap[key] = st
			breakdownPtrs = append(breakdownPtrs, st)
		}
		st.Tensors++
		st.Elements += t.Elems
		st.Bytes += t.Size
		if t.SizeKnown {
			weightBytes += t.Size
		}
	}
	// 按字节数降序
	sort.SliceStable(breakdownPtrs, func(i, j int) bool { return breakdownPtrs[i].Bytes > breakdownPtrs[j].Bytes })
	for _, st := range breakdownPtrs {
		quant.Breakdown = append(quant.Breakdown, *st)
	}

	if v, ok := g.meta["general.file_type"]; ok {
		if u64, ok := v.asUint(); ok && u64 <= math.MaxUint32 {
			u := uint32(u64)
			quant.Primary = llamaFileTypeLabel(u)
			// 交叉校验: 声明的量化类型应出现在张量类型分布中
			// (1D 张量通常保持 F32/F16 不量化, 故只查基础类型名是否存在)
			if u&llamaFtypeGuessed == 0 {
				if base := llamaFileTypeBase(u); base != "" {
					matched := false
					for _, st := range quant.Breakdown {
						if st.Type == base {
							matched = true
							break
						}
					}
					if !matched {
						add("量化类型", "warn", fmt.Sprintf(
							"general.file_type 声明 %s, 但张量类型分布中未见 %s (文件可能被重新量化或元数据有误)",
							quant.Primary, base))
					}
				}
			}
		}
	}
	if quant.Primary == "" && len(quant.Breakdown) > 0 {
		quant.Primary = quant.Breakdown[0].Type + " (按字节数最多的类型推断)"
	}

	model.Params = params
	model.WeightBytes = weightBytes
	if params > 0 && weightBytes > 0 {
		model.BitsPerWeight = float64(weightBytes) * 8 / float64(params)
	}

	rep.Model = model
	rep.Quantization = quant
	rep.Checks = checks
	rep.OK = allPass(checks)
	rep.tensorCount = len(tensors)
	if v, ok := g.meta["split.tensors.count"]; ok {
		if i, ok := v.asInt(); ok {
			rep.shardTensorCount = i
		}
	}
	return rep
}

var ggufShardRe = regexp.MustCompile(`-(\d{5})-of-(\d{5})\.gguf$`)

// ggufShardInfo 从文件名解析分片信息。
func ggufShardInfo(name string) (no, total int, ok bool) {
	m := ggufShardRe.FindStringSubmatch(name)
	if m == nil {
		return 0, 0, false
	}
	if _, err := fmt.Sscanf(m[1], "%d", &no); err != nil {
		return 0, 0, false
	}
	if _, err := fmt.Sscanf(m[2], "%d", &total); err != nil {
		return 0, 0, false
	}
	return no, total, true
}

func alignUp(x, a int64) int64 {
	if a <= 1 {
		return x
	}
	return (x + a - 1) / a * a
}

func alignUp64(x uint64, a uint64) uint64 {
	if a <= 1 {
		return x
	}
	return (x + a - 1) / a * a
}

// findArchMeta 查找 "<arch>.<suffix>" 或任意 "*.<suffix>" 元数据。
func findArchMeta(meta map[string]*ggufMeta, arch, suffix string) int64 {
	key := suffix
	if arch != "" {
		key = arch + "." + suffix
	}
	if v, ok := meta[key]; ok {
		if i, ok := v.asInt(); ok {
			return i
		}
	}
	for k, v := range meta {
		if strings.HasSuffix(k, "."+suffix) {
			if i, ok := v.asInt(); ok {
				return i
			}
		}
	}
	return 0
}

func allPass(checks []CheckItem) bool {
	for _, c := range checks {
		if c.Status == "fail" {
			return false
		}
	}
	return true
}
