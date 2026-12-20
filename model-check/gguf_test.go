package main

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// ---------------------------------------------------------------------------
// 测试辅助: 构造合法的 GGUF v3 文件
// ---------------------------------------------------------------------------

type ggufBuilder struct {
	meta            bytes.Buffer // 元数据区(单独缓冲, build 时插入)
	metaCount       int
	tensorOffsetPos []int // 每个张量 offset 字段在最终文件中的位置
	dataStart       int64
}

func putU32(b *bytes.Buffer, v uint32) {
	var t [4]byte
	binary.LittleEndian.PutUint32(t[:], v)
	b.Write(t[:])
}

func putU64(b *bytes.Buffer, v uint64) {
	var t [8]byte
	binary.LittleEndian.PutUint64(t[:], v)
	b.Write(t[:])
}

func putStr(b *bytes.Buffer, s string) {
	putU64(b, uint64(len(s)))
	b.WriteString(s)
}

func (g *ggufBuilder) putMetaStr(key, val string) {
	putStr(&g.meta, key)
	putU32(&g.meta, ggufMetaString)
	putStr(&g.meta, val)
	g.metaCount++
}

func (g *ggufBuilder) putMetaU64(key string, val uint64) {
	putStr(&g.meta, key)
	putU32(&g.meta, ggufMetaUint64)
	putU64(&g.meta, val)
	g.metaCount++
}

// putMetaBigStringArray 写入大型字符串数组(测试 >512 元素时的跳过逻辑)。
func (g *ggufBuilder) putMetaBigStringArray(key string, n int) {
	putStr(&g.meta, key)
	putU32(&g.meta, ggufMetaArray)
	putU32(&g.meta, ggufMetaString)
	putU64(&g.meta, uint64(n))
	for i := 0; i < n; i++ {
		putStr(&g.meta, "tok")
	}
	g.metaCount++
}

func (g *ggufBuilder) putMetaArrayStrings(key string, vals ...string) {
	putStr(&g.meta, key)
	putU32(&g.meta, ggufMetaArray)
	putU32(&g.meta, ggufMetaString)
	putU64(&g.meta, uint64(len(vals)))
	for _, v := range vals {
		putStr(&g.meta, v)
	}
	g.metaCount++
}

type testTensor struct {
	name  string
	dims  []uint64
	gtype uint32
}

// build 构造完整文件: 头部 + 元数据 + 张量信息 + 对齐填充 + 张量数据。
func (g *ggufBuilder) build(tensors []testTensor, alignment uint64) []byte {
	var buf bytes.Buffer
	buf.WriteString("GGUF")
	putU32(&buf, 3) // version
	putU64(&buf, uint64(len(tensors)))
	putU64(&buf, uint64(g.metaCount))
	buf.Write(g.meta.Bytes())

	// 张量信息
	for _, t := range tensors {
		putStr(&buf, t.name)
		putU32(&buf, uint32(len(t.dims)))
		for _, d := range t.dims {
			putU64(&buf, d)
		}
		putU32(&buf, t.gtype)
		g.tensorOffsetPos = append(g.tensorOffsetPos, buf.Len())
		putU64(&buf, 0) // offset 占位, 数据区写入时回填
	}

	// 数据区起始(对齐到 alignment)
	dataStart := alignUp(int64(buf.Len()), int64(alignment))
	for int64(buf.Len()) < dataStart {
		buf.WriteByte(0)
	}
	g.dataStart = dataStart

	// 张量数据(填充 0xAB), 按对齐连续排列
	var offset uint64
	for i, t := range tensors {
		binary.LittleEndian.PutUint64(buf.Bytes()[g.tensorOffsetPos[i]:][:8], offset)
		size := tensorTestSize(t)
		buf.Write(bytes.Repeat([]byte{0xAB}, int(size)))
		for uint64(buf.Len()-int(dataStart))%alignment != 0 {
			buf.WriteByte(0)
		}
		offset += alignUp64(size, alignment)
	}
	return buf.Bytes()
}

// tensorTestSize 按类型表计算测试张量的字节数。
func tensorTestSize(t testTensor) uint64 {
	info, ok := ggmlTypes[t.gtype]
	if !ok {
		return 0
	}
	elems := uint64(1)
	for _, d := range t.dims {
		elems *= d
	}
	return elems / info.BlckSize * info.TypeSize
}

func writeTestFile(t *testing.T, dir, name string, data []byte) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// ---------------------------------------------------------------------------
// 测试
// ---------------------------------------------------------------------------

func TestGGUFValid(t *testing.T) {
	dir := t.TempDir()

	g := &ggufBuilder{}
	g.putMetaStr("general.name", "TestModel-7B")
	g.putMetaStr("general.architecture", "llama")
	g.putMetaU64("general.file_type", 15) // llama_ftype: MOSTLY_Q4_K_M
	g.putMetaU64("general.alignment", 32)
	g.putMetaU64("llama.context_length", 4096)
	g.putMetaU64("llama.block_count", 2)
	g.putMetaU64("llama.embedding_length", 1024)
	g.putMetaU64("llama.feed_forward_length", 2816)
	g.putMetaBigStringArray("tokenizer.ggml.tokens", 600) // > 512, 触发跳过逻辑

	tensors := []testTensor{
		{"token_embd.weight", []uint64{1024, 4096}, 30},   // BF16
		{"blk.0.attn_q.weight", []uint64{1024, 1024}, 12}, // Q4_K
		{"output.weight", []uint64{1024, 4096}, 1},        // F16
	}
	data := g.build(tensors, 32)
	path := writeTestFile(t, dir, "test.gguf", data)

	rep := parseGGUF(path, Options{})
	if !rep.OK {
		for _, c := range rep.Checks {
			t.Logf("check: %s [%s] %s", c.Name, c.Status, c.Detail)
		}
		t.Fatalf("期望通过, 实际未通过")
	}
	// 参数规模: 1024*4096 + 1024*1024 + 1024*4096
	wantParams := uint64(1024*4096 + 1024*1024 + 1024*4096)
	if rep.Model.Params != wantParams {
		t.Errorf("参数量 = %d, 期望 %d", rep.Model.Params, wantParams)
	}
	if rep.Quantization.Primary != "Q4_K - Medium" {
		t.Errorf("量化 = %q, 期望 Q4_K - Medium", rep.Quantization.Primary)
	}
	if rep.Model.Name != "TestModel-7B" {
		t.Errorf("名称 = %q", rep.Model.Name)
	}
	if rep.Model.Architecture != "llama" {
		t.Errorf("架构 = %q", rep.Model.Architecture)
	}
	if rep.Model.ContextLength != 4096 || rep.Model.Layers != 2 || rep.Model.EmbedDim != 1024 || rep.Model.FFNDim != 2816 {
		t.Errorf("超参数错误: ctx=%d layers=%d embd=%d ffn=%d",
			rep.Model.ContextLength, rep.Model.Layers, rep.Model.EmbedDim, rep.Model.FFNDim)
	}
	if rep.Model.VocabSize != 600 {
		t.Errorf("词表 = %d, 期望 600 (大数组跳过逻辑)", rep.Model.VocabSize)
	}
	if len(rep.Quantization.Breakdown) != 3 {
		t.Errorf("量化分布条目 = %d, 期望 3", len(rep.Quantization.Breakdown))
	}
	// 权重字节数 = BF16 + Q4_K + F16
	wantBytes := uint64(1024*4096*2 + 1024*1024/256*144 + 1024*4096*2)
	if rep.Model.WeightBytes != wantBytes {
		t.Errorf("权重字节 = %d, 期望 %d", rep.Model.WeightBytes, wantBytes)
	}
}

func TestGGUFTruncated(t *testing.T) {
	dir := t.TempDir()
	g := &ggufBuilder{}
	g.putMetaStr("general.name", "TruncTest")
	g.putMetaStr("general.architecture", "llama")
	tensors := []testTensor{
		{"blk.0.attn_q.weight", []uint64{1024, 1024}, 12}, // Q4_K: 589824 字节
	}
	data := g.build(tensors, 32)
	trunc := data[:len(data)-len(data)/2] // 截断数据区一半
	path := writeTestFile(t, dir, "trunc.gguf", trunc)

	rep := parseGGUF(path, Options{})
	if rep.OK {
		t.Fatalf("截断文件应检查失败")
	}
	var foundTruncFail bool
	for _, c := range rep.Checks {
		if c.Status == "fail" {
			foundTruncFail = true
		}
	}
	if !foundTruncFail {
		t.Errorf("应存在 fail 检查项")
	}
}

func TestGGUFBadMagic(t *testing.T) {
	dir := t.TempDir()
	path := writeTestFile(t, dir, "bad.gguf", []byte("XXXXnot a gguf file at all"))
	rep := parseGGUF(path, Options{})
	if rep.OK {
		t.Fatalf("坏魔数文件应检查失败")
	}
}

func TestGGUFNonContiguous(t *testing.T) {
	dir := t.TempDir()
	g := &ggufBuilder{}
	g.putMetaStr("general.name", "GapTest")
	tensors := []testTensor{
		{"a", []uint64{256}, 0}, // F32: 1024 字节
		{"b", []uint64{256}, 0}, // F32: 1024 字节
	}
	data := g.build(tensors, 32)
	// 篡改第二个张量的 offset 字段, 制造不连续
	pos := g.tensorOffsetPos[1]
	binary.LittleEndian.PutUint64(data[pos:][:8], 4096)
	path := writeTestFile(t, dir, "gap.gguf", data)

	rep := parseGGUF(path, Options{})
	if rep.OK {
		t.Fatalf("数据区不连续应检查失败")
	}
	var found bool
	for _, c := range rep.Checks {
		if c.Status == "fail" && c.Name == "数据区布局" {
			found = true
		}
	}
	if !found {
		t.Errorf("应有 '数据区布局' fail 项")
	}
}

func TestGGUFUnknownType(t *testing.T) {
	dir := t.TempDir()
	g := &ggufBuilder{}
	g.putMetaStr("general.name", "UnknownTypeTest")
	tensors := []testTensor{
		{"a", []uint64{256}, 0},   // F32
		{"b", []uint64{256}, 200}, // 未知类型
	}
	data := g.build(tensors, 32)
	path := writeTestFile(t, dir, "unknown.gguf", data)

	rep := parseGGUF(path, Options{})
	var hasWarn bool
	for _, c := range rep.Checks {
		if c.Status == "warn" {
			hasWarn = true
		}
	}
	if !hasWarn {
		t.Errorf("未知类型应产生警告")
	}
	if !rep.OK {
		t.Errorf("仅警告时 OK 应为 true")
	}
}

func TestGGUFBigEndianVersion(t *testing.T) {
	dir := t.TempDir()
	g := &ggufBuilder{}
	g.putMetaStr("general.name", "BE")
	data := g.build(nil, 32)
	// 将 version 字段改为 0x03000000 (模拟大端序文件被小端读取)
	binary.LittleEndian.PutUint32(data[4:8], 0x03000000)
	path := writeTestFile(t, dir, "be.gguf", data)

	rep := parseGGUF(path, Options{})
	if rep.OK {
		t.Fatalf("大端序版本字段应检查失败")
	}
}

func TestGGUFShardSplitMeta(t *testing.T) {
	dir := t.TempDir()
	g := &ggufBuilder{}
	g.putMetaStr("general.name", "SplitTest")
	g.putMetaU64("split.no", 1)
	g.putMetaU64("split.count", 2)
	g.putMetaArrayStrings("split.tensors", "a", "missing_tensor")

	tensors := []testTensor{{"a", []uint64{256}, 0}}
	data := g.build(tensors, 32)
	path := writeTestFile(t, dir, "split.gguf", data)

	rep := parseGGUF(path, Options{})
	if rep.Model.ShardNo != 1 || rep.Model.ShardCount != 2 {
		t.Errorf("分片信息错误: %d/%d", rep.Model.ShardNo, rep.Model.ShardCount)
	}
	var foundFail bool
	for _, c := range rep.Checks {
		if c.Status == "fail" && c.Name == "分片张量" {
			foundFail = true
		}
	}
	if !foundFail {
		t.Errorf("split.tensors 含缺失张量时应 fail")
	}
}

func TestLlamaFileTypeLabel(t *testing.T) {
	cases := []struct {
		in   uint32
		want string
	}{
		{7, "Q8_0"},
		{15, "Q4_K - Medium"},
		{18, "Q6_K"},
		{0, "all F32"},
		{32, "BF16"},
		{1024 + 15, "(推测) Q4_K - Medium"},
		{1024 + 7, "(推测) Q8_0"},
		{999, "file_type=999"},
		{2023, "file_type=2023"}, // GUESSED 位 + 未知基础类型
	}
	for _, c := range cases {
		if got := llamaFileTypeLabel(c.in); got != c.want {
			t.Errorf("llamaFileTypeLabel(%d) = %q, 期望 %q", c.in, got, c.want)
		}
	}
	// 基础名提取
	if b := llamaFileTypeBase(15); b != "Q4_K" {
		t.Errorf("base(15) = %q, 期望 Q4_K", b)
	}
	if b := llamaFileTypeBase(0); b != "F32" {
		t.Errorf("base(0) = %q, 期望 F32", b)
	}
	if b := llamaFileTypeBase(999); b != "" {
		t.Errorf("base(999) = %q, 期望空", b)
	}
}
