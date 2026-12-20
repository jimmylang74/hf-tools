package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// ---------------------------------------------------------------------------
// 测试辅助: 构造合法的 safetensors 文件
// ---------------------------------------------------------------------------

type stSpec struct {
	name  string
	dtype string
	shape []uint64
	data  []byte // 张量数据字节(长度须与 shape/dtype 匹配)
}

// buildSafetensors 按顺序紧凑排列张量数据, 构造文件字节。
func buildSafetensors(specs []stSpec, metadata map[string]string, corruptOffsets bool) []byte {
	type tensorInfo struct {
		Dtype       string   `json:"dtype"`
		Shape       []uint64 `json:"shape"`
		DataOffsets []uint64 `json:"data_offsets"`
	}
	header := make(map[string]any)
	var offset uint64
	for _, s := range specs {
		begin, end := offset, offset+uint64(len(s.data))
		if corruptOffsets {
			end = end + 1000 // 越界
		}
		header[s.name] = tensorInfo{Dtype: s.dtype, Shape: s.shape, DataOffsets: []uint64{begin, end}}
		offset = end
	}
	if metadata != nil {
		header["__metadata__"] = metadata
	}
	hdr, err := json.Marshal(header)
	if err != nil {
		panic(err)
	}

	var buf bytes.Buffer
	var hs [8]byte
	binary.LittleEndian.PutUint64(hs[:], uint64(len(hdr)))
	buf.Write(hs[:])
	buf.Write(hdr)
	for _, s := range specs {
		buf.Write(s.data)
	}
	return buf.Bytes()
}

func zeros(n int) []byte { return make([]byte, n) }

// ---------------------------------------------------------------------------
// 测试
// ---------------------------------------------------------------------------

func TestSafetensorsValid(t *testing.T) {
	dir := t.TempDir()
	specs := []stSpec{
		{"weight", "F32", []uint64{4, 4}, zeros(64)},
		{"bias", "F16", []uint64{4}, zeros(8)},
		{"scale", "U8", []uint64{8}, zeros(8)},
	}
	data := buildSafetensors(specs, map[string]string{"format": "pt"}, false)
	path := writeTestFile(t, dir, "model.safetensors", data)

	rep := parseSafetensors(path, Options{})
	if !rep.OK {
		for _, c := range rep.Checks {
			t.Logf("check: %s [%s] %s", c.Name, c.Status, c.Detail)
		}
		t.Fatalf("期望通过, 实际未通过")
	}
	// 参数: 16 + 4 + 8 = 28
	if rep.Model.Params != 28 {
		t.Errorf("参数量 = %d, 期望 28", rep.Model.Params)
	}
	if rep.Model.WeightBytes != 80 {
		t.Errorf("权重字节 = %d, 期望 80", rep.Model.WeightBytes)
	}
	if rep.Model.Extra["__metadata__.format"] != "pt" {
		t.Errorf("__metadata__ 未正确读取: %v", rep.Model.Extra)
	}
	if len(rep.Quantization.Breakdown) != 3 {
		t.Errorf("dtype 分布条目 = %d, 期望 3", len(rep.Quantization.Breakdown))
	}
}

func TestSafetensorsTruncated(t *testing.T) {
	dir := t.TempDir()
	specs := []stSpec{
		{"weight", "F32", []uint64{1024, 1024}, zeros(4 * 1024 * 1024)},
	}
	data := buildSafetensors(specs, nil, false)
	trunc := data[:len(data)-1000]
	path := writeTestFile(t, dir, "trunc.safetensors", trunc)

	rep := parseSafetensors(path, Options{})
	if rep.OK {
		t.Fatalf("截断文件应检查失败")
	}
	var foundFail bool
	for _, c := range rep.Checks {
		if c.Status == "fail" {
			foundFail = true
		}
	}
	if !foundFail {
		t.Errorf("应存在 fail 检查项")
	}
}

func TestSafetensorsOffsetOverflow(t *testing.T) {
	dir := t.TempDir()
	specs := []stSpec{
		{"weight", "F32", []uint64{4, 4}, zeros(64)},
	}
	data := buildSafetensors(specs, nil, true) // data_offsets 越界
	path := writeTestFile(t, dir, "overflow.safetensors", data)

	rep := parseSafetensors(path, Options{})
	if rep.OK {
		t.Fatalf("偏移越界应检查失败")
	}
}

func TestSafetensorsOverlap(t *testing.T) {
	dir := t.TempDir()
	// 手工构造两个张量共享数据区的情况
	type tensorInfo struct {
		Dtype       string   `json:"dtype"`
		Shape       []uint64 `json:"shape"`
		DataOffsets []uint64 `json:"data_offsets"`
	}
	header := map[string]any{
		"shared_a": tensorInfo{Dtype: "F32", Shape: []uint64{4}, DataOffsets: []uint64{0, 16}},
		"shared_b": tensorInfo{Dtype: "F32", Shape: []uint64{4}, DataOffsets: []uint64{8, 24}},
	}
	hdr, _ := json.Marshal(header)
	var buf bytes.Buffer
	var hs [8]byte
	binary.LittleEndian.PutUint64(hs[:], uint64(len(hdr)))
	buf.Write(hs[:])
	buf.Write(hdr)
	buf.Write(zeros(24))
	path := writeTestFile(t, dir, "overlap.safetensors", buf.Bytes())

	rep := parseSafetensors(path, Options{})
	var hasOverlapWarn bool
	for _, c := range rep.Checks {
		if c.Name == "偏移重叠" && c.Status == "warn" {
			hasOverlapWarn = true
		}
	}
	if !hasOverlapWarn {
		t.Errorf("重叠张量应产生警告")
	}
}

func TestSafetensorsUnknownDtype(t *testing.T) {
	dir := t.TempDir()
	specs := []stSpec{
		{"weight", "F32", []uint64{4}, zeros(16)},
		{"weird", "QUKOWN_DT", []uint64{4}, zeros(16)},
	}
	data := buildSafetensors(specs, nil, false)
	path := writeTestFile(t, dir, "unknown.safetensors", data)

	rep := parseSafetensors(path, Options{})
	var hasWarn bool
	for _, c := range rep.Checks {
		if c.Status == "warn" {
			hasWarn = true
		}
	}
	if !hasWarn {
		t.Errorf("未知 dtype 应产生警告")
	}
}

func TestSafetensorsGPTQDetect(t *testing.T) {
	dir := t.TempDir()
	specs := []stSpec{
		{"model.layers.0.mlp.qweight", "I32", []uint64{16, 8}, zeros(16 * 8 * 4)},
		{"model.layers.0.mlp.qzeros", "I32", []uint64{2, 8}, zeros(64)},
		{"model.layers.0.mlp.scales", "F16", []uint64{8, 16}, zeros(256)},
		{"model.layers.0.mlp.g_idx", "I32", []uint64{128}, zeros(512)},
	}
	data := buildSafetensors(specs, nil, false)
	path := writeTestFile(t, dir, "gptq.safetensors", data)

	rep := parseSafetensors(path, Options{})
	if rep.Quantization.Method == "" {
		t.Fatalf("应检测到量化方法")
	}
	// qweight: 16*8 个 int32, 每个打包 8 个 4bit 权重 => 1024 逻辑参数
	if !rep.Model.ParamsEstimated {
		t.Errorf("GPTQ 打包应标记为估算")
	}
	// 1024 + 16 + 128 + 128 = 1296
	if rep.Model.Params != 1296 {
		t.Errorf("参数量 = %d, 期望 1296", rep.Model.Params)
	}
	t.Logf("检测到的量化方法: %s", rep.Quantization.Method)
}

func TestSafetensorsFP8Detect(t *testing.T) {
	dir := t.TempDir()
	specs := []stSpec{
		{"model.layers.0.mlp.down_proj.weight", "F8_E4M3", []uint64{64, 64}, zeros(4096)},
	}
	data := buildSafetensors(specs, nil, false)
	path := writeTestFile(t, dir, "fp8.safetensors", data)

	rep := parseSafetensors(path, Options{})
	if rep.Quantization.Method != "FP8" {
		t.Errorf("量化方法 = %q, 期望 FP8", rep.Quantization.Method)
	}
}

func TestDetectFormat(t *testing.T) {
	dir := t.TempDir()
	ggufPath := writeTestFile(t, dir, "a.gguf", []byte("GGUF\x03\x00\x00\x00...."))
	stPath := writeTestFile(t, dir, "b.safetensors", buildSafetensors(
		[]stSpec{{"w", "F32", []uint64{1}, zeros(4)}}, nil, false))
	randPath := writeTestFile(t, dir, "c.bin", []byte("random binary content here"))

	if got := detectFormat(ggufPath); got != "gguf" {
		t.Errorf("gguf 检测 = %q", got)
	}
	if got := detectFormat(stPath); got != "safetensors" {
		t.Errorf("safetensors 检测 = %q", got)
	}
	if got := detectFormat(randPath); got != "unknown" {
		t.Errorf("随机文件检测 = %q, 期望 unknown", got)
	}
}

func TestDirectoryShardsMissing(t *testing.T) {
	dir := t.TempDir()
	g := &ggufBuilder{}
	g.putMetaStr("general.name", "Sharded")
	g.putMetaU64("split.count", 2)
	g.putMetaU64("split.no", 1)
	g.putMetaArrayStrings("split.tensors", "a")
	tensors := []testTensor{{"a", []uint64{256}, 0}}
	data := g.build(tensors, 32)

	// 只写第 1 片和第 3 片(缺第 2 片)
	writeTestFile(t, dir, "model-00001-of-00002.gguf", data)
	g2 := &ggufBuilder{}
	g2.putMetaStr("general.name", "Sharded")
	g2.putMetaU64("split.count", 2)
	g2.putMetaU64("split.no", 3) // 异常编号, 但文件名是 00003-of-00002
	writeTestFile(t, dir, "model-00003-of-00002.gguf", g2.build([]testTensor{{"b", []uint64{256}, 0}}, 32))

	dr := checkDirectory(dir, Options{})
	if dr.OK {
		t.Fatalf("缺片目录应检查失败")
	}
	var foundMissing bool
	for _, c := range dr.Checks {
		if c.Status == "fail" && c.Name == "GGUF 分片" {
			foundMissing = true
		}
	}
	if !foundMissing {
		t.Errorf("应有分片缺失的 fail 项")
	}
}

func TestDirectorySafetensorsIndex(t *testing.T) {
	dir := t.TempDir()
	specs := []stSpec{{"w", "F32", []uint64{4}, zeros(16)}}
	writeTestFile(t, dir, "model-00001-of-00002.safetensors", buildSafetensors(specs, nil, false))
	// index 引用了不存在的第 2 个分片
	idx := map[string]any{
		"metadata": map[string]any{"total_size": 32},
		"weight_map": map[string]string{
			"w": "model-00001-of-00002.safetensors",
			"v": "model-00002-of-00002.safetensors",
		},
	}
	data, _ := json.Marshal(idx)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), data, 0o644); err != nil {
		t.Fatal(err)
	}

	dr := checkDirectory(dir, Options{})
	if dr.OK {
		t.Fatalf("index 引用缺失分片应检查失败")
	}
	var foundFail bool
	for _, c := range dr.Checks {
		if c.Status == "fail" && c.Name == "index 文件" {
			foundFail = true
		}
	}
	if !foundFail {
		t.Errorf("应有 index 文件 fail 项")
	}
}
