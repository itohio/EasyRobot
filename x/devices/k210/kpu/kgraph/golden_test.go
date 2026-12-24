package kgraph_test

import (
	"crypto/md5"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"hash/crc32"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices/k210/kpu"
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kgraph"
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

// The golden test of the file format: Encode and Parse, held to what they did before Parse and Encode were split into steps. The split is a refactor,
// so none of what is recorded in testdata/ may change:
//
//   - golden_files.txt: for every fixture (synthetic graphs, see golden_fixtures_test.go) the length and MD5 of the file Encode writes.
//   - golden_parse.txt: for the same files, everything Parse returns, field by field, with the offset in the file of every table, kmodel and extra.
//   - golden_errors.txt: the result of Parse on the file with one byte after another damaged (every byte of the header, of the first layer records, of
//     the segment, output and extra records; the kind byte through all 256 values; truncations; shifts of the address; tables moved out of the file),
//     as the error's text, or a hash of what was parsed when it was accepted.
//   - golden_encode_errors.txt: the result of Encode for graphs, segments and extras it refuses, as text.
//
// Encode(Parse(file)) must give the file back byte for byte: TestRoundTripBytes does that for every fixture and, when KGRAPH_GOLDEN_FILES lists the
// paths of other kgraph files (a model generated from the SSD or YOLOX example, say), for those too. The repository holds no model file.
//
// KGRAPH_GOLDEN_UPDATE=1 rewrites the golden files from the current code.

var goldenDir = "testdata"

func update() bool { return os.Getenv("KGRAPH_GOLDEN_UPDATE") != "" }

// compareGolden checks lines against the golden file name, or writes it when updating.
func compareGolden(t *testing.T, name string, header string, lines []string) {
	t.Helper()
	path := filepath.Join(goldenDir, name)
	text := header + strings.Join(lines, "\n") + "\n"
	if update() {
		if err := os.MkdirAll(goldenDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	want := strings.Split(strings.TrimSuffix(string(b), "\n"), "\n")
	got := strings.Split(strings.TrimSuffix(text, "\n"), "\n")
	for i := 0; i < len(got) && i < len(want); i++ {
		if got[i] != want[i] {
			t.Errorf("%s line %d:\n got %s\nwant %s", name, i+1, got[i], want[i])
			return
		}
	}
	if len(got) != len(want) {
		t.Errorf("%s: %d lines, golden has %d", name, len(got), len(want))
	}
}

func sum(b []byte) string {
	h := md5.Sum(b)
	return hex.EncodeToString(h[:])
}

func crc(b []byte) string { return fmt.Sprintf("%08x", crc32.ChecksumIEEE(b)) }

// encodeFixture writes the fixture's file, held at a 128-byte-aligned address.
func encodeFixture(t *testing.T, f goldenFixture) []byte {
	t.Helper()
	data, err := kgraph.Encode(f.graph, f.segs, f.extras...)
	if err != nil {
		t.Fatalf("%s: %v", f.name, err)
	}
	return kpu.AlignedCopy(data)
}

// at returns the offset of p in the file, or -1.
func at(data []byte, p unsafe.Pointer) int {
	if p == nil {
		return -1
	}
	return int(uintptr(p) - uintptr(unsafe.Pointer(unsafe.SliceData(data))))
}

// extraTable reads the extras the file's header names, without kgraph's code: tag, offset, length.
func extraTable(data []byte) []kgraph.Extra {
	le := binary.LittleEndian
	n, off := int(le.Uint32(data[40:])), int(le.Uint32(data[44:]))
	var out []kgraph.Extra
	for k := 0; k < n; k++ {
		rec := data[off+16*k:]
		tag := string(rec[:8])
		tag = strings.TrimRight(tag, "\x00")
		o, l := int(le.Uint32(rec[8:])), int(le.Uint32(rec[12:]))
		out = append(out, kgraph.Extra{Tag: tag, Data: data[o : o+l : o+l]})
	}
	return out
}

// dumpFile describes everything Parse returned: the layers field by field, the offsets of their tables in the file, the segments, the outputs, the
// extras.
func dumpFile(data []byte, f *kgraph.File) string {
	var b strings.Builder
	fmt.Fprintf(&b, "layers %d outputs %v segments %d\n", len(f.Graph.Layers), f.Graph.Outputs, len(f.Segments))
	if f.Graph.Outputs == nil {
		b.WriteString("outputs nil\n")
	}
	for i := range f.Graph.Layers {
		l := &f.Graph.Layers[i]
		fmt.Fprintf(&b, "L%d kind=%d pad=%d round=%d ties=%v in=%v out=%v inq=%08x/%d outq=%08x/%d act=%d,%d k=%dx%d s=%dx%d wzp=%d padv=%d axis=%d pads=%v",
			i, l.Kind, l.Padding, l.Round, l.TiesUp, l.In, l.Out, math.Float32bits(l.InQ.Scale), l.InQ.ZP, math.Float32bits(l.OutQ.Scale), l.OutQ.ZP,
			l.ActMin, l.ActMax, l.KH, l.KW, l.StrideH, l.StrideW, l.WZP, l.PadValue, l.Axis, l.Pads)
		fmt.Fprintf(&b, " from=%v fromnil=%v", l.From, l.From == nil)
		fmt.Fprintf(&b, " weights=%d@%d/%s", len(l.Weights), at(data, unsafe.Pointer(unsafe.SliceData(l.Weights))), crc(i8(l.Weights)))
		fmt.Fprintf(&b, " bias=%d@%d/%s", len(l.Bias), at(data, unsafe.Pointer(unsafe.SliceData(l.Bias))), crc(i32(l.Bias)))
		fmt.Fprintf(&b, " requant=%d@%d/%s", len(l.Requant), at(data, unsafe.Pointer(unsafe.SliceData(l.Requant))), crc(rq(l.Requant)))
		if p := l.LogisticParams; p != nil {
			fmt.Fprintf(&b, " logistic@%d/%s", at(data, unsafe.Pointer(p)), crc(i8(p.Table[:])))
		}
		fmt.Fprintf(&b, " rescale=%d", len(l.Rescale))
		for k, m := range l.Rescale {
			if m == nil {
				fmt.Fprintf(&b, " [%d]nil", k)
			} else {
				fmt.Fprintf(&b, " [%d]@%d/%s", k, at(data, unsafe.Pointer(m)), crc(i8(m[:])))
			}
		}
		b.WriteString("\n")
	}
	for k, s := range f.Segments {
		fmt.Fprintf(&b, "S%d first=%d count=%d kmodel=%d@%d/%s\n", k, s.First, s.Count, len(s.Kmodel), at(data, unsafe.Pointer(unsafe.SliceData(s.Kmodel))), crc(s.Kmodel))
	}
	for _, e := range extraTable(data) {
		got := f.Extra(e.Tag)
		fmt.Fprintf(&b, "X %q %d@%d/%s nil=%v\n", e.Tag, len(got), at(data, unsafe.Pointer(unsafe.SliceData(got))), crc(got), got == nil)
	}
	return b.String()
}

func i8(s []int8) []byte {
	b := make([]byte, len(s))
	for i, v := range s {
		b[i] = byte(v)
	}
	return b
}

func i32(s []int32) []byte {
	b := make([]byte, 4*len(s))
	for i, v := range s {
		binary.LittleEndian.PutUint32(b[4*i:], uint32(v))
	}
	return b
}

func rq(s []qi8.Requant) []byte {
	b := make([]byte, 8*len(s))
	for i, v := range s {
		binary.LittleEndian.PutUint32(b[8*i:], uint32(v.Mult))
		binary.LittleEndian.PutUint32(b[8*i+4:], uint32(v.Shift))
	}
	return b
}

// kpuParams binds parameters that Validate accepts to the layers a parsed graph runs on the KPU (which carry none in the file), so that the graph can be
// written again: Encode leaves the parameters of those layers out.
func kpuParams(t *testing.T, f *kgraph.File) {
	t.Helper()
	tmp := &qnet.Graph{Layers: append([]qnet.Layer(nil), f.Graph.Layers...), Outputs: f.Graph.Outputs}
	for i := range tmp.Layers {
		l := &tmp.Layers[i]
		nw, nb, nr := l.ParamCounts()
		l.Weights, l.Bias, l.Requant = make([]int8, nw), make([]int32, nb), make([]qi8.Requant, nr)
	}
	if err := qnet.SyntheticParams(tmp, 1); err != nil {
		t.Fatal(err)
	}
	for _, s := range f.Segments {
		for i := s.First; i < s.First+s.Count; i++ {
			f.Graph.Layers[i].Weights, f.Graph.Layers[i].Bias, f.Graph.Layers[i].Requant = tmp.Layers[i].Weights, tmp.Layers[i].Bias, tmp.Layers[i].Requant
		}
	}
}

// reencode parses a file and writes what it parsed.
func reencode(t *testing.T, data []byte) []byte {
	t.Helper()
	f, err := kgraph.Parse(data)
	if err != nil {
		t.Fatal(err)
	}
	kpuParams(t, f)
	out, err := kgraph.Encode(&f.Graph, f.Segments, extraTable(data)...)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestGoldenFiles(t *testing.T) {
	var files, parsed []string
	for _, f := range goldenFixtures(t) {
		data := encodeFixture(t, f)
		files = append(files, fmt.Sprintf("%s %d %s", f.name, len(data), sum(data)))
		pf, err := kgraph.Parse(data)
		if err != nil {
			t.Fatalf("%s: %v", f.name, err)
		}
		parsed = append(parsed, "== "+f.name+"\n"+strings.TrimSuffix(dumpFile(data, pf), "\n"))
	}
	compareGolden(t, "golden_files.txt", "# fixture, length, MD5 of the file Encode writes (KGRAPH_GOLDEN_UPDATE=1 rewrites it)\n", files)
	compareGolden(t, "golden_parse.txt", "# fixture, then what Parse returns, with the offsets in the file of every table (KGRAPH_GOLDEN_UPDATE=1 rewrites it)\n", parsed)
}

// TestRoundTripBytes: the file read and written again is the same file, byte for byte, for every fixture and every file KGRAPH_GOLDEN_FILES lists.
func TestRoundTripBytes(t *testing.T) {
	for _, f := range goldenFixtures(t) {
		data := encodeFixture(t, f)
		if out := reencode(t, data); string(out) != string(data) {
			t.Errorf("%s: written again, the file differs (%d bytes, was %d)", f.name, len(out), len(data))
		}
	}
	for _, path := range strings.Split(os.Getenv("KGRAPH_GOLDEN_FILES"), ",") {
		if path == "" {
			continue
		}
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		data := kpu.AlignedCopy(b)
		out := reencode(t, data)
		if string(out) != string(data) {
			t.Errorf("%s: written again, the file differs (%d bytes, was %d)", path, len(out), len(data))
		}
		f, err := kgraph.Parse(data)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: %d bytes, MD5 %s, parsed dump MD5 %s, written again: identical=%v", path, len(data), sum(data), sum([]byte(dumpFile(data, f))), string(out) == string(data))
	}
}

// result describes what Parse made of a file: the error as text, or a hash of what it parsed.
func result(data []byte) string {
	f, err := kgraph.Parse(data)
	if err != nil {
		return strings.TrimPrefix(err.Error(), "kgraph: ")
	}
	return "ok:" + sum([]byte(dumpFile(data, f)))[:6]
}

// short abbreviates the error texts, for the tables of many mutations.
func short(res string) string {
	switch res {
	case "malformed file":
		return "F"
	case "unsupported version":
		return "V"
	case "checksum mismatch":
		return "C"
	case "the file must be held at a 128-byte-aligned address":
		return "A"
	case "the file is little-endian, the machine is not":
		return "B"
	}
	return res
}

func repairCRC(d []byte) { binary.LittleEndian.PutUint32(d[12:], crc32.ChecksumIEEE(d[16:])) }

// damage returns a copy of the file at an aligned address with change applied and the checksum made valid again.
func damage(data []byte, fix bool, change func(d []byte) []byte) []byte {
	d := change(kpu.AlignedCopy(data))
	if fix && len(d) >= 16 {
		repairCRC(d)
	}
	return d
}

// TestGoldenErrors records, for one file with layers of every kind, segments, outputs and extras, what Parse says about it damaged in many ways.
func TestGoldenErrors(t *testing.T) {
	var base goldenFixture
	for _, f := range goldenFixtures(t) {
		if f.name == "sink_all_tables" {
			base = f
		}
	}
	data := encodeFixture(t, base)
	le := binary.LittleEndian
	var lines []string
	line := func(format string, args ...any) { lines = append(lines, fmt.Sprintf(format, args...)) }
	line("pristine: %s", result(data))
	layers, segs, outs, extras := int(le.Uint32(data[20:])), int(le.Uint32(data[28:])), int(le.Uint32(data[36:])), int(le.Uint32(data[44:]))
	nLayers, nSegs, nOuts, nExtras := int(le.Uint32(data[16:])), int(le.Uint32(data[24:])), int(le.Uint32(data[32:])), int(le.Uint32(data[40:]))
	line("header: layers %d@%d segments %d@%d outputs %d@%d extras %d@%d size %d", nLayers, layers, nSegs, segs, nOuts, outs, nExtras, extras, len(data))

	// Truncations and a longer buffer.
	for _, n := range []int{0, 1, 3, 4, 15, 16, 40, 63, 64, 65, 100, 160, len(data) / 2, len(data) - 128, len(data) - 17, len(data) - 1} {
		line("truncated to %d: %s", n, result(damage(data, false, func(d []byte) []byte { return d[:n] })))
	}
	line("longer by 5 bytes: %s", result(damage(data, false, func(d []byte) []byte { return append(d, 1, 2, 3, 4, 5) })))
	line("empty slice: %s", result(nil))

	// The address: the file shifted off the 128-byte boundary by n bytes.
	for _, n := range []int{1, 2, 4, 8, 16, 64, 127} {
		line("address shifted by %d: %s", n, result(kpu.AlignedCopy(append(make([]byte, n), data...))[n:]))
	}

	// Every byte of the header, damaged four ways; with a repaired checksum and with the checksum as it was.
	for _, fix := range []bool{true, false} {
		var toks []string
		for off := 0; off < 64; off++ {
			for _, how := range []func(b byte) byte{func(b byte) byte { return b ^ 1 }, func(b byte) byte { return b ^ 0x80 }, func(b byte) byte { return 0 }, func(b byte) byte { return 0xFF }} {
				toks = append(toks, short(result(damage(data, fix, func(d []byte) []byte { d[off] = how(d[off]); return d }))))
			}
		}
		line("header bytes 0..63 x4, checksum repaired=%v: %s", fix, strings.Join(toks, " "))
	}

	// The size, the version, the counts and offsets of the four tables set to other values.
	for _, v := range []uint32{0, 1, 63, 64, uint32(len(data)) - 1, uint32(len(data)) + 1, 0xFFFFFFFF} {
		line("size field %d: %s", v, short(result(damage(data, true, func(d []byte) []byte { le.PutUint32(d[8:], v); return d }))))
	}
	for _, v := range []uint32{0, 2, 255, 0xFFFFFFFF} {
		line("version %d: %s", v, short(result(damage(data, true, func(d []byte) []byte { le.PutUint32(d[4:], v); return d }))))
	}
	for k, name := range []string{"layers", "segments", "outputs", "extras"} {
		for _, v := range []uint32{0, 1, 2, 3, 4, 16, 1 << 20, 1 << 30, 0xFFFFFFFF} {
			line("%s count %d: %s", name, v, short(result(damage(data, true, func(d []byte) []byte { le.PutUint32(d[16+8*k:], v); return d }))))
		}
		for _, v := range []uint32{0, 1, 2, 4, 8, 16, 20, 64, 65, 100, uint32(len(data)) - 16, uint32(len(data)) - 4, uint32(len(data)), uint32(len(data)) + 4, 0xFFFFFFF0, 0xFFFFFFFC} {
			line("%s offset %d: %s", name, v, short(result(damage(data, true, func(d []byte) []byte { le.PutUint32(d[20+8*k:], v); return d }))))
		}
	}

	// Every byte of every layer record, of the segment, output and extra records, damaged four ways (the checksum repaired).
	damageRecords := func(label string, base, size, n int) {
		for i := 0; i < n; i++ {
			var toks []string
			for off := 0; off < size; off++ {
				for _, how := range []func(b byte) byte{func(b byte) byte { return b ^ 1 }, func(b byte) byte { return b ^ 0x80 }, func(b byte) byte { return 0 }, func(b byte) byte { return 0xFF }} {
					toks = append(toks, short(result(damage(data, true, func(d []byte) []byte { d[base+i*size+off] = how(d[base+i*size+off]); return d }))))
				}
			}
			line("%s %d bytes 0..%d x4: %s", label, i, size-1, strings.Join(toks, " "))
		}
	}
	damageRecords("layer", layers, 96, nLayers)
	damageRecords("segment", segs, 16, nSegs)
	damageRecords("extra", extras, 16, nExtras)
	var toks []string
	for off := 0; off < 4*nOuts; off++ {
		for _, how := range []func(b byte) byte{func(b byte) byte { return b ^ 1 }, func(b byte) byte { return 0xFF }} {
			toks = append(toks, short(result(damage(data, true, func(d []byte) []byte { d[outs+off] = how(d[outs+off]); return d }))))
		}
	}
	line("output table bytes x2: %s", strings.Join(toks, " "))

	// Output indices around the number of layers.
	for k := 0; k < nOuts; k++ {
		var toks []string
		for _, v := range []uint32{0, uint32(nLayers) - 1, uint32(nLayers), uint32(nLayers) + 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF} {
			toks = append(toks, short(result(damage(data, true, func(d []byte) []byte { le.PutUint32(d[outs+4*k:], v); return d }))))
		}
		line("output %d set to 0, %d..%d, 1<<31-1, 1<<31, 1<<32-1: %s", k, nLayers-1, nLayers+1, strings.Join(toks, " "))
	}

	// The file cut at every length, with its size and checksum made valid again: every table and block ends where the file ends in turn.
	var cut []string
	for n := 64; n < len(data); n++ {
		cut = append(cut, short(result(damage(data, true, func(d []byte) []byte { d = d[:n]; le.PutUint32(d[8:], uint32(n)); return d }))))
	}
	line("cut to 64..%d bytes, size and checksum repaired: %s", len(data)-1, strings.Join(cut, " "))

	// The kind byte of a plain layer, of the Logistic layer and of the Concat layer, through all 256 values.
	for _, i := range []int{0, 8, 9} {
		var toks []string
		for k := 0; k < 256; k++ {
			toks = append(toks, short(result(damage(data, true, func(d []byte) []byte { d[layers+96*i] = byte(k); return d }))))
		}
		line("layer %d kind 0..255: %s", i, strings.Join(toks, " "))
	}

	// The 32-bit fields of a layer record (the offsets and counts) set to values around the edges of the file, in every layer.
	for i := 0; i < nLayers; i++ {
		var toks []string
		for off := 4; off < 96; off += 4 {
			for _, v := range []uint32{0, 1, 3, 16, uint32(len(data)), uint32(len(data)) - 4, uint32(len(data)) - 1, 1 << 20, 1<<20 + 1, 1 << 30, 1<<30 + 1, 0xFFFFFFF0, 0xFFFFFFFF} {
				toks = append(toks, short(result(damage(data, true, func(d []byte) []byte { le.PutUint32(d[layers+96*i+off:], v); return d }))))
			}
		}
		line("layer %d u32 fields x13 values: %s", i, strings.Join(toks, " "))
	}

	// The segments: a first layer before the end of the last, a count of zero, a kmodel of length zero, past the layers, off the 128-byte boundary.
	seg := func(name string, change func(rec []byte)) {
		line("segment %s: %s", name, short(result(damage(data, true, func(d []byte) []byte { change(d[segs:]); return d }))))
	}
	seg("first 0", func(r []byte) { le.PutUint32(r[0:], 0) })
	seg("count 0", func(r []byte) { le.PutUint32(r[4:], 0) })
	seg("count past the layers", func(r []byte) { le.PutUint32(r[4:], 100) })
	seg("kmodel length 0", func(r []byte) { le.PutUint32(r[12:], 0) })
	seg("kmodel offset +16", func(r []byte) { le.PutUint32(r[8:], le.Uint32(r[8:])+16) })
	seg("kmodel offset +128", func(r []byte) { le.PutUint32(r[8:], le.Uint32(r[8:])+128) })
	seg("kmodel offset -128", func(r []byte) { le.PutUint32(r[8:], le.Uint32(r[8:])-128) })
	seg("kmodel length +1", func(r []byte) { le.PutUint32(r[12:], le.Uint32(r[12:])+1) })
	seg("kmodel length -1", func(r []byte) { le.PutUint32(r[12:], le.Uint32(r[12:])-1) })
	seg("kmodel to the very end", func(r []byte) { le.PutUint32(r[8:], uint32(len(data))-128); le.PutUint32(r[12:], 128) })
	seg("kmodel one byte past the end", func(r []byte) { le.PutUint32(r[8:], uint32(len(data))-128); le.PutUint32(r[12:], 129) })

	// Extras: a tag with bytes after the zeros, with no zeros, empty; data at the edge of the file, one byte past, off the 16-byte boundary.
	ext := func(name string, change func(rec []byte)) {
		line("extra %s: %s", name, short(result(damage(data, true, func(d []byte) []byte { change(d[extras:]); return d }))))
	}
	ext("empty tag", func(r []byte) { copy(r[:8], make([]byte, 8)) })
	ext("tag with a zero in the middle", func(r []byte) { copy(r[:8], "a\x00b\x00\x00\x00\x00\x00") })
	ext("tag of 8 bytes", func(r []byte) { copy(r[:8], "12345678") })
	ext("offset +1", func(r []byte) { le.PutUint32(r[8:], le.Uint32(r[8:])+1) })
	ext("offset +16", func(r []byte) { le.PutUint32(r[8:], le.Uint32(r[8:])+16) })
	ext("offset at the end, length 0", func(r []byte) { le.PutUint32(r[8:], uint32(len(data))); le.PutUint32(r[12:], 0) })
	ext("offset at the end, length 1", func(r []byte) { le.PutUint32(r[8:], uint32(len(data))); le.PutUint32(r[12:], 1) })
	ext("length +1000", func(r []byte) { le.PutUint32(r[12:], le.Uint32(r[12:])+1000) })

	// Tensor sizes: a side at the limit of 1<<20 and one over, a product at the limit of 1<<30 and one over.
	shape := func(name string, h, w, c uint32) {
		line("layer 1 in %s: %s", name, short(result(damage(data, true, func(d []byte) []byte {
			le.PutUint32(d[layers+96+4:], h)
			le.PutUint32(d[layers+96+8:], w)
			le.PutUint32(d[layers+96+12:], c)
			return d
		}))))
	}
	shape("1x1x1048576", 1, 1, 1<<20)
	shape("1x1x1048577", 1, 1, 1<<20+1)
	shape("1048576x1x1", 1<<20, 1, 1)
	shape("1x1048577x1", 1, 1<<20+1, 1)
	shape("1024x1024x1024", 1024, 1024, 1024)
	shape("1024x1024x1025", 1024, 1024, 1025)
	shape("1x1x0", 1, 1, 0)
	shape("0x0x0", 0, 0, 0)
	shape("max", 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)

	// A table of Concat offsets with a hole, with an offset outside the file, with the input count zero, and Logistic and Concat tables in a layer of
	// another kind.
	concat := layers + 96*9
	line("concat table offset 0 (no tables): %s", short(result(damage(data, true, func(d []byte) []byte { le.PutUint32(d[concat+88:], 0); return d }))))
	line("concat from count 0: %s", short(result(damage(data, true, func(d []byte) []byte { d[concat+47] = 0; return d }))))
	line("concat from count 1: %s", short(result(damage(data, true, func(d []byte) []byte { d[concat+47] = 1; return d }))))
	line("concat from count 3: %s", short(result(damage(data, true, func(d []byte) []byte { d[concat+47] = 3; return d }))))
	line("concat from count 255: %s", short(result(damage(data, true, func(d []byte) []byte { d[concat+47] = 255; return d }))))
	for i := 0; i < nLayers; i++ {
		tbl := le.Uint32(data[layers+96*9+88:])
		line("layer %d given the concat table: %s", i, short(result(damage(data, true, func(d []byte) []byte { le.PutUint32(d[layers+96*i+88:], tbl); return d }))))
	}
	compareGolden(t, "golden_errors.txt", "# Parse of one file damaged in many ways (KGRAPH_GOLDEN_UPDATE=1 rewrites it). F: malformed file, V: version, C: checksum, A: address, B: byte order; ok:<hash of what was parsed>\n", lines)
}

// TestGoldenCut records what Parse says about files cut at every length with their size and checksum repaired: one whose last extra is empty (so that
// its offset is the end of the file), one that ends in a kmodel, and one of a single layer, cut where each of its tensors ends.
func TestGoldenCut(t *testing.T) {
	var lines []string
	le := binary.LittleEndian
	for _, f := range goldenFixtures(t) {
		if f.name != "sink_extra_empty_last" && f.name != "sink_segment_last_layer" && f.name != "tiny" {
			continue
		}
		data := encodeFixture(t, f)
		lines = append(lines, fmt.Sprintf("%s pristine: %s", f.name, result(data)))
		var cut []string
		for n := 64; n <= len(data); n++ {
			cut = append(cut, short(result(damage(data, true, func(d []byte) []byte { d = d[:n]; le.PutUint32(d[8:], uint32(n)); return d }))))
		}
		lines = append(lines, fmt.Sprintf("%s cut to 64..%d bytes: %s", f.name, len(data), strings.Join(cut, " ")))
	}
	// A file of one layer, cut where one of its tensors ends, with the counts of the other two set to zero: the tensor is the last block of the file.
	var tiny goldenFixture
	for _, f := range goldenFixtures(t) {
		if f.name == "tiny" {
			tiny = f
		}
	}
	data := encodeFixture(t, tiny)
	rec := int(le.Uint32(data[20:]))
	for _, tensor := range []struct {
		name       string
		off, count int
		unit       uint32
	}{{"weights", 64, 68, 1}, {"bias", 72, 76, 4}, {"requant", 80, 84, 8}} {
		for _, delta := range []int{-1, 0, 1} {
			res := result(damage(data, true, func(d []byte) []byte {
				for _, c := range []int{68, 76, 84} {
					if c != tensor.count {
						le.PutUint32(d[rec+c:], 0)
					}
				}
				end := int(le.Uint32(d[rec+tensor.off:]) + le.Uint32(d[rec+tensor.count:])*tensor.unit)
				if end+delta > len(d) {
					return d
				}
				d = d[:end+delta]
				le.PutUint32(d[8:], uint32(len(d)))
				return d
			}))
			lines = append(lines, fmt.Sprintf("tiny, only the %s kept, cut %+d bytes from its end: %s", tensor.name, delta, short(res)))
		}
	}
	compareGolden(t, "golden_cut.txt", "# Parse of the files cut at every length, size and checksum repaired (KGRAPH_GOLDEN_UPDATE=1 rewrites it)\n", lines)
}

// TestGoldenEncodeErrors records what Encode says about graphs, segments and extras it refuses.
func TestGoldenEncodeErrors(t *testing.T) {
	var lines []string
	line := func(format string, args ...any) { lines = append(lines, fmt.Sprintf(format, args...)) }
	res := func(data []byte, err error) string {
		if err != nil {
			return "error: " + err.Error()
		}
		return fmt.Sprintf("ok %d bytes %s", len(data), sum(data)[:8])
	}
	encode := func(g *qnet.Graph, segs []kgraph.Segment, extras ...kgraph.Extra) string {
		data, err := kgraph.Encode(g, segs, extras...)
		return res(data, err)
	}
	seg := func(first, count, n int) kgraph.Segment {
		return kgraph.Segment{First: first, Count: count, Kmodel: blob(uint32(first+count+n), n)}
	}
	g := sink(t)
	line("valid: %s", encode(g, []kgraph.Segment{seg(0, 2, 300)}))
	for _, c := range []struct {
		name string
		segs []kgraph.Segment
	}{
		{"first before the end of the last", []kgraph.Segment{seg(0, 3, 10), seg(2, 2, 10)}},
		{"out of order", []kgraph.Segment{seg(4, 2, 10), seg(0, 2, 10)}},
		{"count 0", []kgraph.Segment{seg(0, 0, 10)}},
		{"count negative", []kgraph.Segment{seg(0, -1, 10)}},
		{"first negative", []kgraph.Segment{seg(-1, 2, 10)}},
		{"past the last layer by one", []kgraph.Segment{seg(0, 11, 10)}},
		{"ends at the last layer", []kgraph.Segment{seg(5, 5, 10)}},
		{"starts after the last layer", []kgraph.Segment{seg(10, 1, 10)}},
		{"no kmodel", []kgraph.Segment{{First: 0, Count: 2}}},
		{"second one bad", []kgraph.Segment{seg(0, 2, 10), {First: 2, Count: 1}}},
		{"adjacent, touching", []kgraph.Segment{seg(0, 2, 10), seg(2, 2, 10)}},
	} {
		line("segments %s: %s", c.name, encode(g, c.segs))
	}
	for _, tag := range []string{"", "a", "12345678", "123456789", "a tag too long", "x\x00y", "\x00"} {
		line("extra tag %q: %s", tag, encode(g, nil, kgraph.Extra{Tag: tag, Data: []byte{1}}))
	}
	line("two extras, the second bad: %s", encode(g, nil, kgraph.Extra{Tag: "a"}, kgraph.Extra{Tag: ""}))
	line("duplicate tags: %s", encode(g, nil, kgraph.Extra{Tag: "a", Data: []byte{1}}, kgraph.Extra{Tag: "a", Data: []byte{2}}))

	// Graphs the format cannot hold or qnet refuses.
	line("empty graph: %s", encode(&qnet.Graph{}, nil))
	s := qi8.Shape{H: 4, W: 4, C: 2}
	q := qnet.Quant{Scale: 0.1}
	line("a resize layer: %s", encode(&qnet.Graph{Layers: []qnet.Layer{
		{Kind: qnet.ReLU, In: s, Out: s, InQ: q, OutQ: q},
		{Kind: qnet.ResizeNearest, In: s, Out: qi8.Shape{H: 8, W: 8, C: 2}, InQ: q, OutQ: q},
	}}, nil))
	line("a mean layer: %s", encode(&qnet.Graph{Layers: []qnet.Layer{
		{Kind: qnet.ReLU, In: s, Out: s, InQ: q, OutQ: q},
		{Kind: qnet.Mean, In: s, Out: qi8.Shape{H: 1, W: 1, C: 2}, InQ: q, OutQ: q, RQ: qi8.Requant{Mult: 1 << 30, Shift: 1}},
	}}, nil))
	mutate := func(name string, change func(g *qnet.Graph)) {
		g := sink(t)
		change(g)
		line("%s: %s", name, encode(g, []kgraph.Segment{seg(0, 2, 300)}))
	}
	mutate("no change", func(g *qnet.Graph) {})
	mutate("weights one short", func(g *qnet.Graph) { g.Layers[0].Weights = g.Layers[0].Weights[1:] })
	mutate("bias nil", func(g *qnet.Graph) { g.Layers[0].Bias = nil })
	mutate("bias one short", func(g *qnet.Graph) { g.Layers[1].Bias = g.Layers[1].Bias[1:] })
	mutate("requant one short", func(g *qnet.Graph) { g.Layers[1].Requant = g.Layers[1].Requant[1:] })
	mutate("layer on the KPU with no parameters", func(g *qnet.Graph) { g.Layers[0].Weights, g.Layers[0].Bias, g.Layers[0].Requant = nil, nil, nil })
	mutate("CPU layer with no parameters", func(g *qnet.Graph) { g.Layers[1].Weights, g.Layers[1].Bias, g.Layers[1].Requant = nil, nil, nil })
	mutate("outputs empty", func(g *qnet.Graph) { g.Outputs = []int{} })
	mutate("output out of range", func(g *qnet.Graph) { g.Outputs = []int{10} })
	mutate("output negative", func(g *qnet.Graph) { g.Outputs = []int{-1} })
	mutate("kernel 256", func(g *qnet.Graph) { g.Layers[0].KH = 256 })
	mutate("stride 256", func(g *qnet.Graph) { g.Layers[0].StrideH = 256 })
	mutate("axis 3", func(g *qnet.Graph) { g.Layers[9].Axis = 3 })
	mutate("pads 65536", func(g *qnet.Graph) { g.Layers[6].Pads[0] = 65536 })
	mutate("pads 65535", func(g *qnet.Graph) { g.Layers[6].Pads = [6]int{65535, 0, 0, 0, 0, 0} })
	mutate("pads negative", func(g *qnet.Graph) { g.Layers[6].Pads[2] = -1 })
	mutate("from entry beyond the layer", func(g *qnet.Graph) { g.Layers[9].From = []int{7, 9} })
	mutate("logistic params nil", func(g *qnet.Graph) { g.Layers[8].LogisticParams = nil })
	mutate("rescale shorter than the inputs", func(g *qnet.Graph) { g.Layers[9].Rescale = g.Layers[9].Rescale[:1] })
	mutate("activation min above max", func(g *qnet.Graph) { g.Layers[0].ActMin, g.Layers[0].ActMax = 5, -5 })
	mutate("shape zero", func(g *qnet.Graph) { g.Layers[0].In.H = 0 })
	mutate("shape negative", func(g *qnet.Graph) { g.Layers[0].In.H = -1 })
	mutate("quant scale NaN", func(g *qnet.Graph) { g.Layers[0].InQ.Scale = float32(math.NaN()) })
	// Limits Encode checks itself, with graphs qnet accepts: a kernel, a stride and a pad at and over the widths of the fields.
	single := func(l qnet.Layer) *qnet.Graph {
		out, err := l.OutShape()
		if err != nil {
			t.Fatal(err)
		}
		l.Out = out
		return bind(t, &qnet.Graph{Layers: []qnet.Layer{l}}, 2)
	}
	for _, k := range []int{255, 256} {
		q := qnet.Quant{Scale: 0.1}
		g := single(qnet.Layer{Kind: qnet.Conv2D, In: qi8.Shape{H: k, W: 1, C: 1}, Out: qi8.Shape{C: 1}, InQ: q, OutQ: q, KH: k, KW: 1, StrideH: 1, StrideW: 1, Padding: qi8.PaddingValid, ActMin: -128, ActMax: 127})
		line("kernel height %d: %s", k, encode(g, nil))
		g = single(qnet.Layer{Kind: qnet.Conv2D, In: qi8.Shape{H: 1, W: 1, C: 1}, Out: qi8.Shape{C: 1}, InQ: q, OutQ: q, KH: 1, KW: 1, StrideH: 1, StrideW: k, Padding: qi8.PaddingSame, ActMin: -128, ActMax: 127})
		line("stride width %d: %s", k, encode(g, nil))
	}
	for _, p := range []int{65535, 65536} {
		q := qnet.Quant{Scale: 0.1}
		for _, k := range []int{0, 5} {
			var pads [6]int
			pads[k] = p
			g := single(qnet.Layer{Kind: qnet.Pad, In: qi8.Shape{H: 2, W: 2, C: 2}, InQ: q, OutQ: q, Pads: pads, PadValue: 3})
			line("pad %d at %d: %s", p, k, encode(g, nil))
		}
	}
	for _, s := range []qi8.Shape{{H: 1, W: 1, C: 1 << 20}, {H: 1, W: 1, C: 1<<20 + 1}, {H: 1<<20 + 1, W: 1, C: 1}, {H: 1, W: 1<<20 + 1, C: 1}, {H: 1, W: 1, C: 1<<32 - 1}, {H: 1, W: 1, C: 1 << 32}} {
		q := qnet.Quant{Scale: 0.1}
		line("ReLU over %v: %s", s, encode(single(qnet.Layer{Kind: qnet.ReLU, In: s, Out: s, InQ: q, OutQ: q}), nil))
	}
	compareGolden(t, "golden_encode_errors.txt", "# Encode of graphs, segments and extras it refuses (KGRAPH_GOLDEN_UPDATE=1 rewrites it)\n", lines)
}

// TestEncodeParseAllocations pins the allocations of Encode and of Parse for one fixture, as measured before Parse and Encode were split: the split must
// not add any.
func TestEncodeParseAllocations(t *testing.T) {
	var fx goldenFixture
	for _, f := range goldenFixtures(t) {
		if f.name == "sink_extras" {
			fx = f
		}
	}
	data := encodeFixture(t, fx)
	enc := testing.AllocsPerRun(20, func() {
		if _, err := kgraph.Encode(fx.graph, fx.segs, fx.extras...); err != nil {
			t.Fatal(err)
		}
	})
	par := testing.AllocsPerRun(20, func() {
		if _, err := kgraph.Parse(data); err != nil {
			t.Fatal(err)
		}
	})
	t.Logf("allocations: Encode %v, Parse %v", enc, par)
	if int(enc) > encodeAllocs || int(par) > parseAllocs {
		t.Errorf("allocations: Encode %v (was %d), Parse %v (was %d)", enc, encodeAllocs, par, parseAllocs)
	}
}

// encodeAllocs and parseAllocs are the allocations of Encode and Parse for the sink_extras fixture, measured on the code before the split.
const (
	encodeAllocs = 3
	parseAllocs  = 11
)

var _ = errors.Is
