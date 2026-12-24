// Package kgraph is the one-file form of a qnet graph compiled for the
// K210's KPU: the graph's layers, the kmodel of every KPU segment, the
// parameters of the layers the CPU runs, and tagged extras (a detector's
// anchors). A host writes it (Encode, or compile.Backend.File); a board
// holds it once in memory and runs it in place (Parse, NewBackend, then
// qnet.NewRunner on File.Graph): nothing in it is copied or compiled on the
// device.
//
// # Layout (little-endian)
//
//	header, 64 bytes
//	   0 "KGRF"   4 version (1)   8 file size   12 CRC-32 (IEEE) of bytes 16…
//	  16 layers:   count, table offset
//	  24 segments: count, table offset
//	  32 outputs:  count, table offset (u32 layer indices; 0 = the last layer)
//	  40 extras:   count, table offset
//	layer record, 96 bytes
//	   0 kind, padding, rounding, flags (1 = TiesUp)          (u8 each)
//	   4 In H, W, C   16 Out H, W, C                           (u32 each)
//	  28 InQ scale  32 OutQ scale                              (float32)
//	  36 InQ zero point, OutQ zero point, ActMin, ActMax       (i8 each)
//	  40 KH, KW, StrideH, StrideW                              (u8 each)
//	  44 WZP, PadValue (i8), Axis, number of From entries      (u8)
//	  48 Pads                                                  (6 × u16)
//	  60 From offset (i32 entries; none = the previous layer)
//	  64 weights offset, length (bytes)
//	  72 bias offset, count (i32)   80 requant offset, count (Mult, Shift i32)
//	  88 table offset: Logistic's 256-byte table; Concat's u32 offsets, one
//	     per input, of 256-byte rescale maps (0 = copy); 0 = none
//	segment record, 16 bytes: first layer, layer count, kmodel offset, length
//	extra record, 16 bytes:   tag (8 bytes, zero padded), offset, length
//
// Kmodels lie at multiples of 128 bytes, everything else at multiples of
// 16, so with the file at a 128-byte-aligned address the KPU reads the
// weights where they are and the CPU tables are usable as int32 and float32
// in place. The layers of a KPU segment carry no parameters: their kmodel
// holds them.
package kgraph

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"math"

	"github.com/itohio/EasyRobot/x/math/nn/qnet"
)

// Align is the alignment of the kmodels inside the file, and of the address
// the file must be held at (the KPU fetches weights from 128-byte-aligned
// addresses).
const Align = 128

const (
	magic      = "KGRF"
	version    = 1
	headerSize = 64
	layerSize  = 96
	segSize    = 16
	extraSize  = 16
	tableAlign = 16
	tagSize    = 8
	maxDim     = 1 << 20 // a tensor side or channel count
	maxLen     = 1 << 30 // a tensor's bytes
	mapSize    = 256     // bytes of a Logistic table or of a Concat rescale map
)

// The file is little-endian. A header of headerSize bytes (the magic, then
// the words below) is followed by four tables, a record per entry, in the
// order of the tab* constants, and by the blocks the records point at: layer
// parameters, From lists, Logistic and Concat tables, kmodels, extras. Every
// offset counts from the start of the file.
const (
	hdrVersion     = 4  // u32, version
	hdrFileSize    = 8  // u32, the file's length in bytes
	hdrCRC         = 12 // u32, CRC-32 (IEEE) of the file from hdrTables on
	hdrTables      = 16 // the four tables: u32 count, u32 offset, each
	hdrTableStride = 8  // bytes of one table's count and offset
)

// The tables of the file, in the order of their words in the header.
const (
	tabLayers = iota
	tabSegments
	tabOutputs
	tabExtras
	numTables
)

// outputSize is the record of the outputs table: a u32 layer index.
const outputSize = 4

// recordSize is the size of one record of each table.
var recordSize = [numTables]int{tabLayers: layerSize, tabSegments: segSize, tabOutputs: outputSize, tabExtras: extraSize}

// A layer record of layerSize bytes. Shapes are three u32 (H, W, C); the
// block offsets are u32, and a block's count follows its offset. Zero counts
// and offsets mean no block.
const (
	recKind       = 0  // u8, qnet.Kind
	recPadding    = 1  // u8, qi8.Padding
	recRound      = 2  // u8, qi8.Rounding
	recFlags      = 3  // u8, flag* bits
	recIn         = 4  // input shape, then the output shape at recOut
	recOut        = 16 // output shape
	recInScale    = 28 // f32 bits, input quantisation scale
	recOutScale   = 32 // f32 bits, output quantisation scale
	recInZP       = 36 // i8, input zero point
	recOutZP      = 37 // i8, output zero point
	recActMin     = 38 // i8, activation range
	recActMax     = 39 // i8
	recKH         = 40 // u8, kernel height
	recKW         = 41 // u8, kernel width
	recStrideH    = 42 // u8
	recStrideW    = 43 // u8
	recWZP        = 44 // i8, weight zero point
	recPadValue   = 45 // i8, Pad's fill value
	recAxis       = 46 // u8, Concat axis
	recFromCount  = 47 // u8, number of inputs
	recPads       = 48 // six u16, Pad's pads
	recFrom       = 60 // u32 offset of the From list: i32 layer indices
	recWeights    = 64 // u32 offset of the weights, then their byte count
	recBias       = 72 // u32 offset of the bias, then its count (i32 each)
	recRequant    = 80 // u32 offset of the requant entries, then their count (8 bytes each)
	recTable      = 88 // u32 offset of the Logistic table, or of a Concat's rescale offsets
	recWeightsLen = recWeights + 4
	recBiasLen    = recBias + 4
	recRequantLen = recRequant + 4
)

// flagTiesUp is the bit of the record's flags byte for qnet.Layer.TiesUp.
const flagTiesUp = 1

// A segment record of segSize bytes, u32 each.
const (
	segFirst    = 0  // the first layer
	segCount    = 4  // the number of layers
	segKmodel   = 8  // offset of the kmodel
	segKmodelLn = 12 // its length in bytes
)

// An extra record of extraSize bytes.
const (
	extTag  = 0  // tagSize bytes, zero-padded
	extData = 8  // u32 offset of the block
	extLen  = 12 // u32 length of the block in bytes
)

var (
	// ErrFormat reports a file that is not a kgraph file or whose tables
	// are inconsistent, and segments or extras Encode cannot write.
	ErrFormat = errors.New("kgraph: malformed file")
	// ErrVersion reports a file of another format version.
	ErrVersion = errors.New("kgraph: unsupported version")
	// ErrChecksum reports a file whose contents do not match its checksum.
	ErrChecksum = errors.New("kgraph: checksum mismatch")
	// ErrAlign reports a file held at an address that is not a multiple of
	// Align.
	ErrAlign = errors.New("kgraph: the file must be held at a 128-byte-aligned address")
	// ErrByteOrder reports a big-endian machine: the file's int32 tables
	// are used in place.
	ErrByteOrder = errors.New("kgraph: the file is little-endian, the machine is not")
	// ErrUnsupported reports a layer kind the format does not hold.
	ErrUnsupported = errors.New("kgraph: layer kind not supported by the format")
)

// Segment is a run of graph layers the KPU executes as one kmodel.
type Segment struct {
	First, Count int
	// Kmodel is the segment's kmodel v3 file: one input (the first layer's
	// In as CHW uint8) and one main-memory output (the last layer's Out).
	// In a parsed File it lies inside the file.
	Kmodel []byte
}

// Extra is a tagged block of bytes the application interprets (Tag is at
// most 8 bytes).
type Extra struct {
	Tag  string
	Data []byte
}

// supported reports whether the layer record holds everything kind k needs.
func supported(k qnet.Kind) bool {
	switch k {
	case qnet.Conv2D, qnet.DepthwiseConv2D, qnet.MaxPool2D, qnet.AvgPool2D, qnet.ReLU, qnet.ReLU6,
		qnet.Reshape, qnet.Logistic, qnet.Concat, qnet.Pad:
		return true
	}
	return false
}

// markKPU checks that segs are ordered, disjoint, non-empty runs of the
// len(onKPU) layers with a kmodel each, and sets onKPU for the layers they
// hold.
func markKPU(onKPU []bool, segs []Segment) error {
	nLayers := len(onKPU)
	next := 0
	for k, s := range segs {
		if s.First < next || s.Count <= 0 || s.First+s.Count > nLayers || len(s.Kmodel) == 0 {
			return fmt.Errorf("%w: segment %d (layers %d+%d of %d, %d kmodel bytes)", ErrFormat, k, s.First, s.Count, nLayers, len(s.Kmodel))
		}
		for i := s.First; i < s.First+s.Count; i++ {
			onKPU[i] = true
		}
		next = s.First + s.Count
	}
	return nil
}

// checkExtras checks that every tag is 1 to tagSize bytes.
func checkExtras(extras []Extra) error {
	for _, e := range extras {
		if len(e.Tag) == 0 || len(e.Tag) > tagSize {
			return fmt.Errorf("%w: extra tag %q (1 to %d bytes)", ErrFormat, e.Tag, tagSize)
		}
	}
	return nil
}

// tableSpan is a table of the file: its number of records and its offset.
type tableSpan struct{ n, off int }

// layout places the four tables one after the other behind the header, given
// their record counts, and returns them with the length of the file up to
// the end of the last table.
func layout(counts [numTables]int) (spans [numTables]tableSpan, end int) {
	end = headerSize
	for k, n := range counts {
		spans[k] = tableSpan{n, end}
		end += recordSize[k] * n
	}
	return spans, end
}

// checkLayer checks that layer i is of a kind the format holds and that its
// shapes, geometry and pads fit the fields of the record.
func checkLayer(i int, l *qnet.Layer) error {
	if !supported(l.Kind) {
		return fmt.Errorf("%w: layer %d (%v)", ErrUnsupported, i, l.Kind)
	}
	for _, v := range [...]int{l.In.H, l.In.W, l.In.C, l.Out.H, l.Out.W, l.Out.C} {
		if v < 0 || int64(v) > math.MaxUint32 {
			return fmt.Errorf("%w: layer %d shape", ErrFormat, i)
		}
	}
	for _, v := range [...]int{l.KH, l.KW, l.StrideH, l.StrideW, l.Axis, len(l.From)} {
		if v < 0 || v > math.MaxUint8 {
			return fmt.Errorf("%w: layer %d geometry", ErrFormat, i)
		}
	}
	for _, v := range l.Pads {
		if v < 0 || v > math.MaxUint16 {
			return fmt.Errorf("%w: layer %d pads", ErrFormat, i)
		}
	}
	return nil
}

// putLayerFields writes the fields of l that the record holds itself: kind,
// shapes, quantisation, geometry and pads.
func putLayerFields(rec []byte, l *qnet.Layer) {
	le := binary.LittleEndian
	rec[recKind], rec[recPadding], rec[recRound] = byte(l.Kind), byte(l.Padding), byte(l.Round)
	if l.TiesUp {
		rec[recFlags] |= flagTiesUp
	}
	for k, v := range [...]int{l.In.H, l.In.W, l.In.C, l.Out.H, l.Out.W, l.Out.C} {
		le.PutUint32(rec[recIn+4*k:], uint32(v))
	}
	le.PutUint32(rec[recInScale:], math.Float32bits(l.InQ.Scale))
	le.PutUint32(rec[recOutScale:], math.Float32bits(l.OutQ.Scale))
	rec[recInZP], rec[recOutZP], rec[recActMin], rec[recActMax] = byte(l.InQ.ZP), byte(l.OutQ.ZP), byte(l.ActMin), byte(l.ActMax)
	rec[recKH], rec[recKW], rec[recStrideH], rec[recStrideW] = byte(l.KH), byte(l.KW), byte(l.StrideH), byte(l.StrideW)
	rec[recWZP], rec[recPadValue], rec[recAxis], rec[recFromCount] = byte(l.WZP), byte(l.PadValue), byte(l.Axis), byte(len(l.From))
	for k, v := range l.Pads {
		le.PutUint16(rec[recPads+2*k:], uint16(v))
	}
}

// putFrom appends the From list of l to w and points rec at it.
func putFrom(w *writer, rec []byte, l *qnet.Layer) {
	if len(l.From) == 0 {
		return
	}
	b := make([]byte, 4*len(l.From))
	for k, v := range l.From {
		binary.LittleEndian.PutUint32(b[4*k:], uint32(int32(v)))
	}
	binary.LittleEndian.PutUint32(rec[recFrom:], w.add(b, tableAlign))
}

// putTensors appends the weights, bias and requant entries of l to w and
// points rec at them.
func putTensors(w *writer, rec []byte, l *qnet.Layer) {
	le := binary.LittleEndian
	if len(l.Weights) > 0 {
		b := make([]byte, len(l.Weights))
		for k, v := range l.Weights {
			b[k] = byte(v)
		}
		le.PutUint32(rec[recWeights:], w.add(b, tableAlign))
		le.PutUint32(rec[recWeightsLen:], uint32(len(b)))
	}
	if len(l.Bias) > 0 {
		b := make([]byte, 4*len(l.Bias))
		for k, v := range l.Bias {
			le.PutUint32(b[4*k:], uint32(v))
		}
		le.PutUint32(rec[recBias:], w.add(b, tableAlign))
		le.PutUint32(rec[recBiasLen:], uint32(len(l.Bias)))
	}
	if len(l.Requant) > 0 {
		b := make([]byte, 8*len(l.Requant))
		for k, v := range l.Requant {
			le.PutUint32(b[8*k:], uint32(v.Mult))
			le.PutUint32(b[8*k+4:], uint32(v.Shift))
		}
		le.PutUint32(rec[recRequant:], w.add(b, tableAlign))
		le.PutUint32(rec[recRequantLen:], uint32(len(l.Requant)))
	}
}

// putLayerTable appends a Logistic layer's table, or a Concat layer's
// rescale maps and the offsets that lead to them, to w and points rec at it.
func putLayerTable(w *writer, rec []byte, l *qnet.Layer) {
	le := binary.LittleEndian
	switch {
	case l.Kind == qnet.Logistic:
		t := l.LogisticParams.Table
		b := make([]byte, len(t))
		for k, v := range t {
			b[k] = byte(v)
		}
		le.PutUint32(rec[recTable:], w.add(b, tableAlign))
	case l.Kind == qnet.Concat && l.Rescale != nil:
		offs := make([]byte, 4*len(l.Rescale))
		for k, m := range l.Rescale {
			if m == nil {
				continue
			}
			b := make([]byte, len(m))
			for j, v := range m {
				b[j] = byte(v)
			}
			le.PutUint32(offs[4*k:], w.add(b, tableAlign))
		}
		le.PutUint32(rec[recTable:], w.add(offs, tableAlign))
	}
}

// encodeLayer writes the record of layer i of the graph at offset at, and
// the blocks it points at behind what w holds. The parameters of a layer that
// onKPU holds are left out.
func encodeLayer(w *writer, at, i int, l *qnet.Layer, onKPU bool) error {
	if err := checkLayer(i, l); err != nil {
		return err
	}
	rec := make([]byte, layerSize)
	putLayerFields(rec, l)
	putFrom(w, rec, l)
	if !onKPU {
		putTensors(w, rec, l)
	}
	putLayerTable(w, rec, l)
	copy(w.buf[at:], rec)
	return nil
}

// encodeSegments appends the kmodels of segs to w, aligned to Align, and
// writes the segments table t.
func encodeSegments(w *writer, t tableSpan, segs []Segment) {
	le := binary.LittleEndian
	for k, s := range segs {
		off := w.add(s.Kmodel, Align)
		rec := w.buf[t.off+segSize*k:]
		le.PutUint32(rec[segFirst:], uint32(s.First))
		le.PutUint32(rec[segCount:], uint32(s.Count))
		le.PutUint32(rec[segKmodel:], off)
		le.PutUint32(rec[segKmodelLn:], uint32(len(s.Kmodel)))
	}
}

// encodeOutputs writes the outputs table t.
func encodeOutputs(w *writer, t tableSpan, outs []int) {
	for k, v := range outs {
		binary.LittleEndian.PutUint32(w.buf[t.off+outputSize*k:], uint32(v))
	}
}

// encodeExtras appends the blocks of extras to w, aligned to tableAlign, and
// writes the extras table t.
func encodeExtras(w *writer, t tableSpan, extras []Extra) {
	le := binary.LittleEndian
	for k, e := range extras {
		off := w.add(e.Data, tableAlign)
		rec := w.buf[t.off+extraSize*k:]
		copy(rec[extTag:extTag+tagSize], e.Tag)
		le.PutUint32(rec[extData:], off)
		le.PutUint32(rec[extLen:], uint32(len(e.Data)))
	}
}

// finishFile writes the header of the file h, which holds the tables of
// spans, and returns h: the magic, version, length, the tables' counts and
// offsets, and the checksum. A file of 4 GiB or more is refused.
func finishFile(h []byte, spans [numTables]tableSpan) ([]byte, error) {
	le := binary.LittleEndian
	if int64(len(h)) > math.MaxUint32 {
		return nil, fmt.Errorf("%w: %d bytes", ErrFormat, len(h))
	}
	copy(h, magic)
	le.PutUint32(h[hdrVersion:], version)
	le.PutUint32(h[hdrFileSize:], uint32(len(h)))
	for k, s := range spans {
		le.PutUint32(h[hdrTables+hdrTableStride*k:], uint32(s.n))
		le.PutUint32(h[hdrTables+hdrTableStride*k+4:], uint32(s.off))
	}
	le.PutUint32(h[hdrCRC:], crc32.ChecksumIEEE(h[hdrTables:]))
	return h, nil
}

// Encode writes g, compiled into segs, as one file. g must be valid with
// its parameters bound; segs are ordered, disjoint runs of its layers. The
// layers inside segments are written without parameters.
func Encode(g *qnet.Graph, segs []Segment, extras ...Extra) ([]byte, error) {
	if err := g.Validate(); err != nil {
		return nil, err
	}
	onKPU := make([]bool, len(g.Layers))
	if err := markKPU(onKPU, segs); err != nil {
		return nil, err
	}
	if err := checkExtras(extras); err != nil {
		return nil, err
	}
	spans, end := layout([numTables]int{len(g.Layers), len(segs), len(g.Outputs), len(extras)})
	w := writer{buf: make([]byte, end)}

	for i := range g.Layers {
		if err := encodeLayer(&w, spans[tabLayers].off+layerSize*i, i, &g.Layers[i], onKPU[i]); err != nil {
			return nil, err
		}
	}
	encodeSegments(&w, spans[tabSegments], segs)
	encodeOutputs(&w, spans[tabOutputs], g.Outputs)
	encodeExtras(&w, spans[tabExtras], extras)
	return finishFile(w.buf, spans)
}

// writer appends aligned blocks to the file being built.
type writer struct{ buf []byte }

// add appends b at the next multiple of align and returns its offset.
func (w *writer) add(b []byte, align int) uint32 {
	for len(w.buf)%align != 0 {
		w.buf = append(w.buf, 0)
	}
	off := len(w.buf)
	w.buf = append(w.buf, b...)
	return uint32(off)
}

// Float32s returns v as little-endian bytes, for an Extra.
func Float32s(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return b
}
