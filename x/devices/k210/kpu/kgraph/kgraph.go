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
	"errors"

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
