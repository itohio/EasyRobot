package kgraph

import (
	"encoding/binary"
	"hash/crc32"
	"math"
	"unsafe"

	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

// File is a parsed kgraph file. Graph's parameters, the segments' kmodels
// and the extras lie inside the file's bytes, which must stay alive and
// unchanged while the File is used.
type File struct {
	// Graph is the compiled graph. The layers of KPU segments carry no
	// parameters: run it with qnet.NewRunner and the backend of NewBackend.
	Graph    qnet.Graph
	Segments []Segment
	extras   []Extra
}

// Extra returns the block tagged tag, or nil.
func (f *File) Extra(tag string) []byte {
	for _, e := range f.extras {
		if e.Tag == tag {
			return e.Data
		}
	}
	return nil
}

// ReadFloat32s decodes little-endian float32 values (an Extra written with
// Float32s) into a new slice; ok is false when b is not a whole number of
// values.
func ReadFloat32s(b []byte) (v []float32, ok bool) {
	if len(b)%4 != 0 {
		return nil, false
	}
	v = make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v, true
}

// littleEndian reports the byte order the program runs with: the int32
// tables are used in place, so the file's order must be the machine's.
func littleEndian() bool {
	x := uint16(1)
	return *(*byte)(unsafe.Pointer(&x)) == 1
}

// reader bounds-checks every access into the file.
type reader struct{ d []byte }

// at returns n bytes at off, a multiple of align; ok is false outside the
// file.
func (r reader) at(off, n uint64, align uint64) ([]byte, bool) {
	if off%align != 0 || off > uint64(len(r.d)) || n > uint64(len(r.d))-off {
		return nil, false
	}
	return r.d[off : off+n : off+n], true
}

func (r reader) u32(off int) uint32 { return binary.LittleEndian.Uint32(r.d[off:]) }

// checkHeader checks the magic, size, checksum, version, address alignment
// and byte order of a file, and returns the file's bytes, without any bytes
// after the file's size.
func checkHeader(data []byte) ([]byte, error) {
	if len(data) < headerSize || string(data[:4]) != magic {
		return nil, ErrFormat
	}
	le := binary.LittleEndian
	size := uint64(le.Uint32(data[hdrFileSize:]))
	if size < headerSize || size > uint64(len(data)) {
		return nil, ErrFormat
	}
	data = data[:size:size]
	if crc32.ChecksumIEEE(data[hdrTables:]) != le.Uint32(data[hdrCRC:]) {
		return nil, ErrChecksum
	}
	if le.Uint32(data[hdrVersion:]) != version {
		return nil, ErrVersion
	}
	if uintptr(unsafe.Pointer(unsafe.SliceData(data)))%Align != 0 {
		return nil, ErrAlign
	}
	if !littleEndian() {
		return nil, ErrByteOrder
	}
	return data, nil
}

// table is the records of one table of a file, and their number.
type table struct {
	b []byte
	n int
}

// readTables returns the four tables the header names, each checked to lie
// inside the file.
func readTables(r reader) (tables [numTables]table, err error) {
	for k := range tables {
		n := uint64(r.u32(hdrTables + hdrTableStride*k))
		b, ok := r.at(uint64(r.u32(hdrTables+hdrTableStride*k+4)), n*uint64(recordSize[k]), 4)
		if !ok {
			return tables, ErrFormat
		}
		tables[k] = table{b, int(n)}
	}
	return tables, nil
}

// word returns the u32 at off in a record.
func word(rec []byte, off int) uint64 { return uint64(binary.LittleEndian.Uint32(rec[off:])) }

// parseShapes reads the input and output shapes of a layer record, refusing
// sizes beyond any tensor.
func parseShapes(rec []byte, l *qnet.Layer) error {
	l.In = qi8.Shape{H: int(word(rec, recIn)), W: int(word(rec, recIn+4)), C: int(word(rec, recIn+8))}
	l.Out = qi8.Shape{H: int(word(rec, recOut)), W: int(word(rec, recOut+4)), C: int(word(rec, recOut+8))}
	for _, s := range [...]qi8.Shape{l.In, l.Out} {
		// Sizes far beyond any tensor would overflow the planner's sums.
		if max(s.H, s.W, s.C) > maxDim || uint64(s.H)*uint64(s.W)*uint64(s.C) > maxLen {
			return ErrFormat
		}
	}
	return nil
}

// parseQuant reads the quantisation of a layer's input and output and its
// activation range.
func parseQuant(rec []byte, l *qnet.Layer) {
	l.InQ = qnet.Quant{Scale: math.Float32frombits(uint32(word(rec, recInScale))), ZP: int8(rec[recInZP])}
	l.OutQ = qnet.Quant{Scale: math.Float32frombits(uint32(word(rec, recOutScale))), ZP: int8(rec[recOutZP])}
	l.ActMin, l.ActMax = int8(rec[recActMin]), int8(rec[recActMax])
}

// parseGeometry reads a layer's kernel, strides, weight zero point, Pad value,
// Concat axis and pads.
func parseGeometry(rec []byte, l *qnet.Layer) {
	l.KH, l.KW, l.StrideH, l.StrideW = int(rec[recKH]), int(rec[recKW]), int(rec[recStrideH]), int(rec[recStrideW])
	l.WZP, l.PadValue, l.Axis = int8(rec[recWZP]), int8(rec[recPadValue]), int(rec[recAxis])
	for k := range l.Pads {
		l.Pads[k] = int(binary.LittleEndian.Uint16(rec[recPads+2*k:]))
	}
}

// parseFrom reads the From list of a layer record.
func parseFrom(r reader, rec []byte, l *qnet.Layer) error {
	n := uint64(rec[recFromCount])
	if n == 0 {
		return nil
	}
	b, ok := r.at(word(rec, recFrom), 4*n, 4)
	if !ok {
		return ErrFormat
	}
	l.From = make([]int, n)
	for k := range l.From {
		l.From[k] = int(int32(binary.LittleEndian.Uint32(b[4*k:])))
	}
	return nil
}

// parseTensors points a layer's weights, bias and requant entries at their
// blocks inside the file; the file's int32 tables are used in place.
func parseTensors(r reader, rec []byte, l *qnet.Layer) error {
	if n := word(rec, recWeightsLen); n > 0 {
		b, ok := r.at(word(rec, recWeights), n, 1)
		if !ok {
			return ErrFormat
		}
		l.Weights = unsafe.Slice((*int8)(unsafe.Pointer(unsafe.SliceData(b))), len(b))
	}
	if n := word(rec, recBiasLen); n > 0 {
		b, ok := r.at(word(rec, recBias), 4*n, 4)
		if !ok {
			return ErrFormat
		}
		l.Bias = unsafe.Slice((*int32)(unsafe.Pointer(unsafe.SliceData(b))), n)
	}
	if n := word(rec, recRequantLen); n > 0 {
		b, ok := r.at(word(rec, recRequant), 8*n, 4)
		if !ok {
			return ErrFormat
		}
		l.Requant = unsafe.Slice((*qi8.Requant)(unsafe.Pointer(unsafe.SliceData(b))), n)
	}
	return nil
}

// parseLayerTable reads the table a layer record points at: a Logistic
// layer's 256-byte table, or a Concat layer's rescale maps. Any other kind
// has none.
func parseLayerTable(r reader, rec []byte, l *qnet.Layer) error {
	switch off := word(rec, recTable); {
	case off == 0:
	case l.Kind == qnet.Logistic:
		b, ok := r.at(off, mapSize, 1)
		if !ok {
			return ErrFormat
		}
		l.LogisticParams = (*qi8.LogisticParams)(unsafe.Pointer(unsafe.SliceData(b)))
	case l.Kind == qnet.Concat:
		return parseRescale(r, off, l)
	default:
		return ErrFormat
	}
	return nil
}

// parseRescale reads the rescale maps of a Concat layer: a u32 offset per
// input at off, zero for an input that needs no map.
func parseRescale(r reader, off uint64, l *qnet.Layer) error {
	offs, ok := r.at(off, 4*uint64(len(l.From)), 4)
	if !ok || len(l.From) == 0 {
		return ErrFormat
	}
	l.Rescale = make([]*[256]int8, len(l.From))
	for k := range l.Rescale {
		mo := uint64(binary.LittleEndian.Uint32(offs[4*k:]))
		if mo == 0 {
			continue
		}
		b, ok := r.at(mo, mapSize, 1)
		if !ok {
			return ErrFormat
		}
		l.Rescale[k] = (*[256]int8)(unsafe.Pointer(unsafe.SliceData(b)))
	}
	return nil
}

// parseLayer decodes the layer record rec into l, resolving the blocks it
// points at inside the file.
func parseLayer(r reader, rec []byte, l *qnet.Layer) error {
	l.Kind, l.Padding, l.Round, l.TiesUp = qnet.Kind(rec[recKind]), qi8.Padding(rec[recPadding]), qi8.Rounding(rec[recRound]), rec[recFlags]&flagTiesUp != 0
	if !supported(l.Kind) {
		return ErrFormat
	}
	if err := parseShapes(rec, l); err != nil {
		return err
	}
	parseQuant(rec, l)
	parseGeometry(rec, l)
	if err := parseFrom(r, rec, l); err != nil {
		return err
	}
	if err := parseTensors(r, rec, l); err != nil {
		return err
	}
	return parseLayerTable(r, rec, l)
}

// parseLayers decodes the records of the layers table.
func parseLayers(r reader, t table) ([]qnet.Layer, error) {
	layers := make([]qnet.Layer, t.n)
	for i := range layers {
		rec := t.b[i*layerSize:][:layerSize]
		if err := parseLayer(r, rec, &layers[i]); err != nil {
			return nil, err
		}
	}
	return layers, nil
}

// parseSegments reads the segments table: ordered, disjoint, non-empty runs
// of the nLayers layers, each with a kmodel aligned to Align.
func parseSegments(r reader, t table, nLayers int) ([]Segment, error) {
	segs := make([]Segment, t.n)
	next := 0
	for k := range segs {
		rec := t.b[k*segSize:]
		first, count := word(rec, segFirst), word(rec, segCount)
		b, ok := r.at(word(rec, segKmodel), word(rec, segKmodelLn), Align)
		if !ok || len(b) == 0 || count == 0 || first < uint64(next) || first+count > uint64(nLayers) {
			return nil, ErrFormat
		}
		segs[k] = Segment{First: int(first), Count: int(count), Kmodel: b}
		next = int(first + count)
	}
	return segs, nil
}

// parseOutputs reads the outputs table: layer indices below nLayers. A graph
// with none has nil Outputs.
func parseOutputs(t table, nLayers int) ([]int, error) {
	if t.n == 0 {
		return nil, nil
	}
	outs := make([]int, t.n)
	for k := range outs {
		v := binary.LittleEndian.Uint32(t.b[outputSize*k:])
		if uint64(v) >= uint64(nLayers) {
			return nil, ErrFormat
		}
		outs[k] = int(v)
	}
	return outs, nil
}

// parseExtras reads the extras table: tagged blocks aligned to tableAlign,
// each tag without the zeros that pad it to tagSize bytes.
func parseExtras(r reader, t table) ([]Extra, error) {
	extras := make([]Extra, t.n)
	for k := range extras {
		rec := t.b[k*extraSize:]
		b, ok := r.at(word(rec, extData), word(rec, extLen), tableAlign)
		if !ok {
			return nil, ErrFormat
		}
		tag := rec[extTag : extTag+tagSize]
		for len(tag) > 0 && tag[len(tag)-1] == 0 {
			tag = tag[:len(tag)-1]
		}
		extras[k] = Extra{Tag: string(tag), Data: b}
	}
	return extras, nil
}

// Parse reads a kgraph file in place: data must lie at a 128-byte-aligned
// address (ErrAlign) on a little-endian machine, and may be longer than the
// file. It checks the checksum and every table against the file's bounds;
// it allocates the layer structs and copies nothing else. Shapes and
// parameters are validated when the graph is planned and run
// (qnet.NewRunner).
func Parse(data []byte) (*File, error) {
	data, err := checkHeader(data)
	if err != nil {
		return nil, err
	}
	r := reader{data}
	tables, err := readTables(r)
	if err != nil {
		return nil, err
	}
	f := &File{}
	nLayers := tables[tabLayers].n
	if f.Graph.Layers, err = parseLayers(r, tables[tabLayers]); err != nil {
		return nil, err
	}
	if f.Segments, err = parseSegments(r, tables[tabSegments], nLayers); err != nil {
		return nil, err
	}
	if f.Graph.Outputs, err = parseOutputs(tables[tabOutputs], nLayers); err != nil {
		return nil, err
	}
	if f.extras, err = parseExtras(r, tables[tabExtras]); err != nil {
		return nil, err
	}
	return f, nil
}
