package kgraph

import (
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"math"

	"github.com/itohio/EasyRobot/x/math/nn/qnet"
)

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
