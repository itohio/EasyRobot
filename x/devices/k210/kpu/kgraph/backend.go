package kgraph

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices/k210/kpu"
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kmodel"
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

// RunnerFunc builds the kpu.Runner of a segment: kpu.New on the K210,
// kpu.NewEmulated on any host.
type RunnerFunc func(m *kmodel.Model, main []byte) (*kpu.Runner, error)

// Backend runs a File's KPU segments; it implements qnet.Backend. Pass it
// with &File.Graph to qnet.NewRunner: Claim recognises the segments by
// their layers' addresses. All segments share one upload buffer (the
// largest input of the segments that upload one) and one main-memory output
// buffer (the largest output): a segment's output is copied into the
// runner's arena before the next segment runs. A segment whose kmodel reads
// its input in KPU memory (kmodel.FlagResidentIn) uploads nothing, and one
// whose kmodel has no output leaves its result there for the segments that
// read it: neither uses the buffers or the arena.
type Backend struct {
	segs      map[*qnet.Layer]*segment
	chw, main []byte
}

type segment struct {
	count   int
	in, out qi8.Shape
	// The KPU layers' input and output: in and out, or wider: a layer whose
	// input has a side under 4 is run on a map uploaded 4 wide, padded with
	// pad (the first conv's pad_value), and its output is cropped
	// (compile.Options.Widen).
	kin, kout      qi8.Shape
	pad            byte
	resident, kept bool // the input is already in KPU memory; the output stays there
	r              *kpu.Runner
}

// kpuShapes returns the shapes the kmodel's first conv reads and its last
// conv writes, and the first conv's pad_value.
func kpuShapes(m *kmodel.Model) (in, out qi8.Shape, pad byte, err error) {
	var first, last kmodel.Conv
	var seen bool
	for _, l := range m.Layers {
		if l.Type != kmodel.K210Conv {
			continue
		}
		c, e := l.Conv()
		if e != nil {
			return in, out, 0, e
		}
		if !seen {
			first, seen = c, true
		}
		last = c
	}
	if !seen {
		return in, out, 0, ErrFormat
	}
	fa, la := m.Args(first), m.Args(last)
	iw, ih, ic := fa.InShape()
	ow, oh, oc := la.OutShape()
	return qi8.Shape{H: ih, W: iw, C: ic}, qi8.Shape{H: oh, W: ow, C: oc}, fa.PadValue(), nil
}

// widens reports whether a KPU shape k is a valid widening of the graph's
// map m: the same channels, no smaller.
func widens(k, m qi8.Shape) bool { return k.C == m.C && k.H >= m.H && k.W >= m.W }

var _ qnet.Backend = (*Backend)(nil)

// NewBackend parses every segment's kmodel in place and builds its runner
// with newRunner. A kmodel whose input or output size is not its segment's
// is refused (ErrFormat; a kmodel with no output is accepted, see Backend).
// It allocates the two shared buffers and the
// runners; the kmodels stay where the file is.
func NewBackend(f *File, newRunner RunnerFunc) (*Backend, error) {
	b := &Backend{segs: make(map[*qnet.Layer]*segment, len(f.Segments))}
	models := make([]*kmodel.Model, len(f.Segments))
	var maxIn, maxMain int
	for k, s := range f.Segments {
		m, err := kmodel.Parse(s.Kmodel)
		if err != nil {
			return nil, fmt.Errorf("kgraph: segment %d: %w", k, err)
		}
		in, out := f.Graph.Layers[s.First].In, f.Graph.Layers[s.First+s.Count-1].Out
		kin, kout, _, err := kpuShapes(m)
		if err != nil {
			return nil, fmt.Errorf("kgraph: segment %d: %w", k, err)
		}
		if !widens(kin, in) || !widens(kout, out) {
			return nil, fmt.Errorf("%w: segment %d: the kmodel's maps %v → %v do not hold layer %d's %v → %v", ErrFormat, k, kin, kout, s.First, in, out)
		}
		if len(m.Outputs) > 1 || (len(m.Outputs) == 1 && int(m.Outputs[0].Size) != kout.Len()) {
			return nil, fmt.Errorf("%w: segment %d: the kmodel's output is not the %d bytes of layer %d's output map", ErrFormat, k, kout.Len(), s.First+s.Count-1)
		}
		models[k] = m
		if c, _ := m.Layers[0].Conv(); c.Flags&kmodel.FlagResidentIn == 0 {
			maxIn = max(maxIn, kin.Len())
		}
		maxMain = max(maxMain, int(m.MainMemUsage))
	}
	b.chw, b.main = make([]byte, maxIn), make([]byte, maxMain)
	for k, s := range f.Segments {
		r, err := newRunner(models[k], b.main)
		if err != nil {
			return nil, fmt.Errorf("kgraph: segment %d: %w", k, err)
		}
		in, out := f.Graph.Layers[s.First].In, f.Graph.Layers[s.First+s.Count-1].Out
		kin, kout, pad, _ := kpuShapes(models[k]) // checked above
		if r.InputSize() != kin.Len() {
			return nil, fmt.Errorf("%w: segment %d: the kmodel reads %d bytes, layer %d has %d", ErrFormat, k, r.InputSize(), s.First, kin.Len())
		}
		b.segs[&f.Graph.Layers[s.First]] = &segment{count: s.Count, in: in, out: out, kin: kin, kout: kout, pad: pad, resident: r.Resident(), kept: r.NumOutputs() == 0, r: r}
	}
	return b, nil
}

// Name identifies the backend in plans.
func (b *Backend) Name() string { return "k210-kpu" }

// BufferBytes returns the sizes of the shared upload and output buffers.
func (b *Backend) BufferBytes() (upload, output int) { return len(b.chw), len(b.main) }

// Claim returns the length of the segment starting at layers[0], or 0.
func (b *Backend) Claim(layers []qnet.Layer) int {
	if len(layers) == 0 {
		return 0
	}
	if s := b.segs[&layers[0]]; s != nil && len(layers) >= s.count {
		return s.count
	}
	return 0
}

// Run executes the segment: src (int8 NHWC) is converted to uint8 CHW in
// the shared upload buffer, the KPU runs the segment's kmodel, and its
// output is converted from the shared output buffer into dst (int8 NHWC).
// No allocation. A segment that reads its input in KPU memory does not read
// src, and one that leaves its output there does not write dst.
func (b *Backend) Run(layers []qnet.Layer, dst, src []int8) error {
	if len(layers) == 0 {
		return qnet.ErrSegment
	}
	s := b.segs[&layers[0]]
	if s == nil || len(layers) != s.count || len(src) != s.in.Len() || len(dst) != s.out.Len() {
		return qnet.ErrSegment
	}
	var chw []byte
	if !s.resident {
		chw = b.chw[:s.kin.Len()]
		if s.kin != s.in {
			ToCHWWide(chw, src, s.in.W, s.in.H, s.in.C, s.kin.W, s.kin.H, s.pad)
		} else {
			ToCHW(chw, src, s.in.H*s.in.W, s.in.C)
		}
	}
	if err := s.r.Run(chw); err != nil {
		return err
	}
	if !s.kept {
		if s.kout != s.out {
			FromCHWCrop(dst, s.r.Output(0), s.out.W, s.out.H, s.out.C, s.kout.W, s.kout.H)
		} else {
			FromCHW(dst, s.r.Output(0), s.out.H*s.out.W, s.out.C)
		}
	}
	return nil
}

// ToCHW converts int8 NHWC (hw pixels × c channels) to the KPU's uint8 CHW
// (q + 128), one channel plane at a time: the plane is a hoisted slice, so
// the inner loop is a strided load and a sequential store with no index
// arithmetic beyond the stride.
func ToCHW(chw []byte, src []int8, hw, c int) {
	for ch := range c {
		d := chw[ch*hw : (ch+1)*hw]
		s := src[ch:]
		for i := range d {
			d[i] = byte(s[i*c]) ^ 0x80
		}
	}
}

// FromCHW converts the KPU's uint8 CHW back to int8 NHWC (− 128).
func FromCHW(dst []int8, chw []byte, hw, c int) {
	for ch := range c {
		p := chw[ch*hw : (ch+1)*hw]
		d := dst[ch:]
		for i, v := range p {
			d[i*c] = int8(v ^ 0x80)
		}
	}
}

// ToCHWWide converts int8 NHWC (w×h pixels, c channels) to the uint8 CHW of
// a kw×kh KPU input (kw ≥ w, kh ≥ h): the pixels at the top left of each
// plane, pad everywhere else.
func ToCHWWide(chw []byte, src []int8, w, h, c, kw, kh int, pad byte) {
	for ch := range c {
		plane := chw[ch*kw*kh : (ch+1)*kw*kh]
		for y := range kh {
			row := plane[y*kw : (y+1)*kw]
			if y >= h {
				for x := range row {
					row[x] = pad
				}
				continue
			}
			s := src[y*w*c+ch:]
			for x := range w {
				row[x] = byte(s[x*c]) ^ 0x80
			}
			for x := w; x < kw; x++ {
				row[x] = pad
			}
		}
	}
}

// FromCHWCrop converts the top-left w×h pixels of each kw×kh plane of the
// KPU's uint8 CHW to int8 NHWC (− 128).
func FromCHWCrop(dst []int8, chw []byte, w, h, c, kw, kh int) {
	for ch := range c {
		plane := chw[ch*kw*kh : (ch+1)*kw*kh]
		for y := range h {
			row := plane[y*kw : y*kw+w]
			d := dst[y*w*c+ch:]
			for x, v := range row {
				d[x*c] = int8(v ^ 0x80)
			}
		}
	}
}
