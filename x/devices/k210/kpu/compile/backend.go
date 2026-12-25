package compile

import (
	"errors"
	"fmt"

	"github.com/itohio/EasyRobot/x/devices/k210/kpu"
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kgraph"
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kmodel"
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

// RunnerFunc builds the kpu.Runner for a compiled segment: kpu.New on the
// K210, kpu.NewEmulated on any host.
type RunnerFunc func(m *kmodel.Model, main []byte) (*kpu.Runner, error)

// Group is one KPU layer of a segment: graph layers [First, First+Count)
// ([Pad] conv [ReLU/ReLU6] [pool]) lowered together, with the lowering
// mode (Fuse's Full, Subsample, OddSample). A Sampler group has no graph
// layers (Count 0): it is the identity conv (Sampler) on layer First−1's
// output, sampling the Full layer before it.
type Group struct {
	First, Count int
	Mode         Mode
	Wide         bool // lowered on a map wider than its input (Fuse.Widen)
	c            Conv // lowered at addresses 0 (the planner's one Lower per group); cleared once the segment's kmodel is built
}

// Mode is how a group is lowered beyond plain fusion (see Fuse).
type Mode struct{ Full, Subsample, OddSample, Sampler bool }

func (m Mode) fuse(pad, act, pool *qnet.Layer) Fuse {
	return Fuse{Pad: pad, Act: act, Pool: pool, Full: m.Full, Subsample: m.Subsample, OddSample: m.OddSample}
}

// Segment is a run of graph layers the KPU executes as one kmodel.
type Segment struct {
	First, Count int
	Groups       []Group
	Model        *kmodel.Model
	Runner       *kpu.Runner
	// Resident: the input is the producing segment's output, left in KPU
	// memory (not uploaded). Kept: the output stays in KPU memory for the
	// segments that read it (not read back).
	Resident, Kept bool
	// Widened: the input map has a side smaller than MinSide and is
	// uploaded MinSide wide, the output cropped (Options.Widen). Such a
	// segment is one group, always uploaded and read back.
	Widened   bool
	in, out   qi8.Shape // the graph's maps at the segment's ends
	kin, kout qi8.Shape // the KPU layers' maps there: in and out, or wider
	pad       byte      // what fills a widened input beyond in
	chw       []byte    // the input, converted to uint8 CHW
}

// Backend runs a graph's KPU segments; it implements qnet.Backend. Build it
// with Compile for one graph and pass the same *qnet.Graph to
// qnet.NewRunner: Claim recognises the segments by their layers' addresses.
// The graph must not change afterwards.
type Backend struct {
	segs  map[*qnet.Layer]*Segment
	order []*Segment
}

var _ qnet.Backend = (*Backend)(nil)

// Name identifies the backend in plans.
func (b *Backend) Name() string { return "k210-kpu" }

// Segments lists the compiled segments in graph order.
func (b *Backend) Segments() []*Segment { return b.order }

// File writes g, the graph b was compiled for, as one kgraph file: the
// segments' kmodels, the parameters of the layers left to the CPU, and
// extras. A board runs it from the file alone (package kgraph).
func (b *Backend) File(g *qnet.Graph, extras ...kgraph.Extra) ([]byte, error) {
	segs := make([]kgraph.Segment, len(b.order))
	for k, s := range b.order {
		segs[k] = kgraph.Segment{First: s.First, Count: s.Count, Kmodel: s.Model.Data}
	}
	return kgraph.Encode(g, segs, extras...)
}

// Claim returns the length of the segment starting at layers[0], or 0.
func (b *Backend) Claim(layers []qnet.Layer) int {
	if len(layers) == 0 {
		return 0
	}
	if s := b.segs[&layers[0]]; s != nil && len(layers) >= s.Count {
		return s.Count
	}
	return 0
}

// ErrSegment is returned by Run for layers that are not a compiled segment.
var ErrSegment = errors.New("compile: not a compiled KPU segment")

// Run executes the segment: src (int8 NHWC, the first layer's input) is
// converted to uint8 CHW, the KPU runs the segment's kmodel, and its uint8
// CHW output is converted into dst (int8 NHWC). No allocation. A Resident
// segment reads its input where the segment before it left it in KPU
// memory, so src is not read; a Kept segment's output stays there for the
// segments that read it, so dst is not written.
func (b *Backend) Run(layers []qnet.Layer, dst, src []int8) error {
	if len(layers) == 0 {
		return ErrSegment
	}
	s := b.segs[&layers[0]]
	if s == nil || len(layers) != s.Count || len(src) != s.in.Len() || len(dst) != s.out.Len() {
		return ErrSegment
	}
	var in []byte
	if !s.Resident {
		if s.Widened {
			kgraph.ToCHWWide(s.chw, src, s.in.W, s.in.H, s.in.C, s.kin.W, s.kin.H, s.pad)
		} else {
			kgraph.ToCHW(s.chw, src, s.in.H*s.in.W, s.in.C)
		}
		in = s.chw
	}
	if err := s.Runner.Run(in); err != nil {
		return err
	}
	if !s.Kept {
		if s.Widened {
			kgraph.FromCHWCrop(dst, s.Runner.Output(0), s.out.W, s.out.H, s.out.C, s.kout.W, s.kout.H)
		} else {
			kgraph.FromCHW(dst, s.Runner.Output(0), s.out.H*s.out.W, s.out.C)
		}
	}
	return nil
}

// graphInfo is the reader structure Compile needs.
type graphInfo struct {
	widen   bool // lower layers on small maps widened (Options.Widen)
	g       *qnet.Graph
	readers []int // how many layers read each layer's output
	out     []bool
}

func producer(g *qnet.Graph, i int) int {
	if f := g.Layers[i].From; f != nil {
		if len(f) != 1 {
			return -2 // not single-input
		}
		return f[0]
	}
	return i - 1
}

func newGraphInfo(g *qnet.Graph) graphInfo {
	n := len(g.Layers)
	gi := graphInfo{g: g, readers: make([]int, n), out: make([]bool, n)}
	for i, l := range g.Layers {
		from := l.From
		if from == nil && i > 0 {
			from = []int{i - 1}
		}
		for _, p := range from {
			if p >= 0 && p < n {
				gi.readers[p]++
			}
		}
	}
	// Explicit outputs end a segment. The last layer's output never sits
	// inside one, so the default output (Outputs nil) needs no mark.
	for _, o := range g.Outputs {
		if o >= 0 && o < n {
			gi.out[o] = true
		}
	}
	return gi
}

// follows reports whether layer j reads only layer j−1, and j−1 has no
// other reader and is not a graph output: j−1's output can stay inside a
// segment.
func (gi graphInfo) follows(j int) bool {
	return j > 0 && j < len(gi.g.Layers) && producer(gi.g, j) == j-1 && gi.readers[j-1] == 1 && !gi.out[j-1]
}

// group finds the KPU group starting at layer i: [Pad] conv [act] [pool],
// with the longest fusion Lower accepts. ok is false if layer i does not
// start one. Every layer it fuses after the first reads only its
// predecessor, whose output has no other reader and is not a graph output
// (follows), so the group's inner tensors can stay inside the KPU layer.
// A Sampler mode returns the sampler on layer i−1's output.
func (gi graphInfo) group(i int, mode Mode) (Group, Fuse, *qnet.Layer, bool) {
	ls := gi.g.Layers
	if mode.Sampler {
		sl := Sampler(&ls[i-1])
		f := mode.fuse(nil, nil, nil)
		c, err := Lower(&sl, f, 0, 0)
		if err != nil {
			return Group{}, Fuse{}, nil, false
		}
		return Group{First: i, Mode: mode, c: c}, f, &sl, true
	}
	j := i
	var f Fuse
	if ls[j].Kind == qnet.Pad {
		if !gi.follows(j + 1) {
			return Group{}, Fuse{}, nil, false
		}
		f.Pad = &ls[j]
		j++
	}
	if j >= len(ls) || (ls[j].Kind != qnet.Conv2D && ls[j].Kind != qnet.DepthwiseConv2D) {
		return Group{}, Fuse{}, nil, false
	}
	conv := &ls[j]
	j++
	var act, pool *qnet.Layer
	if gi.follows(j) && (ls[j].Kind == qnet.ReLU || ls[j].Kind == qnet.ReLU6) {
		act = &ls[j]
		j++
	}
	if gi.follows(j) && (ls[j].Kind == qnet.MaxPool2D || ls[j].Kind == qnet.AvgPool2D) {
		pool = &ls[j]
	}
	// The longest fusion Lower accepts: conv + act + pool, conv + act, conv.
	base := j - i // [Pad] conv [act]
	if act != nil {
		base--
	}
	cands := []struct {
		f Fuse
		n int
	}{
		{mode.fuse(f.Pad, act, pool), base + b2i(act != nil) + b2i(pool != nil)},
		{mode.fuse(f.Pad, act, nil), base + b2i(act != nil)},
		{mode.fuse(f.Pad, nil, nil), base},
	}
	for _, cd := range cands {
		cd.f.Widen = gi.widen && !mode.Full && !mode.Subsample
		if c, err := Lower(conv, cd.f, 0, 0); err == nil {
			in := conv.In
			if cd.f.Pad != nil {
				in = cd.f.Pad.In
			}
			w, h, _ := c.Args.InShape()
			return Group{First: i, Count: cd.n, Mode: mode, Wide: w != in.W || h != in.H, c: c}, cd.f, conv, true
		}
	}
	return Group{}, Fuse{}, nil, false
}

// lines is how many 64-byte KPU memory lines a tensor takes in the
// standard layout.
func lines(s qi8.Shape) int {
	l := kmodel.UploadLayout(s.W, s.H)
	return l.ChanLines * ((s.C + l.Group - 1) / l.Group)
}

const ramLines = kmodel.RAMSize / 64

// MinSide is the smallest map side (input or output, as the KPU layer sees
// it) the planner gives the KPU by default. Smaller maps were not checked on
// the K210, and the maker's compiler never emits one (it pads a 1×1 map to
// 4×4), so their layers stay on the CPU, where they cost little. With
// Options.Widen the rule is about the input only, which the layer then
// reads MinSide wide (measured on the UnitV: ER-DET-K2-SMALLCONV).
const MinSide = 4

// MinOutSide is the smallest output side, after the layer's pool or
// sampler, that Options.Widen gives the KPU: a 4×4 input pooled to 2×2 was
// run on the UnitV and was equal to the model.
const MinOutSide = 2

// bigEnough reports whether a lowered layer's maps are ones the planner
// gives the KPU: its input and output at least MinSide on each side, or,
// with Widen, its input at least MinSide (a smaller one was widened by
// Lower) and its output at least MinOutSide.
func (gi graphInfo) bigEnough(gr Group) bool {
	a := gr.c.Args
	iw, ih, _ := a.InShape()
	ow, oh, _ := a.OutShape()
	if gi.widen {
		return min(iw, ih) >= MinSide && min(ow, oh) >= MinOutSide
	}
	return min(iw, ih, ow, oh) >= MinSide
}

// Compile finds the graph's KPU segments, compiles each into a kmodel and
// builds its runner with newRunner. Layers outside segments stay on qnet's
// CPU kernels. g must be validated by qnet (shapes, parameters). Every
// segment's input is uploaded and its output read back; CompileChained
// keeps tensors in KPU memory.
func Compile(g *qnet.Graph, newRunner RunnerFunc) (*Backend, error) {
	return compileWith(g, newRunner, Options{})
}

// CompileChained is Compile, except that a tensor read only by the first
// layers of KPU segments stays in KPU memory (Segment.Kept, Segment.Resident,
// kmodel.FlagResidentIn): nothing reads it back or uploads it again. The
// runners must share the KPU's memory: kpu.New does on the chip and
// kpu.SharedEmulated() on a host; kpu.NewEmulated refuses such a model. See
// Schedule for ordering the graph so that more tensors can stay.
func CompileChained(g *qnet.Graph, newRunner RunnerFunc) (*Backend, error) {
	return compileWith(g, newRunner, Options{Chain: true})
}

// Options selects what compilation may do beyond Compile's default.
type Options struct {
	// Chain keeps tensors in KPU memory (see CompileChained).
	Chain bool
	// Widen gives the KPU the layers whose input map has a side smaller
	// than MinSide (a detector's extra layers and heads on 2×2 and 1×1
	// maps): each is a segment of its own whose input is uploaded MinSide
	// wide, filled with the layer's pad_value beyond the map, and whose
	// output is cropped to the real map (Segment.Widened). Exact: the
	// layer's own padding reads those same values. The runners and the
	// kgraph backend widen from the kmodel's shapes.
	Widen bool
}

// CompileWith is Compile with the options o.
func CompileWith(g *qnet.Graph, newRunner RunnerFunc, o Options) (*Backend, error) {
	return compileWith(g, newRunner, o)
}

// compileWith is Compile, CompileChained and CompileWith; without
// o.Chain every segment's input and output goes through main memory.
func compileWith(g *qnet.Graph, newRunner RunnerFunc, o Options) (*Backend, error) {
	gi := newGraphInfo(g)
	gi.widen = o.Widen
	b := &Backend{segs: map[*qnet.Layer]*Segment{}}
	var segs []*Segment
	for i := 0; i < len(g.Layers); {
		s := gi.segment(i)
		if s == nil {
			i++
			continue
		}
		segs = append(segs, s)
		i = s.First + s.Count
	}
	pls := gi.planPlacement(segs, o.Chain)
	for k, s := range segs {
		if err := s.build(newRunner, pls[k]); err != nil {
			return nil, fmt.Errorf("compile: segment at layer %d: %w", s.First, err)
		}
		b.segs[&g.Layers[s.First]] = s
		b.order = append(b.order, s)
	}
	return b, nil
}

// segment collects the longest chain of groups from layer i that fits KPU
// memory layer by layer and has no map smaller than MinSide; nil if layer i
// starts no group. A Full layer (a
// stride-2 depthwise, or a TF SAME stride-2 conv) joins only together with
// its sampling reader: the 1×1 conv after it, else a Sampler.
func (gi graphInfo) segment(i int) *Segment {
	b := segBuilder{gi: gi, first: i, j: i}
	for b.j < len(gi.g.Layers) && !b.closed {
		if b.s != nil && !gi.follows(b.j) {
			break // a graph output or a second reader ends the segment
		}
		if gr, f, conv, ok := gi.group(b.j, Mode{}); ok {
			if !fits(gr, false) || !gi.bigEnough(gr) || (gr.Wide && b.s != nil) {
				break // a widened group's output is cropped: nothing follows it in KPU memory
			}
			b.push(gr, conv, f)
			b.closed = gr.Wide
			continue
		}
		p, ok := gi.fullPair(b.j)
		if !ok {
			break
		}
		b.push(p.gr, p.conv, p.f)
		b.push(p.gr2, p.conv2, p.f2)
	}
	return b.segment()
}

// segBuilder collects the groups of the segment that segment builds, from layer first; j is the next layer to look at.
type segBuilder struct {
	gi     graphInfo
	s      *Segment // nil until the first group
	first  int
	j      int
	closed bool // a widened group is the segment's only group
}

// push appends a group lowered from conv with f.
func (b *segBuilder) push(gr Group, conv *qnet.Layer, f Fuse) {
	if b.s == nil {
		in := conv.In
		if f.Pad != nil {
			in = f.Pad.In
		}
		b.s = &Segment{First: b.first, in: in}
	}
	b.s.Groups = append(b.s.Groups, gr)
	b.s.out = b.gi.g.Layers[gr.First+gr.Count-1].Out
	b.j = gr.First + gr.Count
}

// segment completes the Segment from its groups: nil when there is none.
func (b *segBuilder) segment() *Segment {
	s := b.s
	if s == nil {
		return nil
	}
	s.Count = b.j - b.first
	a, z := s.Groups[0].c.Args, s.Groups[len(s.Groups)-1].c.Args
	iw, ih, ic := a.InShape()
	ow, oh, oc := z.OutShape()
	s.kin, s.kout = qi8.Shape{H: ih, W: iw, C: ic}, qi8.Shape{H: oh, W: ow, C: oc}
	s.Widened, s.pad = s.Groups[0].Wide, a.PadValue()
	if !s.Widened {
		s.kin, s.kout = s.in, s.out
	}
	return s
}

// fullPair is a layer at full resolution (gr, lowered from conv with f) and its sampling reader (gr2, conv2, f2).
type fullPair struct {
	gr, gr2     Group
	f, f2       Fuse
	conv, conv2 *qnet.Layer
}

// fullPair finds the layer at j lowered at full resolution and the layer after it that samples its output: a 1×1 conv,
// else a Sampler. ok is false when there is none or the pair does not fit KPU memory.
func (gi graphInfo) fullPair(j int) (p fullPair, ok bool) {
	p.gr, p.f, p.conv, ok = gi.group(j, Mode{Full: true})
	if !ok {
		return p, false
	}
	next := p.gr.First + p.gr.Count
	odd := p.f.Pad == nil // TF SAME: odd pixels; Pad(1,1)+VALID: even
	sample := Mode{Subsample: true, OddSample: odd}
	ok = gi.follows(next) // follows is false past the last layer
	if ok {
		p.gr2, p.f2, p.conv2, ok = gi.group(next, sample)
	}
	if !ok {
		sample.Sampler = true
		p.gr2, p.f2, p.conv2, ok = gi.group(next, sample)
	}
	if !ok || !fits(p.gr, odd) || !fits(p.gr2, false) || !gi.bigEnough(p.gr) || !gi.bigEnough(p.gr2) {
		return p, false
	}
	return p, true
}

// fits reports whether a lowered layer's input and output fit KPU memory
// together (else it needs row-band tiling, K9g). An OddSample reader reads
// one row past its input, which counts too;
// readPast reserves that row after the output, for the layer such a reader
// follows.
func fits(gr Group, readPast bool) bool {
	a := gr.c.Args
	iw, ih, ic := a.InShape()
	ow, oh, oc := a.OutShape()
	n := lines(qi8.Shape{H: ih, W: iw, C: ic}) + lines(qi8.Shape{H: oh, W: ow, C: oc})
	if gr.Mode.OddSample {
		n += kmodel.UploadLayout(iw, ih).RowLines
	}
	if readPast {
		n += kmodel.UploadLayout(ow, oh).RowLines
	}
	return n <= ramLines
}

// build lowers the segment's groups at the placement's KPU addresses,
// assembles the kmodel and its runner.
func (s *Segment) build(newRunner RunnerFunc, pl placement) error {
	data, kin, err := s.kmodel(pl)
	if err != nil {
		return err
	}
	m, err := kmodel.Parse(kpu.AlignedCopy(data))
	if err != nil {
		return err
	}
	r, err := newRunner(m, make([]byte, m.MainMemUsage))
	if err != nil {
		return err
	}
	s.Model, s.Runner = m, r
	if !s.Resident {
		s.chw = make([]byte, kin.Len())
	}
	// The kmodel now holds the weights, BN and activation tables: drop the
	// lowered copies (MobileNet-0.25 at 256²: 233,648 B).
	for k := range s.Groups {
		s.Groups[k].c = Conv{}
	}
	return nil
}

// kmodel assembles the segment's kmodel file at the placement's addresses
// and returns it with the KPU input shape. A Resident segment's first conv
// reads its input in place; a Kept segment's last conv leaves its output in
// KPU memory and the model has no output.
func (s *Segment) kmodel(pl placement) ([]byte, qi8.Shape, error) { // the KPU input shape
	b := kmodel.NewBuilder(true, 0)
	if !s.Kept {
		outLen := uint32(s.kout.Len())
		b.SetMainMem(outLen)
		b.AddOutput(kmodel.Output{Address: 0, Size: outLen})
	}
	src := pl.in
	for k, gr := range s.Groups {
		a := gr.c.Args // lowered at addresses 0; the source holds only the row skip
		if err := a.SetSrcAddr(src + a.SrcAddr()); err != nil {
			return nil, s.kin, err
		}
		if err := a.SetDstAddr(pl.dst[k]); err != nil {
			return nil, s.kin, err
		}
		c := gr.c
		last := k == len(s.Groups)-1
		b.AddConvWith(kmodel.ConvOptions{ResidentIn: k == 0 && s.Resident, ToMain: last && !s.Kept}, a, c.Weights, c.BN, c.Act)
		src = pl.dst[k]
	}
	data, err := b.Build()
	return data, s.kin, err
}
