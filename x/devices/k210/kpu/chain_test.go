package kpu

import (
	"errors"
	"sync"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kmodel"
)

// chainConv is a 1×1 conv, w×h×c → w×h×c, with the given KPU addresses,
// whose weights are the identity and whose batch norm adds add.
func chainConv(t *testing.T, w, h, c int, src, dst uint32, add int64) (kmodel.Args, []byte, []byte, []byte) {
	t.Helper()
	l := kmodel.UploadLayout(w, h)
	a := kmodel.NewArgs()
	for _, err := range []error{
		a.SetSrcAddr(src), a.SetDstAddr(dst), a.SetInShape(w, h, c), a.SetOutShape(w, h, c),
		a.SetInLayout(l), a.SetOutLayout(l), a.SetKernel(1, false), a.SetPool(0),
		a.SetConvValue(0, 0, 0, 0), a.SetArgAdd(0), a.SetLoad(uint32(c*c), 1, c),
	} {
		if err != nil {
			t.Fatal(err)
		}
	}
	id := make([]uint16, c*c)
	for i := range c {
		id[i*c+i] = 1
	}
	weights, err := kmodel.EncodeWeights(id, 1, c, c, false, true)
	if err != nil {
		t.Fatal(err)
	}
	bn := make([]kmodel.BN, c)
	for i := range bn {
		bn[i] = kmodel.BN{Mul: 1, Add: add}
	}
	bnb, err := kmodel.EncodeBN(bn)
	if err != nil {
		t.Fatal(err)
	}
	var act [16]kmodel.ActSegment
	act[0] = kmodel.ActSegment{StartX: -1 << 35}
	act[1] = kmodel.ActSegment{StartX: 0, Mul: 1}
	for i := 2; i < 16; i++ {
		act[i] = kmodel.ActSegment{StartX: 1<<35 - 16 + int64(i), Add: 255}
	}
	actb, err := kmodel.EncodeAct(act)
	if err != nil {
		t.Fatal(err)
	}
	return a, weights, bnb, actb
}

func chainModel(t *testing.T, o kmodel.ConvOptions, n uint32, a kmodel.Args, w, bn, act []byte) *kmodel.Model {
	t.Helper()
	b := kmodel.NewBuilder(true, 0)
	if o.ToMain {
		b.SetMainMem(n)
		b.AddOutput(kmodel.Output{Size: n})
	}
	b.AddConvWith(o, a, w, bn, act)
	data, err := b.Build()
	if err != nil {
		t.Fatal(err)
	}
	m, err := kmodel.Parse(AlignedCopy(data))
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// TestResidentChain: a model whose conv leaves its output in KPU memory,
// and a second model whose first conv reads it from there (no upload), give
// the output of the two convs run as one model. The second Run is given no
// input.
func TestResidentChain(t *testing.T) {
	const w, h, c = 8, 8, 4
	const n = w * h * c
	const mid = 5000 // KPU line the first model's output is left at
	a0, w0, bn0, act0 := chainConv(t, w, h, c, 1000, mid, 7)
	a1, w1, bn1, act1 := chainConv(t, w, h, c, mid, 100, 50)
	first := chainModel(t, kmodel.ConvOptions{}, n, a0, w0, bn0, act0)
	second := chainModel(t, kmodel.ConvOptions{ResidentIn: true, ToMain: true}, n, a1, w1, bn1, act1)
	newRunner := SharedEmulated()
	r0, err := newRunner(first, make([]byte, first.MainMemUsage))
	if err != nil {
		t.Fatal(err)
	}
	r1, err := newRunner(second, make([]byte, second.MainMemUsage))
	if err != nil {
		t.Fatal(err)
	}
	if r0.Resident() || !r1.Resident() {
		t.Fatalf("Resident: first %v, second %v; want false, true", r0.Resident(), r1.Resident())
	}
	in := make([]byte, n)
	for i := range in {
		in[i] = byte(i % 100)
	}
	if err := r0.Run(in); err != nil {
		t.Fatal(err)
	}
	if err := r1.Run(nil); err != nil {
		t.Fatal(err)
	}
	out := r1.Output(0)
	for i := range in {
		if want := in[i] + 7 + 50; out[i] != want {
			t.Fatalf("output %d: %d, want %d (the second model did not read the first one's output)", i, out[i], want)
		}
	}
}

// TestIndependentEmulatedRunnerRefusesResidentModel: NewEmulated gives every
// runner a memory of its own, in which nothing was left for a resident
// model to read, so it refuses the model instead of running it on zeros; the
// first model of the chain runs on it as it always did.
func TestIndependentEmulatedRunnerRefusesResidentModel(t *testing.T) {
	const w, h, c = 8, 8, 4
	a0, w0, bn0, act0 := chainConv(t, w, h, c, 1000, 5000, 7)
	a1, w1, bn1, act1 := chainConv(t, w, h, c, 5000, 100, 50)
	first := chainModel(t, kmodel.ConvOptions{}, w*h*c, a0, w0, bn0, act0)
	second := chainModel(t, kmodel.ConvOptions{ResidentIn: true, ToMain: true}, w*h*c, a1, w1, bn1, act1)
	if _, err := NewEmulated(first, make([]byte, first.MainMemUsage)); err != nil {
		t.Fatalf("first model: %v", err)
	}
	if _, err := NewEmulated(second, make([]byte, second.MainMemUsage)); !errors.Is(err, ErrResident) {
		t.Fatalf("resident model: err %v, want ErrResident", err)
	}
}

// TestIndependentEmulatedRunnersShareNothing: runners from NewEmulated run
// at the same time in two goroutines, 300 runs each on its own inputs, and each
// gets its own model's result: they have no memory in common (the race
// detector sees any that they have).
func TestIndependentEmulatedRunnersShareNothing(t *testing.T) {
	const w, h, c = 8, 8, 4
	const n = w * h * c
	a, wt, bn, act := chainConv(t, w, h, c, 1000, 5000, 7)
	m := chainModel(t, kmodel.ConvOptions{ToMain: true}, n, a, wt, bn, act)
	var wg sync.WaitGroup
	for g := range 2 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r, err := NewEmulated(m, make([]byte, m.MainMemUsage))
			if err != nil {
				t.Error(err)
				return
			}
			in := make([]byte, n)
			for run := range 300 {
				for i := range in {
					in[i] = byte(i%50 + g*60 + run%3)
				}
				if err := r.Run(in); err != nil {
					t.Error(err)
					return
				}
				for i, v := range r.Output(0) {
					if want := in[i] + 7; v != want {
						t.Errorf("runner %d run %d output %d: %d, want %d", g, run, i, v, want)
						return
					}
				}
			}
		}()
	}
	wg.Wait()
}
