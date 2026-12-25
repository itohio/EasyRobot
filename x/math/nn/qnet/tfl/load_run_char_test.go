package tfl

import (
	"errors"
	"slices"
	"testing"
)

func poolOp(b *mb, in, out int32) {
	b.op(opMaxPool2D, []int32{in}, []int32{out}, optPool2D, optsPool2D(padSame, 1, 1, 1, 1, actNone))
}

// loadRefusal loads the model and returns the converter's refusal.
func loadRefusal(t *testing.T, b *mb) *OpError {
	t.Helper()
	_, err := Load(b.bytes())
	var oe *OpError
	if !errors.As(err, &oe) {
		t.Fatalf("Load error = %v, want an OpError", err)
	}
	return oe
}

// TestConverterRunRefusals pins every refusal converter.run makes about the
// subgraph as a whole.
func TestConverterRunRefusals(t *testing.T) {
	shape := []int32{1, 2, 2, 2}
	cases := []struct {
		name   string
		build  func(b *mb)
		index  int
		op     string
		reason string
	}{
		{"two inputs", func(b *mb) {
			x, x2, y := b.act(shape, 0.1, 0), b.act(shape, 0.1, 0), b.act(shape, 0.1, 0)
			poolOp(b, x, y)
			b.io([]int32{x, x2}, []int32{y})
		}, -1, "SUBGRAPH", "need exactly one input and at least one output"},
		{"no input", func(b *mb) {
			y := b.act(shape, 0.1, 0)
			b.io(nil, []int32{y})
		}, -1, "SUBGRAPH", "need exactly one input and at least one output"},
		{"no output", func(b *mb) {
			x, y := b.act(shape, 0.1, 0), b.act(shape, 0.1, 0)
			poolOp(b, x, y)
			b.io([]int32{x}, nil)
		}, -1, "SUBGRAPH", "need exactly one input and at least one output"},
		{"output is the input", func(b *mb) {
			x, y := b.act(shape, 0.1, 0), b.act(shape, 0.1, 0)
			poolOp(b, x, y)
			b.io([]int32{x}, []int32{x, y})
		}, -1, "SUBGRAPH", "every graph output must be produced by an operator"},
		{"output no operator makes", func(b *mb) {
			x, y, z := b.act(shape, 0.1, 0), b.act(shape, 0.1, 0), b.act(shape, 0.1, 0)
			poolOp(b, x, y)
			b.io([]int32{x}, []int32{y, z})
		}, -1, "SUBGRAPH", "every graph output must be produced by an operator"},
		{"last operator's output is not an output", func(b *mb) {
			x, y, z := b.act(shape, 0.1, 0), b.act(shape, 0.1, 0), b.act(shape, 0.1, 0)
			poolOp(b, x, y)
			poolOp(b, y, z)
			b.io([]int32{x}, []int32{y})
		}, -1, "SUBGRAPH", "the last operator's output must be a graph output"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			b := newMB()
			c.build(b)
			oe := loadRefusal(t, b)
			if oe.Index != c.index || oe.Op != c.op || oe.Reason != c.reason {
				t.Errorf("refusal = %d %q %q, want %d %q %q", oe.Index, oe.Op, oe.Reason, c.index, c.op, c.reason)
			}
		})
	}
}

func TestConverterRunOutputs(t *testing.T) {
	shape := []int32{1, 2, 2, 2}
	build := func(outs func(x, y, z int32) []int32) []int {
		b := newMB()
		x, y, z := b.act(shape, 0.1, 0), b.act(shape, 0.1, 0), b.act(shape, 0.1, 0)
		poolOp(b, x, y)
		poolOp(b, y, z)
		b.io([]int32{x}, outs(x, y, z))
		g, err := Load(b.bytes())
		if err != nil {
			t.Fatal(err)
		}
		if len(g.Layers) != 2 {
			t.Fatalf("%d layers, want 2", len(g.Layers))
		}
		return g.Outputs
	}
	// The last layer as the only output is the default: Outputs stays nil.
	if got := build(func(_, _, z int32) []int32 { return []int32{z} }); got != nil {
		t.Errorf("Outputs = %v, want nil", got)
	}
	// Several outputs are listed in graph-output order, as layer indices.
	if got := build(func(_, y, z int32) []int32 { return []int32{z, y} }); !slices.Equal(got, []int{1, 0}) {
		t.Errorf("Outputs = %v, want [1 0]", got)
	}
}
