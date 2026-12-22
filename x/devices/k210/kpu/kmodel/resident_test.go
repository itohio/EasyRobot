package kmodel

import (
	"errors"
	"testing"
)

// residentConvs builds a model of convs from the fixture's argument: each
// entry of opts is one conv's options.
func residentConvs(t *testing.T, opts ...ConvOptions) ([]byte, error) {
	t.Helper()
	_, bn, act, a, weights := buildFixture(t)
	bnb, err := EncodeBN(bn)
	if err != nil {
		t.Fatal(err)
	}
	actb, err := EncodeAct(act)
	if err != nil {
		t.Fatal(err)
	}
	b := NewBuilder(true, 0)
	b.SetMainMem(fxMain)
	for _, o := range opts {
		b.AddConvWith(o, a, weights, bnb, actb)
	}
	return b.Build()
}

// FlagResidentIn is how a model says its input is already in KPU memory;
// a model that keeps its output there has no outputs at all.
func TestResidentInFlag(t *testing.T) {
	for _, c := range []struct {
		name string
		o    ConvOptions
		want uint32
	}{
		{"resident in, output kept", ConvOptions{ResidentIn: true}, FlagResidentIn},
		{"resident in, output to main", ConvOptions{ResidentIn: true, ToMain: true, MainAddr: 64}, FlagResidentIn | FlagMainMemOut},
		{"uploaded in, output to main", ConvOptions{ToMain: true, MainAddr: 64}, FlagMainMemOut},
		{"uploaded in, output kept", ConvOptions{}, 0},
	} {
		data, err := residentConvs(t, c.o)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		m, err := Parse(data)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		conv, err := m.Layers[0].Conv()
		if err != nil {
			t.Fatal(err)
		}
		if conv.Flags != c.want {
			t.Errorf("%s: conv flags %d, want %d", c.name, conv.Flags, c.want)
		}
		if len(m.Outputs) != 0 {
			t.Errorf("%s: %d outputs declared, none were", c.name, len(m.Outputs))
		}
	}
}

// Only the first conv can read its input from KPU memory without the
// model's own earlier conv having put it there: later convs always read
// the previous conv's output, so the flag on them is a mistake.
func TestResidentInOnlyOnTheFirstConv(t *testing.T) {
	_, err := residentConvs(t, ConvOptions{}, ConvOptions{ResidentIn: true})
	if !errors.Is(err, ErrFormat) {
		t.Fatalf("a resident-input flag on the second conv: err %v, want ErrFormat", err)
	}
}
