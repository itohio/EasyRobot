package tfl

import (
	"errors"
	"slices"
	"testing"
	"time"
)

// weightsModel is a 3×3 SAME stride-1 CONV_2D from a 4×4×2 to a 4×4×2 map whose weight tensor is made by mk.
// With u8 set the input and output are uint8 too (a uint8 convolution has no int8 neighbours).
func weightsModel(u8 bool, mk func(b *mb) int32) []byte {
	b := newMB()
	in := b.act([]int32{1, 4, 4, 2}, 0.05, 2)
	w := mk(b)
	out := b.act([]int32{1, 4, 4, 2}, 0.03, -4)
	if u8 {
		for i, zp := range map[int32]int64{in: 130, out: 124} {
			b.tensorTable(int(i)).u8(tensorType, typeUInt8).sub(tensorQuantization).vecI64(quantZeroPoint, []int64{zp})
		}
	}
	b.op(opConv2D, []int32{in, w, -1}, []int32{out}, optConv2D, optsConv2D(padSame, 1, 1, actNone, 1, 1))
	b.io([]int32{in}, []int32{out})
	return b.bytes()
}

// TestConverterWeightsCharacterisation pins what converter.weights accepts and refuses for a convolution's weights:
// int8 per-tensor and per-channel, uint8 per-tensor (returned as int8, value-128, with the zero point moved), and the
// refusals (no data, a wrong type, rank, dimension or length, a bad scale or zero-point count, a wrong quantised
// dimension). Every case runs under a 20 s deadline.
func TestConverterWeightsCharacterisation(t *testing.T) {
	shape := []int32{2, 3, 3, 2}
	data := make([]byte, 36)
	for i := range data {
		data[i] = byte(i*7 + 200) // spans the int8 range
	}
	tensor := func(typ uint8, shape []int32, d []byte, scales []float32, zp []int64, qdim int32) func(b *mb) int32 {
		return func(b *mb) int32 {
			buf := 0
			if d != nil {
				buf = b.buffer(d)
			}
			return int32(b.tensor("w", shape, typ, buf, scales, zp, qdim))
		}
	}
	ok := []struct {
		name    string
		u8      bool
		mk      func(b *mb) int32
		weights []int8
		wzp     int8
	}{
		{"int8 per channel", false, tensor(typeInt8, shape, data, []float32{0.01, 0.02}, []int64{0, 0}, 0), i8(data), 0},
		{"int8 per tensor", false, tensor(typeInt8, shape, data, []float32{0.01}, []int64{0}, 0), i8(data), 0},
		{"int8 without zero points", false, tensor(typeInt8, shape, data, []float32{0.01, 0.02}, nil, 0), i8(data), 0},
	}
	u8 := make([]int8, len(data))
	for i, v := range data {
		u8[i] = int8(v ^ 0x80)
	}
	ok = append(ok, struct {
		name    string
		u8      bool
		mk      func(b *mb) int32
		weights []int8
		wzp     int8
	}{"uint8 per tensor, zero point 130", true, tensor(typeUInt8, shape, data, []float32{0.01}, []int64{130}, 0), u8, 2})
	ok = append(ok, struct {
		name    string
		u8      bool
		mk      func(b *mb) int32
		weights []int8
		wzp     int8
	}{"uint8 per tensor without a zero point", true, tensor(typeUInt8, shape, data, []float32{0.01}, nil, 0), u8, -128})
	for _, c := range ok {
		withDeadline(t, c.name, func() {
			g, err := Load(weightsModel(c.u8, c.mk))
			if err != nil {
				t.Errorf("%s: %v", c.name, err)
				return
			}
			l := g.Layers[0]
			if !slices.Equal(l.Weights, c.weights) || l.WZP != c.wzp {
				t.Errorf("%s: weights %v WZP %d, want %v WZP %d", c.name, l.Weights, l.WZP, c.weights, c.wzp)
			}
		})
	}

	refusals := []struct {
		name   string
		u8     bool
		mk     func(b *mb) int32
		reason string // the OpError reason, or "" when the error is ErrFormat
	}{
		{"no data", false, tensor(typeInt8, shape, nil, []float32{0.01, 0.02}, []int64{0, 0}, 0), "missing weights"},
		{"int32 type", false, tensor(typeInt32, shape, data, []float32{0.01}, []int64{0}, 0), `tensor "w": weights must be int8 or uint8`},
		{"a dimension differs", false, tensor(typeInt8, []int32{2, 3, 3, 3}, make([]byte, 54), []float32{0.01}, []int64{0}, 0), `tensor "w": unexpected weight shape`},
		{"too little data", false, tensor(typeInt8, shape, data[:35], []float32{0.01}, []int64{0}, 0), ""},
		{"too much data", false, tensor(typeInt8, shape, append(slices.Clone(data), 0), []float32{0.01}, []int64{0}, 0), ""},
		{"three scales for two channels", false, tensor(typeInt8, shape, data, []float32{0.01, 0.02, 0.03}, []int64{0, 0, 0}, 0), `tensor "w": weight quantisation must be per-tensor or per output channel`},
		{"per-channel along another dimension", false, tensor(typeInt8, shape, data, []float32{0.01, 0.02}, []int64{0, 0}, 3), `tensor "w": weight quantisation must be per-tensor or per output channel`},
		{"zero points do not match the scales", false, tensor(typeInt8, shape, data, []float32{0.01, 0.02}, []int64{0, 0, 0}, 0), ""},
		{"asymmetric int8", false, tensor(typeInt8, shape, data, []float32{0.01, 0.02}, []int64{0, 3}, 0), `tensor "w": int8 weights must be symmetric (zero point 0)`},
		{"per-channel uint8", true, tensor(typeUInt8, shape, data, []float32{0.01, 0.02}, []int64{130, 130}, 0), `tensor "w": per-channel uint8 (asymmetric) weights are not supported`},
		{"uint8 zero point 256", true, tensor(typeUInt8, shape, data, []float32{0.01}, []int64{256}, 0), `tensor "w": invalid weight zero point`},
	}
	for _, c := range refusals {
		withDeadline(t, c.name, func() {
			_, err := Load(weightsModel(c.u8, c.mk))
			var oe *OpError
			switch {
			case c.reason == "" && !errors.Is(err, ErrFormat):
				t.Errorf("%s: error %v, want ErrFormat", c.name, err)
			case c.reason != "" && (!errors.As(err, &oe) || oe.Reason != c.reason || oe.Op != "CONV_2D" || oe.Index != 0):
				t.Errorf("%s: error %v, want a CONV_2D refusal %q", c.name, err, c.reason)
			}
		})
	}
}

// withDeadline runs f and fails the test if it takes longer than 20 s, so that a loop that stops ending is a failure and
// not a hang until go test's own timeout.
func withDeadline(t *testing.T, name string, f func()) {
	t.Helper()
	done := make(chan struct{})
	go func() { defer close(done); f() }()
	select {
	case <-done:
	case <-time.After(20 * time.Second):
		t.Fatalf("%s: did not finish within 20s", name)
	}
}
