package chain_test

import (
	"testing"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// incr: byte -> byte, adds 1 to every sample.
type incr struct{}

func (incr) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	if dst == nil {
		return src.Len()
	}
	// Read and Write return bits for a BitRing and values for a Values buffer, so
	// the count of samples comes from Len, not from their results.
	in := make([]byte, src.Len())
	src.Read(in)
	for i := range in {
		in[i]++
	}
	dst.Write(in)
	return len(in)
}
func (incr) Reset() {}

// double: byte -> float32, twice the sample value.
type double struct{}

func (double) Process(dst buffer.Writer[float32], src buffer.Reader[byte]) int {
	if dst == nil {
		return src.Len()
	}
	in := make([]byte, src.Len())
	src.Read(in)
	out := make([]float32, len(in))
	for i := range out {
		out[i] = 2 * float32(in[i])
	}
	dst.Write(out)
	return len(out)
}
func (double) Reset() {}

// valueBuf is a BUF that is a value type: its zero value is usable and reports
// Cap() == 0 until it holds a buffer.
type valueBuf struct{ p *buffer.Values[byte] }

func (v valueBuf) Write(p []byte) (int, error) { return v.p.Write(p) }
func (v valueBuf) Read(p []byte) (int, error)  { return v.p.Read(p) }
func (v valueBuf) Len() int                    { return v.p.Len() }
func (v valueBuf) Cap() int {
	if v.p == nil {
		return 0
	}
	return v.p.Cap()
}
func (v valueBuf) Init(numBits, len, cap int) error { return v.p.Init(numBits, len, cap) }
func (v valueBuf) Grow(n int)                       { v.p.Grow(n) }
func (v valueBuf) Reset() {
	if v.p != nil {
		v.p.Reset()
	}
}

func run[BUF chain.Streamer[byte]](t *testing.T, factory func(int) BUF) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("panic: %v", r)
		}
	}()
	a := chain.NewAdapter[float32, byte, byte, BUF](factory, double{}, incr{})
	for round := 0; round < 2; round++ { // the second call reuses the buffer
		out := buffer.New(make([]float32, 0, 8))
		n := a.Process(out, buffer.New([]byte{1, 2, 3}))
		got := make([]float32, 8)
		m, _ := out.Read(got)
		// Hand-built two stages: (1,2,3) + 1 = (2,3,4), doubled = (4,6,8).
		if n != 3 || m != 3 || got[0] != 4 || got[1] != 6 || got[2] != 8 {
			t.Fatalf("round %d: Process = %d, output %v (%d), want 3, [4 6 8]", round, n, got[:m], m)
		}
	}
	if n := a.Process(nil, buffer.New([]byte{1, 2, 3})); n != 3 {
		t.Errorf("Process(nil) = %d, want the size 3", n)
	}
}

func TestAdapter_PointerBuffer(t *testing.T) {
	t.Run("Values", func(t *testing.T) {
		run(t, func(c int) *buffer.Values[byte] { return buffer.New(make([]byte, 0, c)) })
	})
	t.Run("BitRing", func(t *testing.T) { run(t, bitRingFactory) })
}

func TestAdapter_ValueBuffer(t *testing.T) {
	run(t, func(c int) valueBuf { return valueBuf{buffer.New(make([]byte, 0, c))} })
}

// Reset on an adapter that has not processed anything yet must not panic.
func TestAdapter_ResetBeforeFirstProcess(t *testing.T) {
	a := chain.NewAdapter[float32, byte, byte, *buffer.Values[byte]](
		func(c int) *buffer.Values[byte] { return buffer.New(make([]byte, 0, c)) }, double{}, incr{})
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("Reset panicked: %v", r)
		}
	}()
	a.Reset()
}
