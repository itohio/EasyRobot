package chain_test

import (
	"testing"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// sizedUp is a byte processor that implements chain.Sizer: it writes mul samples per input sample, and its Process
// answers a size query (dst == nil) with a wrong value and counts it, so a result that is right came from OutLen.
type sizedUp struct {
	mul        int
	asked      []int // the in each OutLen call got
	nilQueries int   // Process(nil, ...) calls
}

func (s *sizedUp) OutLen(in int) int { s.asked = append(s.asked, in); return in * s.mul }

func (s *sizedUp) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	if dst == nil {
		s.nilQueries++
		return -1
	}
	in := make([]byte, src.Len())
	src.Read(in)
	for i := 0; i < s.mul; i++ {
		dst.Write(in)
	}
	return len(in) * s.mul
}
func (s *sizedUp) Reset() {}

// sizes records the capacity of every buffer the factory is asked for.
type sizes struct{ got []int }

func (z *sizes) factory(cap int) *buffer.Ring[byte] {
	z.got = append(z.got, cap)
	return buffer.NewRing(make([]byte, 0, cap))
}

// A processor that is a Sizer is sized through OutLen (the length the stage reads), never through Process(nil), and
// its buffer is the OutLen size plus 20 %.
func TestChainSizesBuffersThroughOutLen(t *testing.T) {
	a, b, c := &sizedUp{mul: 2}, &sizedUp{mul: 3}, &sizedUp{mul: 1}
	var z sizes
	ch := chain.New(z.factory, a, b, c)
	dst := buffer.NewRing(make([]byte, 0, 4096))
	src := buffer.New(make([]byte, 100))
	if n := ch.Process(dst, src); n != 600 {
		t.Fatalf("Process = %d, want 600 (100 x 2 x 3 x 1)", n)
	}
	// stage 1 writes 200 -> 240; stage 2 reads 200, writes 600 -> 720.
	if len(z.got) != 2 || z.got[0] != 240 || z.got[1] != 720 {
		t.Errorf("buffer sizes = %v, want [240 720]", z.got)
	}
	if a.nilQueries+b.nilQueries+c.nilQueries != 0 {
		t.Errorf("Process(nil) was called %d times on Sizers", a.nilQueries+b.nilQueries+c.nilQueries)
	}
	if len(a.asked) == 0 || a.asked[0] != 100 || len(b.asked) == 0 || b.asked[0] != 200 {
		t.Errorf("OutLen got a=%v b=%v, want the stage's input length (100, then 200)", a.asked, b.asked)
	}
}

// The size query of the chain itself goes through OutLen too, and a small estimate still gets the minimum buffer.
func TestChainSizeQueryAndMinimumBufferWithSizers(t *testing.T) {
	a, b := &sizedUp{mul: 2}, &sizedUp{mul: 5}
	var z sizes
	ch := chain.New(z.factory, a, b)
	// As without a Sizer, the size query starts at the source length and skips the first processor: 3 x 5.
	if got := ch.Process(nil, buffer.New(make([]byte, 3))); got != 15 {
		t.Errorf("Process(nil, 3 samples) = %d, want 15", got)
	}
	ch.Process(buffer.NewRing(make([]byte, 0, 64)), buffer.New(make([]byte, 3)))
	if len(z.got) != 1 || z.got[0] != 64 {
		t.Errorf("buffer sizes = %v, want [64] (6 + 20 %% is under the minimum)", z.got)
	}
	if a.nilQueries+b.nilQueries != 0 {
		t.Error("Process(nil) was called on a Sizer")
	}
}

// A nil source has no length: a Sizer is told 0.
func TestChainSizerGetsZeroForANilSource(t *testing.T) {
	a := &sizedUp{mul: 2}
	ch := chain.New((&sizes{}).factory, a, &sizedUp{mul: 1})
	if got := ch.Process(nil, nil); got != 0 {
		t.Errorf("Process(nil, nil) = %d, want 0", got)
	}
	if len(a.asked) != 1 || a.asked[0] != 0 {
		t.Errorf("OutLen got %v, want [0]", a.asked)
	}
}

// The same in Adapter: the intermediate buffer follows the first processor's OutLen.
func TestAdapterSizesItsBufferThroughOutLen(t *testing.T) {
	first := &sizedUp{mul: 4}
	var z sizes
	ad := chain.NewAdapter[float32, byte, byte, *buffer.Ring[byte]](z.factory, double{}, first)
	out := buffer.New(make([]float32, 0, 64))
	if n := ad.Process(out, buffer.New([]byte{1, 2, 3})); n != 12 {
		t.Fatalf("Process = %d, want 12", n)
	}
	if len(z.got) != 1 || z.got[0] != 64 { // 12 + 2 < 64
		t.Errorf("buffer sizes = %v, want [64]", z.got)
	}
	if got := ad.Process(nil, buffer.New(make([]byte, 50))); got != 200 {
		t.Errorf("Process(nil, 50) = %d, want 200", got)
	}
	if first.nilQueries != 0 {
		t.Errorf("Process(nil) was called %d times on a Sizer", first.nilQueries)
	}
	ad.Process(buffer.New(make([]float32, 0, 256)), buffer.New(make([]byte, 50)))
	if len(z.got) != 2 || z.got[1] != 240 { // 200 + 40
		t.Errorf("buffer sizes = %v, want [64 240]", z.got)
	}
}
