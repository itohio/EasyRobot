package chain_test

import (
	"testing"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// sizer answers a size query (dst == nil) with a fixed size, or with the source length times mul when it has no
// fixed size, and counts the queries it was asked and the ones whose source was nil.
type sizer struct {
	fixed, mul    int
	queries, nils int
}

func (s *sizer) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	if dst != nil {
		return 0
	}
	s.queries++
	if src == nil {
		s.nils++
		return s.fixed
	}
	if s.fixed != 0 {
		return s.fixed
	}
	return s.mul * src.Len()
}
func (s *sizer) Reset() {}

func ring(cap int) *buffer.Ring[byte] { return buffer.NewRing(make([]byte, 0, cap)) }

// A size query takes the source size from src.Len() and does not ask the first processor: the first processor
// is skipped, the second one sees a reader that reports that size.
func TestChainSizeQueryReadsTheSourceLength(t *testing.T) {
	first, second := &sizer{mul: 100}, &sizer{mul: 2}
	c := chain.New(ring, first, second)
	if got := c.Process(nil, buffer.New([]byte{1, 2, 3})); got != 6 {
		t.Errorf("Process(nil, 3 samples) = %d, want 6 (2 x the source length)", got)
	}
	if first.queries != 0 {
		t.Errorf("the first processor was asked %d times; the source length answers", first.queries)
	}
}

// A nil source has no length: the first processor is asked for the size instead, with the nil source.
func TestChainSizeQueryWithNilSourceAsksTheFirstProcessor(t *testing.T) {
	first, second := &sizer{fixed: 5}, &sizer{mul: 2}
	c := chain.New(ring, first, second)
	if got := c.Process(nil, nil); got != 10 {
		t.Errorf("Process(nil, nil) = %d, want 10 (the first processor's 5, doubled)", got)
	}
	if first.nils != 1 {
		t.Errorf("the first processor saw a nil source %d times, want 1", first.nils)
	}
}

// Setting up the intermediate buffers estimates the source size the same way, so a nil source reaches the
// first processor instead of panicking.
func TestChainBufferSetupWithNilSource(t *testing.T) {
	first, second := &sizer{fixed: 5}, &sizer{mul: 2}
	c := chain.New(ring, first, second)
	dst := buffer.NewRing(make([]byte, 0, 16))
	if got := c.Process(dst, nil); got != 0 {
		t.Errorf("Process(dst, nil) = %d, want 0 (the sizers write nothing)", got)
	}
	if first.nils == 0 {
		t.Error("the first processor never saw the nil source")
	}
}
