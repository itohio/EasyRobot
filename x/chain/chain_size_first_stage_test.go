package chain_test

import (
	"testing"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// stretch writes f(n) bytes for n bytes read; its size query says f(src.Len()).
type stretch struct{ f func(n int) int }

func (p stretch) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	if dst == nil {
		return p.f(src.Len())
	}
	n := src.Len()
	in := make([]byte, n)
	src.Read(in)
	out := make([]byte, p.f(n))
	for i := range out {
		if n > 0 {
			out[i] = in[i%n]
		}
	}
	dst.Write(out)
	return len(out)
}
func (stretch) Reset() {}

func lengthStages() map[string]stretch {
	return map[string]stretch{
		"x2": {func(n int) int { return 2 * n }},
		"/2": {func(n int) int { return n / 2 }},
		"+5": {func(n int) int { return n + 5 }},
	}
}

// The size query is the chain's output length, whatever the first stage does to the length and however many stages follow it:
// the documented use (README, Chain.Process) sizes the destination from it.
func TestChainSizeQueryIsTheOutputLengthWhenTheFirstStageChangesTheLength(t *testing.T) {
	ring := func(c int) *buffer.Ring[byte] { return buffer.NewRing(make([]byte, 0, c)) }
	identity := stretch{func(n int) int { return n }}
	for name, first := range lengthStages() {
		for later := 0; later <= 2; later++ {
			for _, n := range []int{10, 100, 500} {
				procs := []chain.Processor[byte, byte]{first}
				for i := 0; i < later; i++ {
					procs = append(procs, identity)
				}
				c := chain.New(ring, procs...)
				answer := c.Process(nil, buffer.New(make([]byte, n)))
				actual := c.Process(buffer.NewRing(make([]byte, 0, 4096)), buffer.New(make([]byte, n)))
				if answer != actual {
					t.Errorf("first stage %s, %d later, %d in: Process(nil, src) = %d, the chain writes %d", name, later, n, answer, actual)
				}
			}
		}
	}
}

// The README's flow: size the destination from the query, then process. A destination sized from the answer holds the whole output.
func TestDestinationSizedFromTheSizeQueryHoldsTheWholeOutput(t *testing.T) {
	ring := func(c int) *buffer.Ring[byte] { return buffer.NewRing(make([]byte, 0, c)) }
	c := chain.New(ring, chain.Processor[byte, byte](stretch{func(n int) int { return 2 * n }}), stretch{func(n int) int { return n }})
	src := buffer.New(make([]byte, 100))
	size := c.Process(nil, src)
	dst := buffer.NewRing(make([]byte, 0, size))
	if written := c.Process(dst, src); dst.Len() != written {
		t.Errorf("the chain wrote %d samples and the destination sized from the query (%d) holds %d", written, size, dst.Len())
	}
}
