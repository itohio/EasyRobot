package chain_test

import (
	"math/rand"
	"slices"
	"testing"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// The reference is the pipeline as a function on slices: every stage of the chain adds 1 to each sample (incr), so a chunk of n bytes comes out as
// the same chunk plus the number of stages, n of them, whatever the sizes of the chunks that went through before.

func plus(in []byte, k int) []byte {
	out := make([]byte, len(in))
	for i, v := range in {
		out[i] = v + byte(k)
	}
	return out
}

func chunkSizes(seed int64) []int {
	r := rand.New(rand.NewSource(seed))
	sizes := []int{3, 200, 5, 1000, 0, 64, 1, 777, 2}
	for i := 0; i < 12; i++ {
		sizes = append(sizes, r.Intn(300))
	}
	return sizes
}

func runChunks(t *testing.T, name string, process func(dst buffer.Writer[byte], src buffer.Reader[byte]) int, stages int, sizes []int) {
	t.Helper()
	r := rand.New(rand.NewSource(99))
	for call, n := range sizes {
		in := make([]byte, n)
		r.Read(in)
		out := buffer.New(make([]byte, 0, n+8))
		got := process(out, buffer.New(slices.Clone(in)))
		want := plus(in, stages)
		if got != len(want) || !slices.Equal(out.Items(), want) && !(len(want) == 0 && out.Len() == 0) {
			t.Fatalf("%s: call %d with %d samples (after %v): returned %d and wrote %d samples, the model has %d (first mismatch at %d)", name, call, n, sizes[:call], got, out.Len(), len(want), firstDiff(out.Items(), want))
		}
	}
}

func firstDiff(a, b []byte) int {
	for i := 0; i < min(len(a), len(b)); i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return min(len(a), len(b))
}

// A chain whose intermediate buffers are sized by the first chunk must still carry a later, longer chunk whole: the buffers sized for 3 samples
// (64 with the minimum) once cut a 200-sample chunk to 64 without an error.
func TestChainCarriesChunksLongerThanTheFirstOne(t *testing.T) {
	for _, stages := range []int{2, 3} {
		procs := make([]chain.Processor[byte, byte], stages)
		for i := range procs {
			procs[i] = incr{}
		}
		ringFactory := func(cap int) *buffer.Ring[byte] { return buffer.NewRing(make([]byte, 0, cap)) }
		c := chain.New[byte, *buffer.Ring[byte]](ringFactory, procs...)
		runChunks(t, "chain over rings", c.Process, stages, chunkSizes(int64(stages)))
	}
}

// The same with the buffers that grow: nothing may depend on the buffer type.
func TestChainOverGrowingBuffersMatchesTheModel(t *testing.T) {
	valuesFactory := func(cap int) *buffer.Values[byte] { return buffer.New(make([]byte, 0, cap)) }
	c := chain.New[byte, *buffer.Values[byte]](valuesFactory, incr{}, incr{}, incr{})
	runChunks(t, "chain over values", c.Process, 3, chunkSizes(5))
}

// The documented way to resize after a change of source size: "call Process with nil dst to recalculate buffer sizes".
func TestChainNilDstRecalculatesTheBufferSizes(t *testing.T) {
	ringFactory := func(cap int) *buffer.Ring[byte] { return buffer.NewRing(make([]byte, 0, cap)) }
	c := chain.New[byte, *buffer.Ring[byte]](ringFactory, incr{}, incr{})
	small := buffer.New(make([]byte, 3))
	c.Process(buffer.New(make([]byte, 0, 16)), small)
	big := make([]byte, 500)
	if est := c.Process(nil, buffer.New(slices.Clone(big))); est != 500 {
		t.Fatalf("size query for 500 samples = %d", est)
	}
	out := buffer.New(make([]byte, 0, 600))
	if got := c.Process(out, buffer.New(slices.Clone(big))); got != 500 || out.Len() != 500 {
		t.Fatalf("after the size query a chunk of 500 gave %d samples (Len %d), want 500", got, out.Len())
	}
}

func TestAdapterCarriesChunksLongerThanTheFirstOne(t *testing.T) {
	ringFactory := func(cap int) *buffer.Ring[byte] { return buffer.NewRing(make([]byte, 0, cap)) }
	a := chain.NewAdapter[float32, byte, byte, *buffer.Ring[byte]](ringFactory, double{}, incr{})
	r := rand.New(rand.NewSource(7))
	for call, n := range chunkSizes(3) {
		in := make([]byte, n)
		r.Read(in)
		out := buffer.New(make([]float32, 0, n+8))
		got := a.Process(out, buffer.New(slices.Clone(in)))
		want := make([]float32, n)
		for i, v := range in {
			want[i] = 2 * float32(v+1)
		}
		if got != n || !slices.Equal(out.Items(), want) && n != 0 {
			t.Fatalf("call %d with %d samples: returned %d, wrote %d, want %d", call, n, got, out.Len(), n)
		}
	}
}

// Reset in the middle of a stream puts the chain back where it started: the next chunk comes out as the model says.
func TestChainAndAdapterResetMidStream(t *testing.T) {
	valuesFactory := func(cap int) *buffer.Values[byte] { return buffer.New(make([]byte, 0, cap)) }
	c := chain.New[byte, *buffer.Values[byte]](valuesFactory, incr{}, incr{})
	runChunks(t, "before reset", c.Process, 2, []int{10, 20})
	c.Reset()
	runChunks(t, "after reset", c.Process, 2, []int{30, 5})
}

// An empty input is not an error: nothing is written and the count is 0.
func TestChainEmptyInput(t *testing.T) {
	valuesFactory := func(cap int) *buffer.Values[byte] { return buffer.New(make([]byte, 0, cap)) }
	c := chain.New[byte, *buffer.Values[byte]](valuesFactory, incr{}, incr{})
	out := buffer.New(make([]byte, 0, 8))
	if got := c.Process(out, buffer.New([]byte{})); got != 0 || out.Len() != 0 {
		t.Fatalf("empty input: returned %d, wrote %d", got, out.Len())
	}
	if got := c.Process(nil, buffer.New(make([]byte, 7))); got != 7 {
		t.Fatalf("size query of 7 samples = %d", got)
	}
}

// up4: byte -> byte, every sample becomes four (value, value+1, value+2, value+3); its size query says 4 times what it was given.
type up4 struct{}

func (up4) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	if dst == nil {
		return 4 * src.Len()
	}
	in := make([]byte, src.Len())
	src.Read(in)
	out := make([]byte, 0, 4*len(in))
	for _, v := range in {
		out = append(out, v, v+1, v+2, v+3)
	}
	dst.Write(out)
	return len(out)
}
func (up4) Reset() {}

// An expanding stage in the middle: the buffers after it must hold four times what went in, whatever the chunk sizes.
func TestChainWithAnExpandingStageMatchesTheModel(t *testing.T) {
	ringFactory := func(cap int) *buffer.Ring[byte] { return buffer.NewRing(make([]byte, 0, cap)) }
	c := chain.New[byte, *buffer.Ring[byte]](ringFactory, incr{}, up4{}, incr{})
	r := rand.New(rand.NewSource(11))
	for call, n := range chunkSizes(8) {
		in := make([]byte, n)
		r.Read(in)
		want := make([]byte, 0, 4*n)
		for _, v := range in {
			v += 1
			want = append(want, v+1, v+2, v+3, v+4)
		}
		out := buffer.New(make([]byte, 0, 4*n+8))
		got := c.Process(out, buffer.New(slices.Clone(in)))
		if got != 4*n || !slices.Equal(out.Items(), want) && n != 0 {
			t.Fatalf("call %d with %d samples: returned %d, wrote %d, want %d (first mismatch at %d)", call, n, got, out.Len(), 4*n, firstDiff(out.Items(), want))
		}
	}
}

// A chain of no processors is the identity: the input comes out unchanged, the size query is the input length.
func TestEmptyChainPassesItsInputThrough(t *testing.T) {
	valuesFactory := func(cap int) *buffer.Values[byte] { return buffer.New(make([]byte, 0, cap)) }
	c := chain.New[byte, *buffer.Values[byte]](valuesFactory)
	r := rand.New(rand.NewSource(4))
	for _, n := range []int{0, 1, 63, 64, 65, 500} {
		in := make([]byte, n)
		r.Read(in)
		if est := c.Process(nil, buffer.New(slices.Clone(in))); est != n {
			t.Fatalf("size query of %d samples = %d", n, est)
		}
		out := buffer.New(make([]byte, 0, n+1))
		if got := c.Process(out, buffer.New(slices.Clone(in))); got != n || !slices.Equal(out.Items(), in) && n != 0 {
			t.Fatalf("%d samples through an empty chain: returned %d, wrote %v", n, got, out.Len())
		}
	}
}
