package buffer

import "testing"

// TestPoolGetPutAllocateNothing pins, at 0, the allocations of one Get and Put of the same buffer once the pool is warm:
// a tier below the largest, a middle one, and the unbounded one. Put used to box the slice header into the sync.Pool's
// interface, one heap allocation per call, which every fp32 kernel that takes a scratch buffer paid twice or more.
func TestPoolGetPutAllocateNothing(t *testing.T) {
	if raceOn {
		t.Skip("sync.Pool drops Puts at random under -race")
	}
	var p Pool[float32]
	for _, n := range []int{10, 1000, 5000} {
		p.Put(p.Get(n)) // warm: creates the buffer and the box that carries it
		got := testing.AllocsPerRun(100, func() { p.Put(p.Get(n)) })
		if got != 0 {
			t.Errorf("Get(%d)+Put: %v allocations per cycle, want 0", n, got)
		}
	}
}

// TestPoolBuffersAreNotShared takes two buffers of one tier, puts both back and takes two again: they must be two
// different arrays. The pool carries each buffer in a box it reuses; a box handed out while it still held its slice
// would give the same buffer to two callers.
func TestPoolBuffersAreNotShared(t *testing.T) {
	var p Pool[int]
	a, b := p.Get(10), p.Get(10)
	for i := range a {
		a[i], b[i] = 1, 2
	}
	p.Put(a)
	p.Put(b)
	for round := 0; round < 3; round++ {
		c, d := p.Get(10), p.Get(10)
		if &c[0] == &d[0] {
			t.Fatalf("round %d: Get returned the same buffer twice", round)
		}
		for i := range c {
			c[i], d[i] = 7, 8
		}
		for i := range c {
			if c[i] != 7 || d[i] != 8 {
				t.Fatalf("round %d: the two buffers overlap at %d: %d, %d", round, i, c[i], d[i])
			}
		}
		p.Put(c)
		p.Put(d)
	}
}
