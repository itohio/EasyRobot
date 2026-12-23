package main

import "testing"

func TestGapCounterCountsSkippedBlocks(t *testing.T) {
	var g gapCounter
	for _, seq := range []uint32{0, 1, 2, 5, 6, 10} { // 3,4 and 7,8,9 were skipped
		g.see(seq)
	}
	if g.Blocks != 6 || g.Lost != 5 {
		t.Fatalf("blocks %d lost %d, want 6 and 5", g.Blocks, g.Lost)
	}
}

// The first block is whatever Seq it carries: nothing before it was lost.
func TestGapCounterFirstBlockIsNotAGap(t *testing.T) {
	var g gapCounter
	g.see(7)
	g.see(8)
	if g.Blocks != 2 || g.Lost != 0 {
		t.Fatalf("blocks %d lost %d, want 2 and 0", g.Blocks, g.Lost)
	}
}

func TestGapCounterSeqWraps(t *testing.T) {
	var g gapCounter
	g.see(^uint32(0) - 1)
	g.see(^uint32(0))
	g.see(1) // 0 was skipped across the wrap
	if g.Lost != 1 {
		t.Fatalf("lost %d, want 1", g.Lost)
	}
}
