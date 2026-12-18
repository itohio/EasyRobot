package main

import "testing"

func TestPatternHasNoRepeatedWord(t *testing.T) {
	var buf [Words]uint32
	fill(&buf)
	seen := map[uint32]int{}
	for i, w := range buf {
		if j, ok := seen[w]; ok {
			t.Fatalf("words %d and %d are both %#x: a copy that swapped them would pass", j, i, w)
		}
		seen[w] = i
	}
}

func TestFirstMismatch(t *testing.T) {
	var src, dst [Words]uint32
	fill(&src)
	if got := firstMismatch(&src, &dst); got != 1 { // dst is all zero; src[0] is 0 too, so the first difference is word 1
		t.Fatalf("empty destination: first mismatch %d, want 1", got)
	}
	dst = src
	if got := firstMismatch(&src, &dst); got != -1 {
		t.Fatalf("equal buffers: %d, want -1", got)
	}
	for _, at := range []int{0, 1, Words / 2, Words - 1} {
		dst = src
		dst[at] ^= 1
		if got := firstMismatch(&src, &dst); got != at {
			t.Fatalf("one bit wrong at word %d: reported %d", at, got)
		}
	}
	dst = src
	dst[7], dst[200] = dst[200], dst[7] // two words swapped: the first of them is reported
	if got := firstMismatch(&src, &dst); got != 7 {
		t.Fatalf("swapped words 7 and 200: reported %d, want 7", got)
	}
}
