package main

// Words is the size of the copy: 256 words, 1 KiB.
const Words = 256

// pattern is the word the source holds at index i. The multiplier is odd, so the 32-bit product is a bijection: no two words of the source
// are equal and a copy that lands a word at the wrong index is caught, not just a copy that loses one.
func pattern(i int) uint32 { return uint32(i) * 0x9E3779B1 }

// fill writes the pattern into buf.
func fill(buf *[Words]uint32) {
	for i := range buf {
		buf[i] = pattern(i)
	}
}

// firstMismatch is the index of the first word where dst differs from src, or -1 when the two are equal.
func firstMismatch(src, dst *[Words]uint32) int {
	for i := range src {
		if src[i] != dst[i] {
			return i
		}
	}
	return -1
}
