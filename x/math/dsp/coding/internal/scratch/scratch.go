// Package scratch holds the one helper the codecs under x/math/dsp/coding use to keep their Process methods from
// allocating: a reusable output slice.
package scratch

// Bytes returns n zero bytes backed by *p, growing *p only when it is smaller than n. A codec keeps *p in its own
// state, so after the first call of a given size Process allocates nothing; the zeroing is what make([]byte, n)
// gave, which the codecs that set bits with |= rely on.
func Bytes(p *[]byte, n int) []byte {
	if cap(*p) < n {
		*p = make([]byte, n)
		return *p
	}
	b := (*p)[:n]
	clear(b)
	return b
}
