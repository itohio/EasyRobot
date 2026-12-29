package dsp

// The lag layout of every Correlate in this package is the full one, like numpy.correlate(a, v, "full"): for operands of
// n1 and n2 elements the result has n1+n2-1 elements, lag -(n2-1) at index 0, lag 0 at index n2-1 and lag n1-1 at index
// n1+n2-2, where lag k of a and b is sum_n a[n+k] * conj(b[n]) (no conjugate for real operands). The transform gives the
// circular correlation, lag k at index k mod N for a transform of N points, so the lags before zero sit at its end.

// placeLags writes the full lag layout of operands of n1 and n2 elements into dst from circ, the circular correlation of
// a transform of len(circ) >= n1+n2-1 points. It writes dst[:n1+n2-1] and nothing else.
func placeLags[T float32 | complex64](dst, circ []T, n1, n2 int) {
	k := n2 - 1
	copy(dst[:k], circ[len(circ)-k:])
	copy(dst[k:k+n1], circ[:n1])
}
