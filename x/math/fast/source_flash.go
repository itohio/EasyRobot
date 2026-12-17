//go:build fasttables

package fast

// With -tags fasttables the constructors point their slices at the arrays in tables_gen.go: no heap, no boot-time
// computation, no copy. The arrays exist for the named sizes only; any other size panics with flashSizeError, because a
// run-time fallback would put the soft-float build and the heap use back into the image the tag was chosen to avoid.

// flashSizeError is the panic value of a constructor given a power of two that has no generated table.
type flashSizeError Size

func (e flashSizeError) Error() string {
	b := append([]byte(nil), "fast: no generated flash table of size "...)
	n := int64(e)
	var d [20]byte
	i := len(d)
	for ok := true; ok; ok = n > 0 {
		i--
		d[i] = byte('0' + n%10)
		n /= 10
	}
	b = append(b, d[i:]...)
	return string(append(b, " (named sizes only; add it to gen.go and run go generate)"...))
}

func sinSource(n Size) []float32 {
	if t := genSin(n); t != nil {
		return t
	}
	panic(flashSizeError(n))
}

func expSource(n Size) []float32 {
	if t := genExp(n); t != nil {
		return t
	}
	panic(flashSizeError(n))
}

func logSource(n Size) []float32 {
	if t := genLog(n); t != nil {
		return t
	}
	panic(flashSizeError(n))
}

func sinQ15Source(n Size) []int16 {
	if t := genSinQ15(n); t != nil {
		return t
	}
	panic(flashSizeError(n))
}

func expQ30Source(n Size) []uint32 {
	if t := genExpQ30(n); t != nil {
		return t
	}
	panic(flashSizeError(n))
}

func logQ16Source(n Size) []uint16 {
	if t := genLogQ16(n); t != nil {
		return t
	}
	panic(flashSizeError(n))
}
