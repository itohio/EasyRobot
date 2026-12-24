package qi8

import "unsafe"

// sameSlice reports whether a and b are the same slice (data pointer and
// length).
func sameSlice[T any](a, b []T) bool {
	return len(a) == len(b) && (len(a) == 0 || &a[0] == &b[0])
}

// weightSnap is the snapshot a weighted layer takes in Prepare.
type weightSnap struct {
	w, scratch []int8
	packed     []int8 // scratch[:ScratchLen], nil when unused
	bias       []int32
	rq         []Requant
	inPlace    bool // w was packed in place inside packed
	ok         bool
}

func (s *weightSnap) same(w []int8, bias []int32, rq []Requant, scratch []int8) bool {
	return s.ok && sameSlice(w, s.w) && sameSlice(bias, s.bias) && sameSlice(rq, s.rq) && sameSlice(scratch, s.scratch)
}

// packScratch returns scratch[:n], nil when n is 0, or ErrLength when scratch
// is shorter than n.
func packScratch(scratch []int8, n int) ([]int8, error) {
	if n == 0 {
		return nil, nil
	}
	if len(scratch) < n {
		return nil, ErrLength
	}
	return scratch[:n:n], nil
}

// checkW rejects W that overlaps the backend's packed region of packed
// (from weightOffset to the end) without starting exactly at
// weightOffset: packing would overwrite rows not yet read. It reports
// whether W starts there, i.e. is packed in place (InPlaceW); W elsewhere is
// a separate copy.
func checkW(w, packed []int8) (inPlace bool, err error) {
	if len(w) == 0 || len(packed) == 0 {
		return false, nil
	}
	off := weightOffset(packed)
	ps := uintptr(unsafe.Pointer(&packed[0])) + uintptr(off)
	pe := uintptr(unsafe.Pointer(&packed[0])) + uintptr(len(packed))
	ws := uintptr(unsafe.Pointer(&w[0]))
	we := ws + uintptr(len(w))
	switch {
	case ws == ps:
		return true, nil
	case we <= ps || pe <= ws:
		return false, nil
	}
	return false, ErrLength
}

// inPlaceW returns the in-place weight slice of scratch for a backend that
// needs n bytes of Scratch, or nil.
func inPlaceW(scratch []int8, n, wLen int) []int8 {
	if n == 0 || len(scratch) < n {
		return nil
	}
	off := weightOffset(scratch)
	return scratch[off : off+wLen : off+wLen]
}
