package shape

import (
	"slices"
	"testing"
)

// wide is a shape of rank MAX_DIMS+1: rows of 1 and a last dim of 2, so the size is 2 and the strides are [2 2 ... 2 1].
func wide() Shape {
	s := make(Shape, MAX_DIMS+1)
	for i := range s {
		s[i] = 1
	}
	s[len(s)-1] = 2
	return s
}

// noPanic runs f and fails the test, naming what, if it panics.
func noPanic(t *testing.T, what string, f func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("%s panicked: %v", what, r)
		}
	}()
	f()
}

// The package says shapes have at most MAX_DIMS dimensions, but nothing stops a larger one from reaching these
// functions. Each worked on a fixed [MAX_DIMS]int and died with a slice-bounds panic at rank 17.
func TestClone_RankAboveMaxDims(t *testing.T) {
	s := wide()
	noPanic(t, "Clone of a rank-17 shape", func() {
		c := s.Clone()
		if !slices.Equal(c, s) {
			t.Errorf("Clone = %v, want %v", c, s)
		}
		c[0] = 99
		if s[0] != 1 {
			t.Errorf("writing the clone changed the original: %v", s)
		}
	})
}

func TestComputeStrides_RankAboveMaxDims(t *testing.T) {
	s := wide()
	want := make([]int, len(s))
	for i := range want {
		want[i] = 2
	}
	want[len(want)-1] = 1
	noPanic(t, "ComputeStrides(nil) of a rank-17 shape", func() {
		if got := ComputeStrides(nil, s); !slices.Equal(got, want) {
			t.Errorf("ComputeStrides = %v, want %v", got, want)
		}
	})
	noPanic(t, "Shape.Strides(short dst) of a rank-17 shape", func() {
		if got := s.Strides(make([]int, 3)); !slices.Equal(got, want) {
			t.Errorf("Strides = %v, want %v", got, want)
		}
	})
}

func TestIsContiguous_RankAboveMaxDims(t *testing.T) {
	s := wide()
	strides := ComputeStrides(make([]int, len(s)), s)
	noPanic(t, "IsContiguous of a rank-17 shape", func() {
		if !IsContiguous(strides, s) {
			t.Errorf("the canonical strides %v of %v are not contiguous", strides, s)
		}
		strides[3]++
		if IsContiguous(strides, s) {
			t.Errorf("strides %v of %v reported contiguous", strides, s)
		}
	})
}

// ToSlice and NewShape hand back the slice they were given, with no copy: the tensor code calls them per operation.
// The tests of TestNewShape and TestShapeToSlice pin that the backing array is shared; these pin that nothing is allocated.
func TestToSliceAndNewShapeDoNotAllocate(t *testing.T) {
	s := Shape{2, 3, 4}
	dims := []int{2, 3, 4}
	var sink []int
	var sh Shape
	if n := testing.AllocsPerRun(100, func() { sink = s.ToSlice() }); n != 0 {
		t.Errorf("ToSlice allocates %v times, want 0", n)
	}
	if n := testing.AllocsPerRun(100, func() { sh = NewShape(dims...) }); n != 0 {
		t.Errorf("NewShape(dims...) allocates %v times, want 0", n)
	}
	_, _ = sink, sh
}

// Clone is a real copy and takes one allocation of exactly its length.
func TestCloneAllocatesOnceForItsLength(t *testing.T) {
	s := Shape{2, 3, 4}
	var c Shape
	if n := testing.AllocsPerRun(100, func() { c = s.Clone() }); n != 1 {
		t.Errorf("Clone allocates %v times, want 1", n)
	}
	if len(c) != 3 || cap(c) != 3 {
		t.Errorf("Clone len %d cap %d, want 3 and 3", len(c), cap(c))
	}
}
