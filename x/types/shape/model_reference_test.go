package shape

import (
	"math/rand"
	"slices"
	"testing"
)

// The reference for every iterator is the plainest one: all index tuples of the shape in row-major order (an odometer written
// out with a counter and div/mod), and the offset of a tuple is the dot product of it with the strides.

func tuples(shape []int) [][]int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	if n <= 0 {
		return nil
	}
	out := make([][]int, n)
	for k := range out {
		idx := make([]int, len(shape))
		rest := k
		for d := len(shape) - 1; d >= 0; d-- {
			idx[d] = rest % shape[d]
			rest /= shape[d]
		}
		out[k] = idx
	}
	return out
}

func dot(idx, strides []int) int {
	s := 0
	for i := range idx {
		s += idx[i] * strides[i]
	}
	return s
}

func randStrides(r *rand.Rand, rank int) []int {
	s := make([]int, rank)
	for i := range s {
		s[i] = r.Intn(9) - 3 // negative and zero (broadcast) strides included
	}
	return s
}

func randShape(r *rand.Rand, rank int, allowZero bool) []int {
	s := make([]int, rank)
	for i := range s {
		s[i] = 1 + r.Intn(4)
		if allowZero && r.Intn(6) == 0 {
			s[i] = 0
		}
	}
	return s
}

// IterateOffsets and IterateOffsetsWithIndices visit every index tuple of the shape once, in row-major order, with the offsets of
// each of the two stride sets.
func TestIterateOffsetsVisitsTheTuplesOfTheShape(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for it := 0; it < 300; it++ {
		rank := 1 + r.Intn(5)
		shape := randShape(r, rank, false)
		sd, ss := randStrides(r, rank), randStrides(r, rank)
		want := tuples(shape)
		var gotOff [][2]int
		IterateOffsets(shape, sd, ss, func(o []int) { gotOff = append(gotOff, [2]int{o[0], o[1]}) })
		var gotIdx [][]int
		IterateOffsetsWithIndices(shape, sd, ss, func(idx, o []int) {
			gotIdx = append(gotIdx, slices.Clone(idx))
			if o[0] != dot(idx, sd) || o[1] != dot(idx, ss) {
				t.Fatalf("shape %v strides %v %v: at %v offsets %v, want %d %d", shape, sd, ss, idx, o, dot(idx, sd), dot(idx, ss))
			}
		})
		if len(gotOff) != len(want) || len(gotIdx) != len(want) {
			t.Fatalf("shape %v: %d and %d visits, want %d", shape, len(gotOff), len(gotIdx), len(want))
		}
		for k, idx := range want {
			if !slices.Equal(gotIdx[k], idx) || gotOff[k] != [2]int{dot(idx, sd), dot(idx, ss)} {
				t.Fatalf("shape %v visit %d: indices %v offsets %v, want %v and %v", shape, k, gotIdx[k], gotOff[k], idx, [2]int{dot(idx, sd), dot(idx, ss)})
			}
		}
	}
}

// A shape with a zero dimension holds no elements, so nothing is visited: the callback used to run once, on offsets 0 of an empty array.
func TestIterateOffsetsVisitsNothingForAnEmptyShape(t *testing.T) {
	for _, shape := range [][]int{{0}, {3, 0}, {0, 3}, {2, 0, 4}, {2, -1}} {
		st := make([]int, len(shape))
		n := 0
		IterateOffsets(shape, st, st, func([]int) { n++ })
		m := 0
		IterateOffsetsWithIndices(shape, st, st, func([]int, []int) { m++ })
		if n != 0 || m != 0 {
			t.Errorf("shape %v holds %d elements: IterateOffsets visited %d, IterateOffsetsWithIndices %d", shape, SizeFromShape(shape), n, m)
		}
	}
}

// AdvanceOffsets, AdvanceOffsets3 and AdvanceOffsets4 step the same walk with 2, 3 and 4 stride sets.
func TestAdvanceOffsetsMatchTheDotProducts(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	for it := 0; it < 300; it++ {
		rank := 1 + r.Intn(5)
		shape := randShape(r, rank, false)
		s := [4][]int{randStrides(r, rank), randStrides(r, rank), randStrides(r, rank), randStrides(r, rank)}
		want := tuples(shape)

		idx2, off2 := make([]int, rank), make([]int, 2)
		idx3, off3 := make([]int, rank), make([]int, 3)
		idx4, off4 := make([]int, rank), make([]int, 4)
		for k, tup := range want {
			if !slices.Equal(idx2, tup) || !slices.Equal(idx3, tup) || !slices.Equal(idx4, tup) {
				t.Fatalf("shape %v step %d: indices %v %v %v, want %v", shape, k, idx2, idx3, idx4, tup)
			}
			for i := range off2 {
				if off2[i] != dot(tup, s[i]) {
					t.Fatalf("shape %v step %d: 2-set offsets %v", shape, k, off2)
				}
			}
			for i := range off3 {
				if off3[i] != dot(tup, s[i]) {
					t.Fatalf("shape %v step %d: 3-set offsets %v", shape, k, off3)
				}
			}
			for i := range off4 {
				if off4[i] != dot(tup, s[i]) {
					t.Fatalf("shape %v step %d: 4-set offsets %v", shape, k, off4)
				}
			}
			last := k == len(want)-1
			a := AdvanceOffsets(shape, idx2, off2, s[0], s[1])
			b := AdvanceOffsets3(shape, idx3, off3, s[0], s[1], s[2])
			c := AdvanceOffsets4(shape, idx4, off4, s[0], s[1], s[2], s[3])
			if a == last || b == last || c == last {
				t.Fatalf("shape %v step %d of %d: continue = %v %v %v", shape, k, len(want), a, b, c)
			}
		}
		// after the last element the walk is back at the origin
		if dot(idx2, idx2) != 0 || off2[0] != 0 || off2[1] != 0 {
			t.Fatalf("shape %v: after the last element indices %v offsets %v, want the origin", shape, idx2, off2)
		}
	}
}

// Strides are the row-major strides of the shape: stride[i] is the product of the dimensions after i, and walking the shape with them
// numbers the elements 0..size-1 in order. EnsureStrides keeps strides of the right rank and IsContiguous agrees with ComputeStrides.
func TestStridesAreRowMajor(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	for it := 0; it < 300; it++ {
		rank := 1 + r.Intn(6)
		shape := randShape(r, rank, false)
		st := ComputeStrides(nil, shape)
		for i := range st {
			p := 1
			for _, d := range shape[i+1:] {
				p *= d
			}
			if st[i] != p {
				t.Fatalf("shape %v: strides %v, stride %d should be %d", shape, st, i, p)
			}
		}
		for k, tup := range tuples(shape) {
			if dot(tup, st) != k {
				t.Fatalf("shape %v: element %d at %v has offset %d", shape, k, tup, dot(tup, st))
			}
		}
		if !IsContiguous(st, shape) || !Shape(shape).IsContiguous(st) {
			t.Fatalf("shape %v: own strides %v not contiguous", shape, st)
		}
		bad := slices.Clone(st)
		bad[r.Intn(rank)] += 1
		if IsContiguous(bad, shape) {
			t.Fatalf("shape %v: strides %v reported contiguous", shape, bad)
		}
		if !slices.Equal(EnsureStrides(nil, nil, shape), st) || !slices.Equal(EnsureStrides(make([]int, 10), []int{}, shape), st) {
			t.Fatalf("shape %v: EnsureStrides without strides is not the row-major ones", shape)
		}
		if got := EnsureStrides(nil, bad, shape); !slices.Equal(got, bad) {
			t.Fatalf("shape %v: EnsureStrides changed strides of the right rank", shape)
		}
	}
}

// ValidateAxes: in range and unique, sorted in place; rank 0 has no axes.
func TestValidateAxesMatchesTheRule(t *testing.T) {
	r := rand.New(rand.NewSource(4))
	for it := 0; it < 500; it++ {
		rank := 1 + r.Intn(5)
		shape := Shape(randShape(r, rank, false))
		axes := make([]int, r.Intn(6))
		for i := range axes {
			axes[i] = r.Intn(rank+3) - 1
		}
		wantErr := false
		seen := map[int]bool{}
		for _, a := range axes {
			if a < 0 || a >= rank || seen[a] {
				wantErr = true
			}
			seen[a] = true
		}
		err := shape.ValidateAxes(slices.Clone(axes))
		if (err != nil) != wantErr {
			t.Fatalf("shape %v axes %v: error %v, want error %v", shape, axes, err, wantErr)
		}
		if err == nil {
			cp := slices.Clone(axes)
			shape.ValidateAxes(cp)
			if !slices.IsSorted(cp) {
				t.Fatalf("axes %v not sorted in place: %v", axes, cp)
			}
		}
	}
}

// Size is the product of the dimensions, 1 for a scalar, 0 once any dimension is not positive; Equal compares the dimensions only (nil equals empty).
func TestShapeSizeAndEqual(t *testing.T) {
	r := rand.New(rand.NewSource(5))
	for it := 0; it < 300; it++ {
		shape := Shape(randShape(r, r.Intn(6), true))
		want := 1
		for _, d := range shape {
			want *= d
		}
		if got := shape.Size(); got != want {
			t.Fatalf("shape %v: Size %d, want %d", shape, got, want)
		}
		if !shape.Equal(shape.Clone()) || (len(shape) > 0 && shape.Equal(append(shape.Clone(), 1))) {
			t.Fatalf("shape %v: Equal disagrees with a clone / a longer shape", shape)
		}
	}
	if !Shape(nil).Equal(Shape{}) {
		t.Fatal("nil and empty shapes differ")
	}
}
