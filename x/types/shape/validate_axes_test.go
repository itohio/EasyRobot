package shape

import (
	"slices"
	"testing"
)

// ValidateAxes only reads the caller's slice: it neither reorders it nor allocates.
func TestValidateAxesLeavesTheCallersSliceAlone(t *testing.T) {
	s := NewShape(2, 3, 4, 5)
	axes := []int{3, 0, 2}
	want := slices.Clone(axes)
	if err := s.ValidateAxes(axes); err != nil {
		t.Fatalf("ValidateAxes(%v) = %v, want nil", want, err)
	}
	if !slices.Equal(axes, want) {
		t.Fatalf("ValidateAxes reordered the caller's slice: got %v, want %v", axes, want)
	}
}

func TestValidateAxesAllocatesNothing(t *testing.T) {
	s := NewShape(2, 3, 4, 5)
	axes := []int{3, 0, 2}
	if got := testing.AllocsPerRun(100, func() { _ = s.ValidateAxes(axes) }); got != 0 {
		t.Fatalf("ValidateAxes allocated %v times per call, want 0", got)
	}
}

// A duplicate is reported at its second occurrence, and an out-of-range axis before it wins.
func TestValidateAxesReportsTheFirstFault(t *testing.T) {
	s := NewShape(2, 3, 4)
	cases := []struct {
		axes []int
		want string
	}{
		{[]int{1, 0, 1}, "tensor: duplicate axis 1"},
		{[]int{2, 2, 5}, "tensor: duplicate axis 2"},
		{[]int{0, 3, 0}, "tensor: axis 3 out of range for rank 3"},
		{[]int{-1, -1}, "tensor: axis -1 out of range for rank 3"},
	}
	for _, c := range cases {
		err := s.ValidateAxes(c.axes)
		if err == nil || err.Error() != c.want {
			t.Errorf("ValidateAxes(%v) = %v, want %q", c.axes, err, c.want)
		}
	}
}
