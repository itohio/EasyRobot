package mat

import (
	"errors"
	"testing"

	"github.com/chewxy/math32"
)

// The singularity threshold of Inverse is absolute (SingularityTolerance, 1e-6): it does not follow the scale of the
// matrix. These pin what each type compares with it, as its doc says.

func scaledIdentity(n int, s float32) Matrix {
	m := New(n, n)
	for i := 0; i < n; i++ {
		m[i][i] = s
	}
	return m
}

// A scaled identity is as well conditioned as any matrix, but is refused when its scale is small: by pivot for Matrix and
// Matrix4x4 (s under 1e-6), by determinant s^n for Matrix2x2 (s under 1e-3) and Matrix3x3 (s under 1e-2).
func TestInverseThresholdIsAbsoluteSmallWellConditionedMatrixIsRefused(t *testing.T) {
	type attempt func(s float32) error
	invert := func(n int) attempt {
		return func(s float32) error { return scaledIdentity(n, s).Inverse(New(n, n)) }
	}
	cases := []struct {
		name     string
		try      attempt
		accepted float32 // just above the threshold of the type: inverted
		refused  float32 // just below it: ErrSingular
	}{
		{"Matrix 3x3 by pivot", invert(3), 2e-6, 5e-7},
		{"Matrix 6x6 by pivot", invert(6), 2e-6, 5e-7},
		{"Matrix4x4 by pivot", func(s float32) error {
			m := Matrix4x4{{s, 0, 0, 0}, {0, s, 0, 0}, {0, 0, s, 0}, {0, 0, 0, s}}
			var inv Matrix4x4
			return m.Inverse(&inv)
		}, 2e-6, 5e-7},
		{"Matrix2x2 by determinant", func(s float32) error {
			var inv Matrix2x2
			return Matrix2x2{{s, 0}, {0, s}}.Inverse(&inv)
		}, 2e-3, 5e-4},
		{"Matrix3x3 by determinant", func(s float32) error {
			var inv Matrix3x3
			return Matrix3x3{{s, 0, 0}, {0, s, 0}, {0, 0, s}}.Inverse(&inv)
		}, 2e-2, 5e-3},
	}
	for _, c := range cases {
		if err := c.try(c.accepted); err != nil {
			t.Errorf("%s: scale %g: %v, want it inverted", c.name, c.accepted, err)
		}
		if err := c.try(c.refused); !errors.Is(err, ErrSingular) {
			t.Errorf("%s: scale %g: %v, want ErrSingular", c.name, c.refused, err)
		}
	}
}

// The same relative singularity at another scale gets another verdict: [[1,1],[1,1+e]] with e one float32 step leaves a
// pivot of 1.2e-7 and is refused; the matrix times 1000 leaves 6.1e-5 and is inverted, with an inverse that is only as
// good as float32 allows.
func TestInverseThresholdIsAbsoluteLargeNearlySingularMatrixIsAccepted(t *testing.T) {
	near := func(scale float32) Matrix {
		one := scale
		return New(2, 2, one, one, one, math32.Nextafter(one, 2*one))
	}
	if err := near(1).Inverse(New(2, 2)); !errors.Is(err, ErrSingular) {
		t.Errorf("scale 1: %v, want ErrSingular", err)
	}
	if err := near(1000).Inverse(New(2, 2)); err != nil {
		t.Errorf("scale 1000: %v, want it inverted", err)
	}

	var inv Matrix2x2
	if err := (Matrix2x2{{1e4, 1e4}, {1e4, 1e4 + 0.5}}).Inverse(&inv); err != nil {
		t.Errorf("Matrix2x2 with entries of 1e4 and a determinant of 5000: %v, want it inverted", err)
	}
}
