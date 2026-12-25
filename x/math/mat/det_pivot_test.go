package mat

import (
	"math"
	"testing"
)

// detRef is the determinant by elimination with partial pivoting in float64.
func detRef(a [][]float64) float64 {
	n := len(a)
	m := make([][]float64, n)
	for i := range m {
		m[i] = append([]float64(nil), a[i]...)
	}
	d := 1.0
	for c := 0; c < n; c++ {
		p := c
		for i := c + 1; i < n; i++ {
			if math.Abs(m[i][c]) > math.Abs(m[p][c]) {
				p = i
			}
		}
		if m[p][c] == 0 {
			return 0
		}
		if p != c {
			m[c], m[p] = m[p], m[c]
			d = -d
		}
		d *= m[c][c]
		for i := c + 1; i < n; i++ {
			f := m[i][c] / m[c][c]
			for j := c; j < n; j++ {
				m[i][j] -= f * m[c][j]
			}
		}
	}
	return d
}

// Det of an invertible matrix whose leading pivot is zero (a permutation, or a matrix with a zero on the diagonal) is
// the determinant, not NaN from dividing by that zero: eliminating without a row exchange cannot start.
func TestDetWithAZeroPivot(t *testing.T) {
	defer deadline(t)()
	for _, tc := range []struct {
		name string
		rows [][]float64
	}{
		{"swap", [][]float64{{0, 1}, {1, 0}}},
		{"cycle", [][]float64{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}},
		{"scaled swap", [][]float64{{2, 0, 0}, {0, 0, 1}, {0, 1, 0}}},
		{"zero corner", [][]float64{{0, 2, 3}, {4, 5, 6}, {7, 8, 10}}},
		{"zero in the middle", [][]float64{{1, 2, 3}, {2, 4, 1}, {3, 1, 2}}},
		{"4x4", [][]float64{{0, 0, 0, 3}, {1, 0, 0, 0}, {0, 2, 0, 0}, {0, 0, 5, 0}}},
	} {
		m := New(len(tc.rows), len(tc.rows))
		for i, r := range tc.rows {
			for j, v := range r {
				m[i][j] = float32(v)
			}
		}
		want := detRef(tc.rows)
		if got := float64(m.Det()); !(math.Abs(got-want) <= 1e-5*(1+math.Abs(want))) {
			t.Errorf("%s: Det = %g, want %g", tc.name, got, want)
		}
	}
}

// A singular matrix has determinant 0 (also with a zero pivot), and Det does not change the receiver.
func TestDetOfSingularMatrices(t *testing.T) {
	defer deadline(t)()
	for _, rows := range [][][]float32{
		{{1, 2}, {2, 4}},
		{{0, 0}, {0, 0}},
		{{0, 1, 2}, {0, 2, 4}, {0, 3, 7}},
		{{1, 2, 3}, {2, 4, 6}, {0, 1, 5}},
	} {
		m := New(len(rows), len(rows))
		for i := range rows {
			copy(m[i], rows[i])
		}
		if got := m.Det(); got != 0 {
			t.Errorf("Det of singular %v = %g, want 0", rows, got)
		}
		for i := range rows {
			for j := range rows[i] {
				if m[i][j] != rows[i][j] {
					t.Fatalf("Det changed the receiver: %v", m)
				}
			}
		}
	}
}
