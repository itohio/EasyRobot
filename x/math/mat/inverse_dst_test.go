package mat

import (
	"errors"
	"fmt"
	"math"
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

// Inverse writes its result into dst whatever kind dst is, and refuses the kinds it cannot write to with an
// error, never a panic: Matrix.Inverse(dst) used to write into a copy for a fixed-size dst (View copies), so the
// caller got nil and an unchanged dst.

// inverseCase is a square matrix and a singular one of the same size, as slices, with the fixed-size type's own
// Inverse and a destination of that type.
type inverseCase struct {
	n        int
	good     [][]float32
	singular [][]float32
	// own inverts through the fixed-size type, into a destination of its own type, as a flat row-major slice.
	own func(rows [][]float32) ([]float32, error)
	// dst returns a fresh destination of the fixed-size type, and a function reading it back.
	dst func() (matTypes.Matrix, func() []float32)
}

func flat(rows [][]float32) []float32 {
	var out []float32
	for _, r := range rows {
		out = append(out, r...)
	}
	return out
}

func inverseCases() []inverseCase {
	return []inverseCase{
		{
			n:        2,
			good:     [][]float32{{4, 7}, {2, 6}},
			singular: [][]float32{{1, 2}, {1, 2}},
			own: func(r [][]float32) ([]float32, error) {
				m := New2x2(flat(r)...)
				var d Matrix2x2
				err := m.Inverse(&d)
				return flat([][]float32{d[0][:], d[1][:]}), err
			},
			dst: func() (matTypes.Matrix, func() []float32) {
				d := &Matrix2x2{}
				return d, func() []float32 { return flat([][]float32{d[0][:], d[1][:]}) }
			},
		},
		{
			n:        3,
			good:     [][]float32{{2, 1, 0}, {1, 3, 1}, {0, 2, 4}},
			singular: [][]float32{{1, 2, 3}, {1, 2, 3}, {4, 5, 6}},
			own: func(r [][]float32) ([]float32, error) {
				var m, d Matrix3x3
				for i := range m {
					copy(m[i][:], r[i])
				}
				err := m.Inverse(&d)
				return flat([][]float32{d[0][:], d[1][:], d[2][:]}), err
			},
			dst: func() (matTypes.Matrix, func() []float32) {
				d := &Matrix3x3{}
				return d, func() []float32 { return flat([][]float32{d[0][:], d[1][:], d[2][:]}) }
			},
		},
		{
			n:        4,
			good:     [][]float32{{4, 1, 0, 0}, {1, 3, 1, 0}, {0, 2, 2, 1}, {0, 0, 1, 5}},
			singular: [][]float32{{1, 2, 3, 4}, {1, 2, 3, 4}, {0, 1, 0, 1}, {2, 0, 0, 1}},
			own: func(r [][]float32) ([]float32, error) {
				var m, d Matrix4x4
				for i := range m {
					copy(m[i][:], r[i])
				}
				err := m.Inverse(&d)
				return flat([][]float32{d[0][:], d[1][:], d[2][:], d[3][:]}), err
			},
			dst: func() (matTypes.Matrix, func() []float32) {
				d := &Matrix4x4{}
				return d, func() []float32 { return flat([][]float32{d[0][:], d[1][:], d[2][:], d[3][:]}) }
			},
		},
	}
}

func toMatrix(rows [][]float32) Matrix {
	m := New(len(rows), len(rows[0]))
	for i := range rows {
		copy(m[i], rows[i])
	}
	return m
}

// call runs f and reports a panic as an error, so one panicking dst kind is one failed case, not a dead test.
func call(f func() error) (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("panic: %v", r)
		}
	}()
	return f()
}

func maxDiff(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	d := 0.0
	for i := range a {
		d = math.Max(d, math.Abs(float64(a[i]-b[i])))
	}
	return d
}

// Matrix.Inverse into a fixed-size dst gives what it gives into a slice dst, bit for bit (it is the same
// elimination), and what the fixed-size type's own Inverse gives to within 1e-5 (that one uses a formula).
func TestMatrixInverseIntoEveryFixedDst(t *testing.T) {
	for _, c := range inverseCases() {
		t.Run(fmt.Sprintf("%dx%d", c.n, c.n), func(t *testing.T) {
			m := toMatrix(c.good)
			sliceDst := New(c.n, c.n)
			if err := m.Inverse(sliceDst); err != nil {
				t.Fatalf("slice dst: %v", err)
			}
			own, err := c.own(c.good)
			if err != nil {
				t.Fatalf("own Inverse: %v", err)
			}
			if d := maxDiff(sliceDst.Flat(), own); d > 1e-5 {
				t.Fatalf("slice dst differs from the type's own Inverse by %g", d)
			}

			dst, read := c.dst()
			if err := call(func() error { return m.Inverse(dst) }); err != nil {
				t.Fatalf("fixed dst: %v", err)
			}
			if got := read(); maxDiff(got, sliceDst.Flat()) != 0 {
				t.Errorf("fixed dst holds %v, slice dst holds %v", got, sliceDst.Flat())
			}
		})
	}
}

// A singular input gives the same error for every kind of dst, the one the slice dst gives.
func TestMatrixInverseSingularIsTheSameForEveryDst(t *testing.T) {
	for _, c := range inverseCases() {
		t.Run(fmt.Sprintf("%dx%d", c.n, c.n), func(t *testing.T) {
			m := toMatrix(c.singular)
			want := m.Inverse(New(c.n, c.n))
			if !errors.Is(want, ErrSingular) {
				t.Fatalf("slice dst: %v, want ErrSingular", want)
			}
			dst, read := c.dst()
			if err := call(func() error { return m.Inverse(dst) }); !errors.Is(err, ErrSingular) {
				t.Errorf("fixed dst: %v, want ErrSingular", err)
			}
			if got := read(); maxDiff(got, make([]float32, c.n*c.n)) != 0 {
				t.Errorf("a refused inverse wrote %v into dst", got)
			}
			if _, err := c.own(c.singular); !errors.Is(err, ErrSingular) {
				t.Errorf("own Inverse: %v, want ErrSingular", err)
			}
		})
	}
}

// Each fixed-size type's Inverse writes into a slice dst of its size as well as into a pointer to its own type.
func TestFixedInverseIntoSliceDst(t *testing.T) {
	for _, c := range inverseCases() {
		t.Run(fmt.Sprintf("%dx%d", c.n, c.n), func(t *testing.T) {
			own, err := c.own(c.good)
			if err != nil {
				t.Fatal(err)
			}
			dst := New(c.n, c.n)
			err = call(func() error {
				switch c.n {
				case 2:
					return New2x2(flat(c.good)...).Inverse(dst)
				case 3:
					var m Matrix3x3
					for i := range m {
						copy(m[i][:], c.good[i])
					}
					return m.Inverse(dst)
				default:
					var m Matrix4x4
					for i := range m {
						copy(m[i][:], c.good[i])
					}
					return m.Inverse(dst)
				}
			})
			if err != nil {
				t.Fatalf("slice dst: %v", err)
			}
			if got := dst.Flat(); maxDiff(got, own) != 0 {
				t.Errorf("slice dst holds %v, pointer dst holds %v", got, own)
			}
		})
	}
}

// A dst that cannot hold the inverse is an error, not a panic and not a partial write: a fixed-size dst of
// another size, one of a rectangular type, a slice of another size.
func TestInverseDstOfTheWrongSizeIsAnError(t *testing.T) {
	type dstCase struct {
		name string
		dst  func() matTypes.Matrix
	}
	wrong := func(n int) []dstCase {
		cs := []dstCase{
			{"*Matrix3x4", func() matTypes.Matrix { return &Matrix3x4{} }},
			{"*Matrix4x3", func() matTypes.Matrix { return &Matrix4x3{} }},
			{"slice one row short", func() matTypes.Matrix { return New(n-1, n) }},
			{"slice one column short", func() matTypes.Matrix { return New(n, n-1) }},
		}
		if n != 2 {
			cs = append(cs, dstCase{"*Matrix2x2", func() matTypes.Matrix { return &Matrix2x2{} }})
		}
		if n != 3 {
			cs = append(cs, dstCase{"*Matrix3x3", func() matTypes.Matrix { return &Matrix3x3{} }})
		}
		if n != 4 {
			cs = append(cs, dstCase{"*Matrix4x4", func() matTypes.Matrix { return &Matrix4x4{} }})
		}
		return cs
	}
	for _, c := range inverseCases() {
		m := toMatrix(c.good)
		for _, d := range wrong(c.n) {
			t.Run(fmt.Sprintf("Matrix %dx%d into %s", c.n, c.n, d.name), func(t *testing.T) {
				dst := d.dst()
				if err := call(func() error { return m.Inverse(dst) }); !errors.Is(err, ErrSizeMismatch) {
					t.Errorf("got %v, want ErrSizeMismatch", err)
				}
			})
		}
	}
	for _, c := range inverseCases() {
		for _, d := range wrong(c.n) {
			t.Run(fmt.Sprintf("fixed %dx%d into %s", c.n, c.n, d.name), func(t *testing.T) {
				dst := d.dst()
				err := call(func() error {
					switch c.n {
					case 2:
						return New2x2(flat(c.good)...).Inverse(dst)
					case 3:
						var m Matrix3x3
						for i := range m {
							copy(m[i][:], c.good[i])
						}
						return m.Inverse(dst)
					default:
						var m Matrix4x4
						for i := range m {
							copy(m[i][:], c.good[i])
						}
						return m.Inverse(dst)
					}
				})
				if !errors.Is(err, ErrSizeMismatch) {
					t.Errorf("got %v, want ErrSizeMismatch", err)
				}
			})
		}
	}
}

// A dst that is not a matrix this package can write to (a value of a fixed-size type, which would be a copy, a
// nil, a type of another package) is an error, never a panic.
type foreignMatrix struct{ matTypes.Matrix }

func TestInverseUnsupportedDstIsAnError(t *testing.T) {
	dsts := map[string]matTypes.Matrix{
		"nil":               nil,
		"value Matrix2x2":   Matrix2x2{},
		"value Matrix3x3":   Matrix3x3{},
		"value Matrix4x4":   Matrix4x4{},
		"foreign":           foreignMatrix{},
		"nil *Matrix2x2":    (*Matrix2x2)(nil),
		"nil *Matrix4x4":    (*Matrix4x4)(nil),
		"nil slice (empty)": Matrix(nil),
	}
	// An empty slice cannot hold the inverse of anything: a size mismatch; the rest are not matrices to write to.
	wantFor := func(name string) error {
		if name == "nil slice (empty)" {
			return ErrSizeMismatch
		}
		return ErrUnsupportedDst
	}
	for _, c := range inverseCases() {
		m := toMatrix(c.good)
		for name, dst := range dsts {
			t.Run(fmt.Sprintf("Matrix %dx%d into %s", c.n, c.n, name), func(t *testing.T) {
				if err := call(func() error { return m.Inverse(dst) }); !errors.Is(err, wantFor(name)) {
					t.Errorf("got %v, want %v", err, wantFor(name))
				}
			})
		}
	}
	fixed := map[string]func(matTypes.Matrix) error{
		"Matrix2x2": func(d matTypes.Matrix) error { return New2x2(4, 7, 2, 6).Inverse(d) },
		"Matrix3x3": func(d matTypes.Matrix) error { return Matrix3x3{{2, 1, 0}, {1, 3, 1}, {0, 2, 4}}.Inverse(d) },
		"Matrix4x4": func(d matTypes.Matrix) error {
			return Matrix4x4{{4, 1, 0, 0}, {1, 3, 1, 0}, {0, 2, 2, 1}, {0, 0, 1, 5}}.Inverse(d)
		},
	}
	for tn, inv := range fixed {
		for name, dst := range dsts {
			t.Run(fmt.Sprintf("%s into %s", tn, name), func(t *testing.T) {
				if err := call(func() error { return inv(dst) }); !errors.Is(err, wantFor(name)) {
					t.Errorf("got %v, want %v", err, wantFor(name))
				}
			})
		}
	}
}

// No fixed-size type holds a matrix of order 5: a fixed dst is a size mismatch, a slice dst receives it.
func TestMatrixInverseOfOrderFive(t *testing.T) {
	m := New(5, 5)
	for i := range m {
		m[i][i] = float32(i + 1)
	}
	for _, dst := range []matTypes.Matrix{&Matrix2x2{}, &Matrix3x3{}, &Matrix4x4{}, &Matrix3x4{}, &Matrix4x3{}} {
		if err := call(func() error { return m.Inverse(dst) }); !errors.Is(err, ErrSizeMismatch) {
			t.Errorf("into %T: %v, want ErrSizeMismatch", dst, err)
		}
	}
	got := New(5, 5)
	if err := m.Inverse(got); err != nil {
		t.Fatal(err)
	}
	for i := range got {
		if want := 1 / float32(i+1); got[i][i] != want {
			t.Errorf("[%d][%d] = %v, want %v", i, i, got[i][i], want)
		}
	}
}
