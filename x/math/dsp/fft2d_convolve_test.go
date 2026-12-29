package dsp

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/mat"
)

// randomMatrixData returns rows*cols values in [-1, 1) from a fixed seed.
func randomMatrixData(seed int64, rows, cols int) []float32 {
	r := rand.New(rand.NewSource(seed))
	d := make([]float32, rows*cols)
	for i := range d {
		d[i] = r.Float32()*2 - 1
	}
	return d
}

// convolve2DRef is the textbook full 2D convolution y[i,j] = sum_{k,l} a[k,l] b[i-k,j-l] in float64,
// (r1+r2-1) x (c1+c2-1), row-major.
func convolve2DRef(a []float32, r1, c1 int, b []float32, r2, c2 int) []float64 {
	cols := c1 + c2 - 1
	out := make([]float64, (r1+r2-1)*cols)
	for k := 0; k < r1; k++ {
		for l := 0; l < c1; l++ {
			for m := 0; m < r2; m++ {
				for n := 0; n < c2; n++ {
					out[(k+m)*cols+l+n] += float64(a[k*c1+l]) * float64(b[m*c2+n])
				}
			}
		}
	}
	return out
}

var fft2dShapes = [][4]int{{1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 2, 2}, {4, 4, 3, 3}, {3, 5, 2, 3}, {5, 3, 3, 2}, {2, 6, 4, 1}, {1, 7, 1, 3}}

// TestFFT2D_ConvolveMatchesDirect compares FFT2D.Convolve with the textbook sum, for sizes whose
// full result is not a power of two (so the transform pads) and for a dst of exactly the result's size.
func TestFFT2D_ConvolveMatchesDirect(t *testing.T) {
	defer deadline(t)()
	for _, s := range fft2dShapes {
		r1, c1, r2, c2 := s[0], s[1], s[2], s[3]
		t.Run(fmt.Sprintf("%dx%d_%dx%d", r1, c1, r2, c2), func(t *testing.T) {
			a := randomMatrixData(1, r1, c1)
			b := randomMatrixData(2, r2, c2)
			want := convolve2DRef(a, r1, c1, b, r2, c2)
			rows, cols := r1+r2-1, c1+c2-1

			f := NewFFT2D(rows, cols)
			dst := mat.New(rows, cols)
			f.Convolve(dst, mat.New(r1, c1, a...), mat.New(r2, c2, b...))
			for i := 0; i < rows; i++ {
				for j := 0; j < cols; j++ {
					if d := math.Abs(float64(dst[i][j]) - want[i*cols+j]); d > 1e-4 {
						t.Fatalf("y[%d,%d] = %v, want %v (diff %g)", i, j, dst[i][j], want[i*cols+j], d)
					}
				}
			}
		})
	}
}

// TestFFT2D_CorrelateLags checks FFT2D.Correlate against the sum its 1D counterpart FFT1D.Correlate uses,
// R[k,l] = sum_{m,n} a[m+k, n+l] * b[m,n], for every lag k from -(r2-1) to r1-1 and l from -(c2-1) to c1-1, stored at
// dst[k+r2-1][l+c2-1] (zero lag at dst[r2-1][c2-1]).
func TestFFT2D_CorrelateLags(t *testing.T) {
	defer deadline(t)()
	for _, s := range fft2dShapes {
		r1, c1, r2, c2 := s[0], s[1], s[2], s[3]
		t.Run(fmt.Sprintf("%dx%d_%dx%d", r1, c1, r2, c2), func(t *testing.T) {
			a := randomMatrixData(3, r1, c1)
			b := randomMatrixData(4, r2, c2)
			rows, cols := r1+r2-1, c1+c2-1

			f := NewFFT2D(rows, cols)
			dst := mat.New(rows, cols)
			f.Correlate(dst, mat.New(r1, c1, a...), mat.New(r2, c2, b...))
			for k := -(r2 - 1); k < r1; k++ {
				for l := -(c2 - 1); l < c1; l++ {
					want := 0.0
					for m := 0; m < r2; m++ {
						for n := 0; n < c2; n++ {
							if m+k >= 0 && m+k < r1 && n+l >= 0 && n+l < c1 {
								want += float64(a[(m+k)*c1+n+l]) * float64(b[m*c2+n])
							}
						}
					}
					if d := math.Abs(float64(dst[k+r2-1][l+c2-1]) - want); d > 1e-4 {
						t.Fatalf("R[%d,%d] = %v, want %v (diff %g)", k, l, dst[k+r2-1][l+c2-1], want, d)
					}
				}
			}
		})
	}
}

// TestFFT2D_ConvolveIntoLargerDst: a dst larger than the result is allowed; the result must be in its
// top-left rows x cols block and everything outside the block must be zero.
func TestFFT2D_ConvolveIntoLargerDst(t *testing.T) {
	defer deadline(t)()
	for _, s := range fft2dShapes {
		r1, c1, r2, c2 := s[0], s[1], s[2], s[3]
		t.Run(fmt.Sprintf("%dx%d_%dx%d", r1, c1, r2, c2), func(t *testing.T) {
			a := randomMatrixData(5, r1, c1)
			b := randomMatrixData(6, r2, c2)
			want := convolve2DRef(a, r1, c1, b, r2, c2)
			rows, cols := r1+r2-1, c1+c2-1

			f := NewFFT2D(rows, cols)
			dst := mat.New(f.rows+1, f.cols+2)
			for i := range dst {
				for j := range dst[i] {
					dst[i][j] = 7 // stale data the call must overwrite
				}
			}
			f.Convolve(dst, mat.New(r1, c1, a...), mat.New(r2, c2, b...))
			for i := range dst {
				for j := range dst[i] {
					w := 0.0
					if i < rows && j < cols {
						w = want[i*cols+j]
					}
					if d := math.Abs(float64(dst[i][j]) - w); d > 1e-4 {
						t.Fatalf("dst[%d][%d] = %v, want %v (diff %g)", i, j, dst[i][j], w, d)
					}
				}
			}
		})
	}
}
