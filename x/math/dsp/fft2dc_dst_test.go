package dsp

import (
	"fmt"
	"math"
	"math/cmplx"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Convolve and Correlate leave every element of dst outside the top-left result block zero, whatever dst held before
// (the transform is padded, so dst has more rows and columns than the result).
func TestFFT2DC_ConvolveCorrelateClearDstOutsideTheResult(t *testing.T) {
	defer deadline(t)()
	for _, s := range fft2dShapes {
		r1, c1, r2, c2 := s[0], s[1], s[2], s[3]
		rows, cols := r1+r2-1, c1+c2-1
		for _, op := range []string{"Convolve", "Correlate"} {
			t.Run(fmt.Sprintf("%s_%dx%d_%dx%d", op, r1, c1, r2, c2), func(t *testing.T) {
				a, b := randomComplexMatrix(5, r1, c1), randomComplexMatrix(6, r2, c2)
				f := NewFFT2DC(rows, cols)
				dst := tensor.New(types.C64, shape.NewShape(f.rows, f.cols))
				d := types.GetTensorData[[]complex64](dst)
				for i := range d {
					d[i] = complex(9, 9)
				}
				if op == "Convolve" {
					f.Convolve(dst, a, b)
				} else {
					f.Correlate(dst, a, b)
				}
				for i := 0; i < f.rows; i++ {
					for j := 0; j < f.cols; j++ {
						if (i >= rows || j >= cols) && d[i*f.cols+j] != 0 {
							t.Fatalf("dst[%d,%d] = %v outside the %dx%d result block, want 0", i, j, d[i*f.cols+j], rows, cols)
						}
					}
				}
			})
		}
	}
}

// A transform smaller than the result would wrap the result around: Convolve and Correlate refuse it.
func TestFFT2DC_ConvolveCorrelatePanicWhenTheTransformIsTooSmall(t *testing.T) {
	defer deadline(t)()
	a, b := randomComplexMatrix(1, 4, 4), randomComplexMatrix(2, 3, 3) // result 6x6, needs an 8x8 transform
	f := NewFFT2DC(4, 4)
	dst := tensor.New(types.C64, shape.NewShape(8, 8))
	for name, call := range map[string]func(){
		"Convolve":  func() { f.Convolve(dst, a, b) },
		"Correlate": func() { f.Correlate(dst, a, b) },
	} {
		func() {
			defer func() {
				msg, _ := recover().(string)
				if msg == "" {
					t.Errorf("%s with a 4x4 transform for a 6x6 result did not panic with a message", name)
				} else if !strings.Contains(msg, "4x4") || !strings.Contains(msg, "6x6") || !strings.Contains(msg, "NewFFT2DC(6, 6)") {
					t.Errorf("%s panic %q does not name the transform and the size the result needs", name, msg)
				}
			}()
			call()
		}()
	}
}

// A transform larger than the result is allowed: the operands are zero-padded to it and the result is the same as with
// the smallest one, checked against the textbook sums.
func TestFFT2DC_ConvolveCorrelateWithALargerTransformThanTheResult(t *testing.T) {
	defer deadline(t)()
	for _, s := range [][6]int{{3, 3, 3, 3, 16, 16}, {2, 5, 3, 2, 8, 32}, {1, 4, 1, 3, 4, 16}, {4, 1, 3, 1, 16, 4}} {
		r1, c1, r2, c2, fr, fc := s[0], s[1], s[2], s[3], s[4], s[5]
		t.Run(fmt.Sprintf("%dx%d_%dx%d_in_%dx%d", r1, c1, r2, c2, fr, fc), func(t *testing.T) {
			a, b := randomComplexMatrix(7, r1, c1), randomComplexMatrix(8, r2, c2)
			ad, bd := types.GetTensorData[[]complex64](a), types.GetTensorData[[]complex64](b)
			rows, cols := r1+r2-1, c1+c2-1
			f := NewFFT2DC(fr, fc)
			if f.rows != fr || f.cols != fc {
				t.Fatalf("setup: transform is %dx%d, want %dx%d", f.rows, f.cols, fr, fc)
			}
			dst := tensor.New(types.C64, shape.NewShape(f.rows, f.cols))
			got := types.GetTensorData[[]complex64](dst)

			f.Convolve(dst, a, b)
			want := make([]complex128, rows*cols)
			for k := 0; k < r1; k++ {
				for l := 0; l < c1; l++ {
					for m := 0; m < r2; m++ {
						for n := 0; n < c2; n++ {
							want[(k+m)*cols+l+n] += complex128(ad[k*c1+l]) * complex128(bd[m*c2+n])
						}
					}
				}
			}
			for i := 0; i < f.rows; i++ {
				for j := 0; j < f.cols; j++ {
					w := complex128(0)
					if i < rows && j < cols {
						w = want[i*cols+j]
					}
					if d := cmplx.Abs(complex128(got[i*f.cols+j]) - w); d > 1e-4 || math.IsNaN(d) {
						t.Fatalf("Convolve y[%d,%d] = %v, want %v", i, j, got[i*f.cols+j], w)
					}
				}
			}

			f.Correlate(dst, a, b)
			for k := -(r2 - 1); k < r1; k++ {
				for l := -(c2 - 1); l < c1; l++ {
					var w complex128
					for m := 0; m < r2; m++ {
						for n := 0; n < c2; n++ {
							if m+k >= 0 && m+k < r1 && n+l >= 0 && n+l < c1 {
								w += complex128(ad[(m+k)*c1+n+l]) * cmplx.Conj(complex128(bd[m*c2+n]))
							}
						}
					}
					at := (k+r2-1)*f.cols + l + c2 - 1
					if d := cmplx.Abs(complex128(got[at]) - w); d > 1e-4 || math.IsNaN(d) {
						t.Fatalf("Correlate R[%d,%d] = %v, want %v", k, l, got[at], w)
					}
				}
			}
		})
	}
}
