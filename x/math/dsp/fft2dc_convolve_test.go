package dsp

import (
	"fmt"
	"math"
	"math/cmplx"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

func randomComplexMatrix(seed int64, rows, cols int) types.Tensor {
	r := rand.New(rand.NewSource(seed))
	t := tensor.New(types.C64, shape.NewShape(rows, cols))
	d := types.GetTensorData[[]complex64](t)
	for i := range d {
		d[i] = complex(r.Float32()*2-1, r.Float32()*2-1)
	}
	return t
}

// TestFFT2DC_ConvolveMatchesDirect compares FFT2DC.Convolve with the textbook full 2D convolution in complex128.
func TestFFT2DC_ConvolveMatchesDirect(t *testing.T) {
	defer deadline(t)()
	for _, s := range fft2dShapes {
		r1, c1, r2, c2 := s[0], s[1], s[2], s[3]
		t.Run(fmt.Sprintf("%dx%d_%dx%d", r1, c1, r2, c2), func(t *testing.T) {
			a, b := randomComplexMatrix(1, r1, c1), randomComplexMatrix(2, r2, c2)
			ad, bd := types.GetTensorData[[]complex64](a), types.GetTensorData[[]complex64](b)
			rows, cols := r1+r2-1, c1+c2-1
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

			f := NewFFT2DC(rows, cols)
			dst := tensor.New(types.C64, shape.NewShape(f.rows, f.cols))
			f.Convolve(dst, a, b)
			got := types.GetTensorData[[]complex64](dst)
			for i := 0; i < rows; i++ {
				for j := 0; j < cols; j++ {
					if d := cmplx.Abs(complex128(got[i*f.cols+j]) - want[i*cols+j]); d > 1e-4 || math.IsNaN(d) {
						t.Fatalf("y[%d,%d] = %v, want %v (diff %g)", i, j, got[i*f.cols+j], want[i*cols+j], d)
					}
				}
			}
		})
	}
}

// TestFFT2DC_CorrelateLags checks every lag of FFT2DC.Correlate, R[k,l] = sum a[m+k,n+l]*conj(b[m,n]) for k from -(r2-1) to
// r1-1 and l from -(c2-1) to c1-1, the convention of FFT1DC.Correlate, stored at dst[k+r2-1][l+c2-1].
func TestFFT2DC_CorrelateLags(t *testing.T) {
	defer deadline(t)()
	for _, s := range fft2dShapes {
		r1, c1, r2, c2 := s[0], s[1], s[2], s[3]
		t.Run(fmt.Sprintf("%dx%d_%dx%d", r1, c1, r2, c2), func(t *testing.T) {
			a, b := randomComplexMatrix(3, r1, c1), randomComplexMatrix(4, r2, c2)
			ad, bd := types.GetTensorData[[]complex64](a), types.GetTensorData[[]complex64](b)
			rows, cols := r1+r2-1, c1+c2-1

			f := NewFFT2DC(rows, cols)
			dst := tensor.New(types.C64, shape.NewShape(f.rows, f.cols))
			f.Correlate(dst, a, b)
			got := types.GetTensorData[[]complex64](dst)
			for k := -(r2 - 1); k < r1; k++ {
				for l := -(c2 - 1); l < c1; l++ {
					var want complex128
					for m := 0; m < r2; m++ {
						for n := 0; n < c2; n++ {
							if m+k >= 0 && m+k < r1 && n+l >= 0 && n+l < c1 {
								want += complex128(ad[(m+k)*c1+n+l]) * cmplx.Conj(complex128(bd[m*c2+n]))
							}
						}
					}
					at := (k+r2-1)*f.cols + l + c2 - 1
					if d := cmplx.Abs(complex128(got[at]) - want); d > 1e-4 || math.IsNaN(d) {
						t.Fatalf("R[%d,%d] = %v, want %v (diff %g)", k, l, got[at], want, d)
					}
				}
			}
		})
	}
}
