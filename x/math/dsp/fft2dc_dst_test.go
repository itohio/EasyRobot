package dsp

import (
	"fmt"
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
				if recover() == nil {
					t.Errorf("%s with a 4x4 transform for a 6x6 result did not panic", name)
				}
			}()
			call()
		}()
	}
}
