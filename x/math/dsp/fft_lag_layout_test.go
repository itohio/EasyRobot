package dsp

import (
	"fmt"
	"testing"

	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// The full lag layout of Correlate: n1+n2-1 values, lag -(n2-1) first, zero lag at index n2-1, lag n1-1 last, like
// numpy.correlate(a, v, "full"). The values below are numpy's.

func TestFFT1D_CorrelateFullLayoutKnownSequences(t *testing.T) {
	signal := vec.NewFrom(1, 3, -2, 4)
	reference := vec.NewFrom(2, -1, 3)
	dst := vec.New(6) // smaller than the 8-point transform: the lags before zero must not be lost to it

	fft := NewFFT1D(6)
	fft.Correlate(dst, signal, reference)
	assertCloseVector(t, dst, []float32{3, 8, -7, 20, -8, 8}, 1e-4)

	fft.Convolve(dst, signal, reference)
	assertCloseVector(t, dst, []float32{2, 5, -4, 19, -10, 12}, 1e-4)
}

func TestFFT1D_CorrelateZeroLagIsAtTheSecondLengthMinusOne(t *testing.T) {
	// A signal that is the reference delayed by d samples (the whole reference inside the signal) peaks at lag d.
	for _, c := range [][3]int{{8, 4, 0}, {8, 4, 3}, {8, 4, 4}, {9, 5, 2}, {6, 6, 0}} {
		n1, n2, delay := c[0], c[1], c[2]
		t.Run(fmt.Sprintf("n1=%d_n2=%d_delay=%d", n1, n2, delay), func(t *testing.T) {
			reference := vec.New(n2)
			for i := range reference {
				reference[i] = float32(i + 1)
			}
			signal := vec.New(n1)
			for i := 0; i < n2 && i+delay < n1; i++ {
				signal[i+delay] = reference[i]
			}
			dst := vec.New(n1 + n2 - 1)
			fft := NewFFT1D(n1 + n2 - 1)
			fft.Correlate(dst, signal, reference)

			peak := 0
			for i := range dst {
				if dst[i] > dst[peak] {
					peak = i
				}
			}
			if want := n2 - 1 + delay; peak != want {
				t.Fatalf("peak at index %d, want %d (zero lag at %d): %v", peak, want, n2-1, dst)
			}
		})
	}
}

func TestFFT1DC_CorrelateFullLayoutKnownSequences(t *testing.T) {
	signal := newComplexTensor([]complex64{1 + 2i, 3 - 1i, -2 + 0.5i, 4i})
	reference := newComplexTensor([]complex64{2 - 1i, -1 + 1i, 3})
	dst := tensor.New(types.C64, shape.NewShape(6))

	fft := NewFFT1DC(6)
	fft.Correlate(dst, signal, reference)
	assertComplexSliceClose(t, types.GetTensorData[[]complex64](dst),
		[]complex64{3 + 6i, 10 - 6i, -10 + 4.5i, 9.5 + 14.5i, -0.5 - 5i, -4 + 8i}, 1e-4)
}

func TestFFT2D_CorrelateZeroLagIsAtTheSecondShapeMinusOne(t *testing.T) {
	for _, c := range [][6]int{{4, 4, 2, 3, 1, 1}, {5, 6, 3, 2, 0, 0}, {5, 6, 3, 2, 2, 4}, {3, 3, 3, 3, 0, 0}} {
		r1, c1, r2, c2, dr, dc := c[0], c[1], c[2], c[3], c[4], c[5]
		t.Run(fmt.Sprintf("%dx%d_%dx%d_shift_%d,%d", r1, c1, r2, c2, dr, dc), func(t *testing.T) {
			rows, cols := r1+r2-1, c1+c2-1
			ref := make([]float32, r2*c2)
			for i := range ref {
				ref[i] = float32(i + 1)
			}
			sig := make([]float32, r1*c1)
			for i := 0; i < r2; i++ {
				for j := 0; j < c2; j++ {
					if i+dr < r1 && j+dc < c1 {
						sig[(i+dr)*c1+j+dc] = ref[i*c2+j]
					}
				}
			}
			dst := mat.New(rows, cols)
			f := NewFFT2D(rows, cols)
			f.Correlate(dst, mat.New(r1, c1, sig...), mat.New(r2, c2, ref...))

			pr, pc := 0, 0
			for i := range dst {
				for j := range dst[i] {
					if dst[i][j] > dst[pr][pc] {
						pr, pc = i, j
					}
				}
			}
			if pr != r2-1+dr || pc != c2-1+dc {
				t.Fatalf("peak at [%d,%d], want [%d,%d] (zero lag at [%d,%d])", pr, pc, r2-1+dr, c2-1+dc, r2-1, c2-1)
			}
		})
	}
}

func TestFFT2DC_CorrelateZeroLagIsAtTheSecondShapeMinusOne(t *testing.T) {
	for _, c := range [][6]int{{4, 4, 2, 3, 1, 1}, {5, 6, 3, 2, 0, 0}, {5, 6, 3, 2, 2, 4}} {
		r1, c1, r2, c2, dr, dc := c[0], c[1], c[2], c[3], c[4], c[5]
		t.Run(fmt.Sprintf("%dx%d_%dx%d_shift_%d,%d", r1, c1, r2, c2, dr, dc), func(t *testing.T) {
			rows, cols := r1+r2-1, c1+c2-1
			f := NewFFT2DC(rows, cols)
			ref := tensor.New(types.C64, shape.NewShape(r2, c2))
			rd := types.GetTensorData[[]complex64](ref)
			for i := range rd {
				rd[i] = complex(float32(i+1), float32(2*i-1))
			}
			sig := tensor.New(types.C64, shape.NewShape(r1, c1))
			sd := types.GetTensorData[[]complex64](sig)
			for i := 0; i < r2; i++ {
				for j := 0; j < c2; j++ {
					if i+dr < r1 && j+dc < c1 {
						sd[(i+dr)*c1+j+dc] = rd[i*c2+j]
					}
				}
			}
			dst := tensor.New(types.C64, shape.NewShape(f.rows, f.cols))
			f.Correlate(dst, sig, ref)

			got := types.GetTensorData[[]complex64](dst)
			pr, pc, best := 0, 0, float32(-1)
			for i := 0; i < rows; i++ {
				for j := 0; j < cols; j++ {
					if v := real(got[i*f.cols+j]); v > best {
						pr, pc, best = i, j, v
					}
				}
			}
			if pr != r2-1+dr || pc != c2-1+dc {
				t.Fatalf("peak at [%d,%d], want [%d,%d] (zero lag at [%d,%d])", pr, pc, r2-1+dr, c2-1+dc, r2-1, c2-1)
			}
		})
	}
}
