package dsp

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// A rectangular window multiplies by 1: applying it must leave the signal as it was.
func TestApplyWindowVectorRectangularKeepsTheSignal(t *testing.T) {
	for _, n := range []int{1, 2, 7, 16} {
		signal := make(vec.Vector, n)
		for i := range signal {
			signal[i] = float32(i)*0.5 - 1.25
		}
		want := append(vec.Vector(nil), signal...)
		ApplyWindowVector(signal, WindowParams{Type: Rectangular})
		for i := range signal {
			if signal[i] != want[i] {
				t.Errorf("n=%d: sample %d = %v after Rectangular, want %v", n, i, signal[i], want[i])
			}
		}
	}
}

func TestApplyWindowMatrixRectangularKeepsTheSignal(t *testing.T) {
	m := mat.New(3, 4)
	want := make([][]float32, 3)
	for i := 0; i < 3; i++ {
		want[i] = make([]float32, 4)
		for j := 0; j < 4; j++ {
			v := float32(i*4+j) - 5.5
			m[i][j] = v
			want[i][j] = v
		}
	}
	ApplyWindowMatrix(m, WindowParams{Type: Rectangular})
	for i := range want {
		for j := range want[i] {
			if m[i][j] != want[i][j] {
				t.Errorf("m[%d][%d] = %v after Rectangular, want %v", i, j, m[i][j], want[i][j])
			}
		}
	}
}

// Creating a rectangular window still gives all ones.
func TestCreateWindowVectorRectangularIsOnes(t *testing.T) {
	w := CreateWindowVector(9, WindowParams{Type: Rectangular}, nil)
	for i, v := range w.(vec.Vector) {
		if v != 1 {
			t.Errorf("window[%d] = %v, want 1", i, v)
		}
	}
}
