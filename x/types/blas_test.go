package types

import (
	"testing"
)

func TestCopy(t *testing.T) {
	tests := []struct {
		name string
		x    []float32
		n    int
		want []float32
	}{
		{
			name: "contiguous",
			x:    []float32{1, 2, 3, 4},
			n:    4,
			want: []float32{1, 2, 3, 4},
		},
		{
			name: "partial",
			x:    []float32{1, 2, 3, 4, 5},
			n:    3,
			want: []float32{1, 2, 3},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			y := make([]float32, len(tt.want))
			Copy(y, tt.x, tt.n)
			for i := 0; i < tt.n; i++ {
				if y[i] != tt.want[i] {
					t.Errorf("Copy() y[%d] = %v, want %v", i, y[i], tt.want[i])
				}
			}
		})
	}
}

func TestCopyStrided(t *testing.T) {
	tests := []struct {
		name    string
		x       []float32
		strideY int
		strideX int
		n       int
		want    []float32
	}{
		{
			name:    "contiguous",
			x:       []float32{1, 2, 3, 4},
			strideY: 1,
			strideX: 1,
			n:       4,
			want:    []float32{1, 2, 3, 4},
		},
		{
			name:    "strided",
			x:       []float32{1, 0, 2, 0, 3, 0, 4},
			strideY: 1,
			strideX: 2,
			n:       4,
			want:    []float32{1, 2, 3, 4},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			y := make([]float32, len(tt.want))
			CopyStrided(y, tt.x, tt.strideY, tt.strideX, tt.n)
			for i := 0; i < tt.n; i++ {
				if y[i] != tt.want[i] {
					t.Errorf("CopyStrided() y[%d] = %v, want %v", i, y[i], tt.want[i])
				}
			}
		})
	}
}
