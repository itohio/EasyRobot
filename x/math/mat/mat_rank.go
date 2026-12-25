// Matrix rank: Rank and its dense and small-matrix helpers.

package mat

import (
	"github.com/chewxy/math32"
)

// Rank returns the rank by Gaussian elimination with partial pivoting on a copy; pivots with absolute value <= 1e-6 count as zero. The receiver is not modified, and an empty matrix has rank 0.
func (m Matrix) Rank() int {
	rows := len(m)
	if rows == 0 {
		return 0
	}
	cols := len(m[0])
	if cols == 0 {
		return 0
	}

	if rows <= maxRankSmall && cols <= maxRankSmall {
		return rankSmall(rows, cols, func(i, j int) float32 { return m[i][j] })
	}

	data := make([]float32, rows*cols)
	for i := 0; i < rows; i++ {
		copy(data[i*cols:(i+1)*cols], m[i][:cols])
	}
	return rankFromDense(data, rows, cols)
}

const (
	rankEpsilon  = 1e-6
	maxRankSmall = 4
)

func rankFromDense(data []float32, rows, cols int) int {
	rank := 0
	row := 0
	for col := 0; col < cols && row < rows; col++ {
		pivot := row
		maxVal := float32(0)
		for i := row; i < rows; i++ {
			v := math32.Abs(data[i*cols+col])
			if v > maxVal {
				maxVal = v
				pivot = i
			}
		}

		if maxVal <= rankEpsilon {
			continue
		}

		if pivot != row {
			for j := col; j < cols; j++ {
				pi := pivot*cols + j
				ri := row*cols + j
				data[pi], data[ri] = data[ri], data[pi]
			}
		}

		pivotVal := data[row*cols+col]
		invPivot := 1 / pivotVal
		for j := col; j < cols; j++ {
			idx := row*cols + j
			data[idx] *= invPivot
		}

		for i := 0; i < rows; i++ {
			if i == row {
				continue
			}
			factor := data[i*cols+col]
			if math32.Abs(factor) <= rankEpsilon {
				continue
			}
			for j := col; j < cols; j++ {
				idx := i*cols + j
				data[idx] -= factor * data[row*cols+j]
			}
		}

		rank++
		row++
	}

	return rank
}

func rankSmall(rows, cols int, fetch func(int, int) float32) int {
	var buffer [maxRankSmall * maxRankSmall]float32
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			buffer[i*cols+j] = fetch(i, j)
		}
	}
	return rankFromDense(buffer[:rows*cols], rows, cols)
}
