// Determinant, LU decomposition and quaternion extraction.

package mat

import (
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Det returns the determinant, by elimination; a zero pivot is exchanged with a row below it, and a matrix whose column
// is zero from the pivot down has determinant 0. It is only valid for a square matrix.
// Undefined behavior for non square matrices
func (m Matrix) Det() float32 {
	tmp := m.Clone().(Matrix)

	var ratio float32
	var det float32 = 1
	size := len(tmp)

	for i := 0; i < size; i++ {
		if tmp[i][i] == 0 {
			// A zero pivot: exchange with a row below that has a non-zero in this column (the determinant changes sign), or the
			// column is zero from here down and the matrix is singular. A non-zero pivot is used as it is, as before.
			p := i + 1
			for p < size && tmp[p][i] == 0 {
				p++
			}
			if p == size {
				return 0
			}
			tmp[i], tmp[p] = tmp[p], tmp[i]
			det = -det
		}
		row := tmp[i][:]
		for j := i + 1; j < size; j++ {
			tmpj := tmp[j][:]
			ratio = tmpj[i] / row[i]
			fp32.Axpy(tmpj, row, 1, 1, size, -ratio)
		}
	}

	for i := range tmp {
		det *= tmp[i][i]
	}

	return det
}

// LU decomposition into two triangular matrices
// NOTE: Assume, that l&u matrices are set to zero
// Matrix must be square and M, L and U matrix sizes must be equal
func (m Matrix) LU(L, U matTypes.Matrix) {
	LMat := L.View().(Matrix)
	UMat := U.View().(Matrix)
	size := len(m)

	mFlat := m.Flat()
	LFlat := LMat.Flat()
	UFlat := UMat.Flat()
	ldA := len(m[0])
	ldL := len(LMat[0])
	ldU := len(UMat[0])

	ipiv := make([]int, size)
	if err := fp32.Getrf(mFlat, LFlat, UFlat, ipiv, ldA, ldL, ldU, size, size); err != nil {
		for i := 0; i < size; i++ {
			for k := i; k < size; k++ {
				var sum float32
				for j := 0; j < i; j++ {
					sum += LMat[i][j] * UMat[j][k]
				}
				UMat[i][k] = m[i][k] - sum
			}
			for k := i; k < size; k++ {
				if i == k {
					LMat[i][i] = 1
				} else {
					var sum float32
					for j := 0; j < i; j++ {
						sum += LMat[k][j] * UMat[j][i]
					}
					if UMat[i][i] != 0 {
						LMat[k][i] = (m[k][i] - sum) / UMat[i][i]
					} else {
						LMat[k][i] = 0
					}
				}
			}
		}
	}
}

// Quaternion returns the unit quaternion (x, y, z, w) of the rotation in the upper-left 3x3 block, with Matrix3x3.Quaternion's convention
// (Hamilton, active: it inverts Orientation of the fixed matrices). The block is taken to be a rotation; it is not checked or
// orthonormalised. The matrix must be at least 3x3.
func (m Matrix) Quaternion() vecTypes.Quaternion {
	return Matrix3x3{
		{m[0][0], m[0][1], m[0][2]},
		{m[1][0], m[1][1], m[1][2]},
		{m[2][0], m[2][1], m[2][2]},
	}.Quaternion()
}
