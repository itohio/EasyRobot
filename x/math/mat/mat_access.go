// Rows, columns, diagonals, submatrices and cloning.

package mat

import (
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Row returns row as a vector that shares the matrix's storage, so writes show through. It panics if row is out of range.
func (m Matrix) Row(row int) vecTypes.Vector {
	return vec.Vector(m[row][:])
}

// Col copies column col into v, one element per matrix row, and returns v's view. v must be a vec.Vector with at least Rows() elements, else it panics.
func (m Matrix) Col(col int, v vecTypes.Vector) vecTypes.Vector {
	dst := v.View().(vec.Vector)
	for i, row := range m {
		dst[i] = row[col]
	}
	return dst
}

// SetRow copies v into row, up to the shorter of the two lengths, and returns the receiver. v must be a vec.Vector; it panics if row is out of range.
func (m Matrix) SetRow(row int, v vecTypes.Vector) matTypes.Matrix {
	src := v.View().(vec.Vector)
	copy(m[row][:], src)
	return m
}

// SetCol writes v[i] into m[i][col] for every element of v and returns the receiver. v must be a vec.Vector; it panics if v is longer than Rows() or col is out of range.
func (m Matrix) SetCol(col int, v vecTypes.Vector) matTypes.Matrix {
	src := v.View().(vec.Vector)
	for i, val := range src {
		m[i][col] = val
	}
	return m
}

// SetColFromRow writes v[i] into m[rowStart+i][col], silently dropping elements that fall past the last row, and returns the receiver. v must be a vec.Vector; it panics if col is out of range.
func (m Matrix) SetColFromRow(col int, rowStart int, v vecTypes.Vector) matTypes.Matrix {
	src := v.View().(vec.Vector)
	for i, val := range src {
		if rowStart+i < len(m) {
			m[rowStart+i][col] = val
		}
	}
	return m
}

// GetCol copies column col into dst, stopping at the shorter of Rows() and len(dst), and returns dst's view. dst must be a vec.Vector; it panics if col is out of range.
func (m Matrix) GetCol(col int, dst vecTypes.Vector) vecTypes.Vector {
	out := dst.View().(vec.Vector)
	for i := range m {
		if i < len(out) {
			out[i] = m[i][col]
		}
	}
	return out
}

// Diagonal copies m[i][i] for every row into dst and returns dst's view. dst must be a vec.Vector with at least Rows() elements, else it panics.
func (m Matrix) Diagonal(dst vecTypes.Vector) vecTypes.Vector {
	out := dst.View().(vec.Vector)
	for i, row := range m {
		out[i] = row[i]
	}
	return out
}

// SetDiagonal writes v[i] into m[i][i] for every element of v, leaving other elements unchanged, and returns the receiver. v must be a vec.Vector no longer than the matrix is tall and wide, else it panics.
func (m Matrix) SetDiagonal(v vecTypes.Vector) matTypes.Matrix {
	src := v.View().(vec.Vector)
	for i, val := range src {
		m[i][i] = val
	}
	return m
}

// FromDiagonal creates a square diagonal matrix from diagonal values.
// Size is determined by the number of values provided.
// Returns a matrix with zeros everywhere except the diagonal.
func FromDiagonal(diagonal ...float32) Matrix {
	if len(diagonal) == 0 {
		return nil
	}
	size := len(diagonal)
	m := New(size, size)
	for i := range diagonal {
		m[i][i] = diagonal[i]
	}
	return m
}

// FromVector creates a square diagonal matrix from a vector.
// The vector elements become the diagonal elements of the matrix.
// Returns a matrix with zeros everywhere except the diagonal.
func FromVector(v vecTypes.Vector) Matrix {
	vecSrc := v.View().(vec.Vector)
	if len(vecSrc) == 0 {
		return nil
	}
	size := len(vecSrc)
	m := New(size, size)
	for i := range vecSrc {
		m[i][i] = vecSrc[i]
	}
	return m
}

// Submatrix copies the block of the receiver starting at (row, col) into m1, sized by m1's rows and first-row length, and returns m1's view. It panics if the block exceeds the receiver or m1 has no rows.
func (m Matrix) Submatrix(row, col int, m1 matTypes.Matrix) matTypes.Matrix {
	dst := m1.View().(Matrix)
	cols := len(dst[0])
	for i := range dst {
		copy(dst[i], m[row+i][col:cols+col])
	}
	return dst
}

// SetSubmatrix copies m1 into the receiver with m1's top-left at (row, col) and returns the receiver. It panics if m1 does not fit.
func (m Matrix) SetSubmatrix(row, col int, m1 matTypes.Matrix) matTypes.Matrix {
	src := m1.View().(Matrix)
	for i := range m[row : row+len(src)] {
		copy(m[row+i][col:col+len(src[i])], src[i])
	}
	return m
}

// SetSubmatrixRaw copies the row-major values m1 as a rows1 x cols1 block with top-left at (row, col) and returns the receiver. It panics if the block does not fit or m1 has fewer than rows1*cols1 values.
func (m Matrix) SetSubmatrixRaw(row, col, rows1, cols1 int, m1 ...float32) matTypes.Matrix {
	for i := 0; i < rows1; i++ {
		copy(m[row+i][col:col+cols1], m1[i*cols1:i*cols1+cols1])
	}
	return m
}

// Clone returns a new contiguous matrix with the same values, using the first row's length for all rows. It returns nil for an empty matrix.
func (m Matrix) Clone() matTypes.Matrix {
	if len(m) == 0 {
		return nil
	}
	m1 := New(len(m), len(m[0]))
	for i, row := range m {
		copy(m1[i], row)
	}
	return m1
}
