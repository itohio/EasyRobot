package types

import (
	vec "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Shaped is the size of a matrix. A function that only checks dimensions takes this and accepts any Matrix.
type Shaped interface {
	// Rows returns the number of rows.
	Rows() int
	// Cols returns the number of columns.
	Cols() int
}

// RowReader is a Shaped matrix that gives its rows out one by one, as a writer of matrices reads them.
type RowReader interface {
	Shaped
	// Row returns row row as a vector; see Core.Row.
	Row(row int) vec.Vector
}

var (
	_ Shaped    = Matrix(nil)
	_ RowReader = Matrix(nil)
)
