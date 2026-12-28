// Decoding records into each destination: tensor, matrix, vector and slice.

package csv

import (
	"fmt"
	"reflect"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/vec"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// unmarshalToTensor unmarshals CSV to a tensor (1D or 2D).
func (u *Unmarshaller) unmarshalToTensor(dst any, records [][]string, startRow int, opts types.Options) error {
	if len(records) <= startRow {
		return types.NewError("unmarshal", "csv", "no data rows", nil)
	}

	dataRows := records[startRow:]
	numRows := len(dataRows)
	if numRows == 0 {
		return types.NewError("unmarshal", "csv", "no data rows", nil)
	}

	numCols := len(dataRows[0])
	if numCols == 0 {
		return types.NewError("unmarshal", "csv", "empty rows", nil)
	}

	// Validate all rows have same number of columns
	for i, row := range dataRows {
		if len(row) != numCols {
			return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d has %d columns, expected %d", i+startRow, len(row), numCols), nil)
		}
	}

	// Determine shape
	// If hint says tensor and single row, it's 1D
	// Otherwise, if multiple rows, it's 2D
	var shape shape.Shape
	hint := opts.Hint
	if hint == "tensor" && numRows == 1 {
		// 1D tensor: single row
		shape = tensor.NewShape(numCols)
	} else if numRows > 1 {
		// 2D tensor: rows x cols
		shape = tensor.NewShape(numRows, numCols)
	} else {
		// Default: single row is 1D
		shape = tensor.NewShape(numCols)
	}

	// Get tensor factory
	tensorFactory := opts.TensorFactory
	if tensorFactory == nil {
		tensorFactory = func(dtype tensor.DataType, shape types.Shape) tensor.Tensor {
			return tensor.New(dtype, shape)
		}
	}

	// Determine dtype (default to FP32, or use destination type)
	dtype := types.FP32
	if opts.DestinationType != 0 {
		dtype = opts.DestinationType
	}

	// Create tensor
	t := tensorFactory(dtype, shape)

	// Parse and fill data
	data := t.Data()
	if data == nil {
		return types.NewError("unmarshal", "csv", "tensor data is nil", nil)
	}

	// Parse and fill data based on shape
	if len(shape) == 1 {
		// 1D: single row
		if err := u.fillTensor1D(t, dataRows, dtype, startRow); err != nil {
			return err
		}
	} else {
		// 2D: multiple rows
		if err := u.fillTensor2D(t, dataRows, dtype, numCols, startRow); err != nil {
			return err
		}
	}

	return u.assignToDst(dst, t)
}

// unmarshalToMatrix unmarshals CSV to a matrix.
func (u *Unmarshaller) unmarshalToMatrix(dst any, records [][]string, startRow int, opts types.Options) error {
	if len(records) <= startRow {
		return types.NewError("unmarshal", "csv", "no data rows", nil)
	}

	dataRows := records[startRow:]
	numRows := len(dataRows)
	if numRows == 0 {
		return types.NewError("unmarshal", "csv", "no data rows", nil)
	}

	numCols := len(dataRows[0])
	if numCols == 0 {
		return types.NewError("unmarshal", "csv", "empty rows", nil)
	}

	// Validate all rows have same number of columns
	for i, row := range dataRows {
		if len(row) != numCols {
			return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d has %d columns, expected %d", i+startRow, len(row), numCols), nil)
		}
	}

	// Create matrix
	m := mat.New(numRows, numCols)

	// Parse and fill data
	for i, row := range dataRows {
		rowVec := m.Row(i).View().(vec.Vector)
		for j, cell := range row {
			val, err := parseFloat32(cell)
			if err != nil {
				return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d, col %d: %v", i+startRow, j, err), err)
			}
			rowVec[j] = val
		}
	}

	return u.assignToDst(dst, m)
}

// unmarshalToVector unmarshals CSV to a vector (single row or single column).
func (u *Unmarshaller) unmarshalToVector(dst any, records [][]string, startRow int, opts types.Options) error {
	if len(records) <= startRow {
		return types.NewError("unmarshal", "csv", "no data rows", nil)
	}

	// Check orientation option
	orientation := "row" // default
	if opts.Metadata != nil {
		if o, ok := opts.Metadata["orientation"]; ok {
			orientation = o
		}
	}

	if orientation == "column" {
		// Read from single column (vertical)
		dataRows := records[startRow:]
		if len(dataRows) == 0 {
			return types.NewError("unmarshal", "csv", "no data rows", nil)
		}

		// Check if single column
		if len(dataRows[0]) != 1 {
			return types.NewError("unmarshal", "csv", "vector column mode requires single column", nil)
		}

		// Validate all rows have single column
		for i, row := range dataRows {
			if len(row) != 1 {
				return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d has %d columns, expected 1", i+startRow, len(row)), nil)
			}
		}

		// Create vector
		v := vec.New(len(dataRows))

		// Parse and fill data from single column
		for i, row := range dataRows {
			val, err := parseFloat32(row[0])
			if err != nil {
				return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d: %v", i+startRow, err), err)
			}
			v[i] = val
		}

		return u.assignToDst(dst, v)
	}

	// Default: Read from single row (horizontal)
	dataRow := records[startRow]
	if len(dataRow) == 0 {
		return types.NewError("unmarshal", "csv", "empty row", nil)
	}

	// Create vector
	v := vec.New(len(dataRow))

	// Parse and fill data from single row
	for i, cell := range dataRow {
		val, err := parseFloat32(cell)
		if err != nil {
			return types.NewError("unmarshal", "csv", fmt.Sprintf("col %d: %v", i, err), err)
		}
		v[i] = val
	}

	return u.assignToDst(dst, v)
}

// unmarshalToSlice unmarshals CSV to a slice (single row or single column).
func (u *Unmarshaller) unmarshalToSlice(dst any, records [][]string, startRow int, opts types.Options) error {
	if len(records) <= startRow {
		return types.NewError("unmarshal", "csv", "no data rows", nil)
	}

	// Check orientation option
	orientation := "row" // default
	if opts.Metadata != nil {
		if o, ok := opts.Metadata["orientation"]; ok {
			orientation = o
		}
	}

	if orientation == "column" {
		// Read from single column (vertical)
		dataRows := records[startRow:]
		if len(dataRows) == 0 {
			return types.NewError("unmarshal", "csv", "no data rows", nil)
		}

		// Check if single column
		if len(dataRows[0]) != 1 {
			return types.NewError("unmarshal", "csv", "slice column mode requires single column", nil)
		}

		// Validate all rows have single column
		for i, row := range dataRows {
			if len(row) != 1 {
				return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d has %d columns, expected 1", i+startRow, len(row)), nil)
			}
		}

		dstValue := reflect.ValueOf(dst).Elem()
		dstType := dstValue.Type()

		// Verify it's actually a slice type
		if dstType.Kind() != reflect.Slice {
			return types.NewError("unmarshal", "csv", fmt.Sprintf("destination is not a slice: %s", dstType), nil)
		}

		elemType := dstType.Elem()

		// Create slice
		slice := reflect.MakeSlice(dstType, len(dataRows), len(dataRows))

		// Parse based on element type
		for i, row := range dataRows {
			val, err := u.parseValue(row[0], elemType)
			if err != nil {
				return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d: %v", i+startRow, err), err)
			}
			slice.Index(i).Set(reflect.ValueOf(val).Convert(elemType))
		}

		dstValue.Set(slice)
		return nil
	}

	// Default: Read from single row (horizontal)
	dataRow := records[startRow]
	if len(dataRow) == 0 {
		return types.NewError("unmarshal", "csv", "empty row", nil)
	}

	dstValue := reflect.ValueOf(dst).Elem()
	dstType := dstValue.Type()

	// Verify it's actually a slice type
	if dstType.Kind() != reflect.Slice {
		return types.NewError("unmarshal", "csv", fmt.Sprintf("destination is not a slice: %s", dstType), nil)
	}

	elemType := dstType.Elem()

	// Create slice
	slice := reflect.MakeSlice(dstType, len(dataRow), len(dataRow))

	// Parse based on element type
	for i, cell := range dataRow {
		val, err := u.parseValue(cell, elemType)
		if err != nil {
			return types.NewError("unmarshal", "csv", fmt.Sprintf("col %d: %v", i, err), err)
		}
		slice.Index(i).Set(reflect.ValueOf(val).Convert(elemType))
	}

	dstValue.Set(slice)
	return nil
}
