// Filling 1-D and 2-D tensors from data rows.

package csv

import (
	"fmt"
	"strconv"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

// fillTensor1D fills a 1D tensor with data from a single CSV row.
func (u *Unmarshaller) fillTensor1D(t tensor.Tensor, dataRows [][]string, dtype tensor.DataType, startRow int) error {
	data := t.Data()
	if data == nil {
		return types.NewError("unmarshal", "csv", "tensor data is nil", nil)
	}

	if len(dataRows) == 0 {
		return types.NewError("unmarshal", "csv", "no data rows", nil)
	}

	// 1D tensor is a single row
	dataRow := dataRows[0]

	switch dtype {
	case types.FP32:
		return fillRow(data, "float32", dataRow, parseFloat32)
	case types.INT32:
		return fillRow(data, "int32", dataRow, cellInt32)
	case types.INT16:
		return fillRow(data, "int16", dataRow, cellInt16)
	case types.INT8:
		return fillRow(data, "int8", dataRow, cellInt8)
	case types.UINT8:
		return fillRow(data, "uint8", dataRow, cellUint8)
	default:
		return types.NewError("unmarshal", "csv", fmt.Sprintf("unsupported tensor dtype: %v", dtype), nil)
	}
}

// fillTensor2D fills a 2D tensor with data from CSV rows.
func (u *Unmarshaller) fillTensor2D(t tensor.Tensor, dataRows [][]string, dtype tensor.DataType, numCols int, startRow int) error {
	data := t.Data()
	if data == nil {
		return types.NewError("unmarshal", "csv", "tensor data is nil", nil)
	}

	switch dtype {
	case types.FP32:
		return fillRows(data, "float32", dataRows, numCols, startRow, parseFloat32)
	case types.INT32:
		return fillRows(data, "int32", dataRows, numCols, startRow, cellInt32)
	case types.INT16:
		return fillRows(data, "int16", dataRows, numCols, startRow, cellInt16)
	case types.INT8:
		return fillRows(data, "int8", dataRows, numCols, startRow, cellInt8)
	case types.UINT8:
		return fillRows(data, "uint8", dataRows, numCols, startRow, cellUint8)
	default:
		return types.NewError("unmarshal", "csv", fmt.Sprintf("unsupported tensor dtype: %v", dtype), nil)
	}
}

// fillRow parses one row into data, which must be a []T named elem.
func fillRow[T any](data any, elem string, row []string, parse func(string) (T, error)) error {
	dst, ok := data.([]T)
	if !ok {
		return types.NewError("unmarshal", "csv", "tensor data is not []"+elem, nil)
	}
	for i, cell := range row {
		if i >= len(dst) {
			return types.NewError("unmarshal", "csv", fmt.Sprintf("col %d: row has more cells than the tensor's %d elements", i, len(dst)), nil)
		}
		val, err := parse(cell)
		if err != nil {
			return types.NewError("unmarshal", "csv", fmt.Sprintf("col %d: %v", i, err), err)
		}
		dst[i] = val
	}
	return nil
}

// fillRows parses rows into data, which must be a []T named elem, laying row
// i at offset i*numCols. startRow numbers the rows in error messages.
func fillRows[T any](data any, elem string, rows [][]string, numCols, startRow int, parse func(string) (T, error)) error {
	dst, ok := data.([]T)
	if !ok {
		return types.NewError("unmarshal", "csv", "tensor data is not []"+elem, nil)
	}
	for i, row := range rows {
		if len(row) > numCols {
			return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d has %d cells, numCols is %d", i+startRow, len(row), numCols), nil)
		}
		for j, cell := range row {
			if i*numCols+j >= len(dst) {
				return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d, col %d: outside the tensor's %d elements", i+startRow, j, len(dst)), nil)
			}
			val, err := parse(cell)
			if err != nil {
				return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d, col %d: %v", i+startRow, j, err), err)
			}
			dst[i*numCols+j] = val
		}
	}
	return nil
}

// cellInt32 parses a decimal int32 cell.
func cellInt32(s string) (int32, error) {
	v, err := strconv.ParseInt(s, 10, 32)
	return int32(v), err
}

// cellInt16 parses a decimal int16 cell.
func cellInt16(s string) (int16, error) {
	v, err := strconv.ParseInt(s, 10, 16)
	return int16(v), err
}

// cellInt8 parses a decimal int8 cell.
func cellInt8(s string) (int8, error) {
	v, err := strconv.ParseInt(s, 10, 8)
	return int8(v), err
}

// cellUint8 parses a decimal uint8 cell.
func cellUint8(s string) (uint8, error) {
	v, err := strconv.ParseUint(s, 10, 8)
	return uint8(v), err
}
