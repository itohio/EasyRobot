// Filling 1-D and 2-D tensors from data rows.

package csv

import (
	"fmt"
	"strconv"

	"github.com/itohio/EasyRobot/x/marshaller/types"
)

// fillTensor1D fills a 1D tensor with data from a single CSV row.
func (u *Unmarshaller) fillTensor1D(t types.Tensor, dataRows [][]string, dtype types.DataType, startRow int) error {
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
		dataSlice, ok := data.([]float32)
		if !ok {
			return types.NewError("unmarshal", "csv", "tensor data is not []float32", nil)
		}
		for i, cell := range dataRow {
			val, err := parseFloat32(cell)
			if err != nil {
				return types.NewError("unmarshal", "csv", fmt.Sprintf("col %d: %v", i, err), err)
			}
			dataSlice[i] = val
		}
	case types.INT32:
		dataSlice, ok := data.([]int32)
		if !ok {
			return types.NewError("unmarshal", "csv", "tensor data is not []int32", nil)
		}
		for i, cell := range dataRow {
			val, err := strconv.ParseInt(cell, 10, 32)
			if err != nil {
				return types.NewError("unmarshal", "csv", fmt.Sprintf("col %d: %v", i, err), err)
			}
			dataSlice[i] = int32(val)
		}
	case types.INT16:
		dataSlice, ok := data.([]int16)
		if !ok {
			return types.NewError("unmarshal", "csv", "tensor data is not []int16", nil)
		}
		for i, cell := range dataRow {
			val, err := strconv.ParseInt(cell, 10, 16)
			if err != nil {
				return types.NewError("unmarshal", "csv", fmt.Sprintf("col %d: %v", i, err), err)
			}
			dataSlice[i] = int16(val)
		}
	case types.INT8:
		dataSlice, ok := data.([]int8)
		if !ok {
			return types.NewError("unmarshal", "csv", "tensor data is not []int8", nil)
		}
		for i, cell := range dataRow {
			val, err := strconv.ParseInt(cell, 10, 8)
			if err != nil {
				return types.NewError("unmarshal", "csv", fmt.Sprintf("col %d: %v", i, err), err)
			}
			dataSlice[i] = int8(val)
		}
	case types.UINT8:
		dataSlice, ok := data.([]uint8)
		if !ok {
			return types.NewError("unmarshal", "csv", "tensor data is not []uint8", nil)
		}
		for i, cell := range dataRow {
			val, err := strconv.ParseUint(cell, 10, 8)
			if err != nil {
				return types.NewError("unmarshal", "csv", fmt.Sprintf("col %d: %v", i, err), err)
			}
			dataSlice[i] = uint8(val)
		}
	default:
		return types.NewError("unmarshal", "csv", fmt.Sprintf("unsupported tensor dtype: %v", dtype), nil)
	}
	return nil
}

// fillTensor2D fills a 2D tensor with data from CSV rows.
func (u *Unmarshaller) fillTensor2D(t types.Tensor, dataRows [][]string, dtype types.DataType, numCols int, startRow int) error {
	data := t.Data()
	if data == nil {
		return types.NewError("unmarshal", "csv", "tensor data is nil", nil)
	}

	switch dtype {
	case types.FP32:
		dataSlice, ok := data.([]float32)
		if !ok {
			return types.NewError("unmarshal", "csv", "tensor data is not []float32", nil)
		}
		for i, row := range dataRows {
			for j, cell := range row {
				val, err := parseFloat32(cell)
				if err != nil {
					return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d, col %d: %v", i+startRow, j, err), err)
				}
				dataSlice[i*numCols+j] = val
			}
		}
	case types.INT32:
		dataSlice, ok := data.([]int32)
		if !ok {
			return types.NewError("unmarshal", "csv", "tensor data is not []int32", nil)
		}
		for i, row := range dataRows {
			for j, cell := range row {
				val, err := strconv.ParseInt(cell, 10, 32)
				if err != nil {
					return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d, col %d: %v", i+startRow, j, err), err)
				}
				dataSlice[i*numCols+j] = int32(val)
			}
		}
	case types.INT16:
		dataSlice, ok := data.([]int16)
		if !ok {
			return types.NewError("unmarshal", "csv", "tensor data is not []int16", nil)
		}
		for i, row := range dataRows {
			for j, cell := range row {
				val, err := strconv.ParseInt(cell, 10, 16)
				if err != nil {
					return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d, col %d: %v", i+startRow, j, err), err)
				}
				dataSlice[i*numCols+j] = int16(val)
			}
		}
	case types.INT8:
		dataSlice, ok := data.([]int8)
		if !ok {
			return types.NewError("unmarshal", "csv", "tensor data is not []int8", nil)
		}
		for i, row := range dataRows {
			for j, cell := range row {
				val, err := strconv.ParseInt(cell, 10, 8)
				if err != nil {
					return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d, col %d: %v", i+startRow, j, err), err)
				}
				dataSlice[i*numCols+j] = int8(val)
			}
		}
	case types.UINT8:
		dataSlice, ok := data.([]uint8)
		if !ok {
			return types.NewError("unmarshal", "csv", "tensor data is not []uint8", nil)
		}
		for i, row := range dataRows {
			for j, cell := range row {
				val, err := strconv.ParseUint(cell, 10, 8)
				if err != nil {
					return types.NewError("unmarshal", "csv", fmt.Sprintf("row %d, col %d: %v", i+startRow, j, err), err)
				}
				dataSlice[i*numCols+j] = uint8(val)
			}
		}
	default:
		return types.NewError("unmarshal", "csv", fmt.Sprintf("unsupported tensor dtype: %v", dtype), nil)
	}
	return nil
}
