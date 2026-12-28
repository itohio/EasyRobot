package csv

import (
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// dataTensor is a tensor whose only working method is Data, which is all the
// fill functions read.
type dataTensor struct {
	tensor.Tensor
	data any
}

func (d dataTensor) Data() any { return d.data }

func fill1D(data any, rows [][]string, dtype tensor.DataType) error {
	return (&Unmarshaller{}).fillTensor1D(dataTensor{data: data}, rows, dtype, 0)
}

func fill2D(data any, rows [][]string, dtype tensor.DataType, numCols, startRow int) error {
	return (&Unmarshaller{}).fillTensor2D(dataTensor{data: data}, rows, dtype, numCols, startRow)
}

func TestFillTensor1D_EveryDType(t *testing.T) {
	row := [][]string{{"1", "-2", "3"}}
	f32 := make([]float32, 3)
	require.NoError(t, fill1D(f32, [][]string{{"1.5", "-2", "3e1"}}, types.FP32))
	assert.Equal(t, []float32{1.5, -2, 30}, f32)
	i32 := make([]int32, 3)
	require.NoError(t, fill1D(i32, row, types.INT32))
	assert.Equal(t, []int32{1, -2, 3}, i32)
	i16 := make([]int16, 3)
	require.NoError(t, fill1D(i16, row, types.INT16))
	assert.Equal(t, []int16{1, -2, 3}, i16)
	i8 := make([]int8, 3)
	require.NoError(t, fill1D(i8, row, types.INT8))
	assert.Equal(t, []int8{1, -2, 3}, i8)
	u8 := make([]uint8, 3)
	require.NoError(t, fill1D(u8, [][]string{{"0", "7", "255"}}, types.UINT8))
	assert.Equal(t, []uint8{0, 7, 255}, u8)
}

func TestFillTensor1D_OnlyTheFirstRowIsRead(t *testing.T) {
	d := make([]int32, 2)
	require.NoError(t, fill1D(d, [][]string{{"1", "2"}, {"9", "9"}}, types.INT32))
	assert.Equal(t, []int32{1, 2}, d)
}

func TestFillTensor1D_ShortRowLeavesTheRestZero(t *testing.T) {
	d := []int16{5, 5, 5}
	require.NoError(t, fill1D(d, [][]string{{"1"}}, types.INT16))
	assert.Equal(t, []int16{1, 5, 5}, d)
}

func TestFillTensor1D_Errors(t *testing.T) {
	cases := []struct {
		name  string
		data  any
		rows  [][]string
		dtype tensor.DataType
		msg   string
	}{
		{"nil data", nil, [][]string{{"1"}}, types.FP32, "tensor data is nil"},
		{"no rows", make([]float32, 1), nil, types.FP32, "no data rows"},
		{"fp32 data of another type", make([]int32, 1), [][]string{{"1"}}, types.FP32, "tensor data is not []float32"},
		{"int32 data of another type", make([]float32, 1), [][]string{{"1"}}, types.INT32, "tensor data is not []int32"},
		{"int16 data of another type", make([]float32, 1), [][]string{{"1"}}, types.INT16, "tensor data is not []int16"},
		{"int8 data of another type", make([]float32, 1), [][]string{{"1"}}, types.INT8, "tensor data is not []int8"},
		{"uint8 data of another type", make([]float32, 1), [][]string{{"1"}}, types.UINT8, "tensor data is not []uint8"},
		{"unsupported dtype", make([]int64, 1), [][]string{{"1"}}, types.INT64, "unsupported tensor dtype"},
		{"bad float", make([]float32, 2), [][]string{{"1", "x"}}, types.FP32, "col 1:"},
		{"bad int32", make([]int32, 2), [][]string{{"1", "x"}}, types.INT32, "col 1:"},
		{"int32 overflow", make([]int32, 1), [][]string{{"2147483648"}}, types.INT32, "col 0:"},
		{"int16 overflow", make([]int16, 1), [][]string{{"32768"}}, types.INT16, "col 0:"},
		{"int8 overflow", make([]int8, 1), [][]string{{"128"}}, types.INT8, "col 0:"},
		{"uint8 overflow", make([]uint8, 1), [][]string{{"256"}}, types.UINT8, "col 0:"},
		{"uint8 negative", make([]uint8, 1), [][]string{{"-1"}}, types.UINT8, "col 0:"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := fill1D(c.data, c.rows, c.dtype)
			require.Error(t, err)
			assert.Contains(t, err.Error(), c.msg)
		})
	}
}

// A row with more cells than the tensor holds is an error naming the column
// (it used to panic with an index error).
func TestFillTensor1D_RowLongerThanDataIsAnError(t *testing.T) {
	d := make([]float32, 1)
	err := fill1D(d, [][]string{{"1", "2"}}, types.FP32)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "col 1:")
	assert.Equal(t, []float32{1}, d, "the cells that fit are kept")
}

func TestFillTensor2D_EveryDType(t *testing.T) {
	rows := [][]string{{"1", "-2"}, {"3", "4"}}
	f32 := make([]float32, 4)
	require.NoError(t, fill2D(f32, [][]string{{"1.5", "-2"}, {"3", "4e0"}}, types.FP32, 2, 0))
	assert.Equal(t, []float32{1.5, -2, 3, 4}, f32)
	i32 := make([]int32, 4)
	require.NoError(t, fill2D(i32, rows, types.INT32, 2, 0))
	assert.Equal(t, []int32{1, -2, 3, 4}, i32)
	i16 := make([]int16, 4)
	require.NoError(t, fill2D(i16, rows, types.INT16, 2, 0))
	assert.Equal(t, []int16{1, -2, 3, 4}, i16)
	i8 := make([]int8, 4)
	require.NoError(t, fill2D(i8, rows, types.INT8, 2, 0))
	assert.Equal(t, []int8{1, -2, 3, 4}, i8)
	u8 := make([]uint8, 4)
	require.NoError(t, fill2D(u8, [][]string{{"0", "7"}, {"128", "255"}}, types.UINT8, 2, 0))
	assert.Equal(t, []uint8{0, 7, 128, 255}, u8)
}

func TestFillTensor2D_RowsAreStridedByNumCols(t *testing.T) {
	d := []int32{9, 9, 9, 9, 9, 9}
	require.NoError(t, fill2D(d, [][]string{{"1", "2"}, {"3"}}, types.INT32, 3, 0))
	assert.Equal(t, []int32{1, 2, 9, 3, 9, 9}, d)
}

func TestFillTensor2D_NoRowsChangesNothing(t *testing.T) {
	d := []float32{7}
	require.NoError(t, fill2D(d, nil, types.FP32, 1, 0))
	assert.Equal(t, []float32{7}, d)
}

func TestFillTensor2D_Errors(t *testing.T) {
	one := [][]string{{"1"}}
	cases := []struct {
		name  string
		data  any
		rows  [][]string
		dtype tensor.DataType
		msg   string
	}{
		{"nil data", nil, one, types.FP32, "tensor data is nil"},
		{"fp32 data of another type", make([]int32, 1), one, types.FP32, "tensor data is not []float32"},
		{"int32 data of another type", make([]float32, 1), one, types.INT32, "tensor data is not []int32"},
		{"int16 data of another type", make([]float32, 1), one, types.INT16, "tensor data is not []int16"},
		{"int8 data of another type", make([]float32, 1), one, types.INT8, "tensor data is not []int8"},
		{"uint8 data of another type", make([]float32, 1), one, types.UINT8, "tensor data is not []uint8"},
		{"unsupported dtype", make([]int64, 1), one, types.INT64, "unsupported tensor dtype"},
		{"bad float", make([]float32, 4), [][]string{{"1", "2"}, {"3", "x"}}, types.FP32, "row 5, col 1:"},
		{"bad int32", make([]int32, 4), [][]string{{"1", "2"}, {"3", "x"}}, types.INT32, "row 5, col 1:"},
		{"int16 overflow", make([]int16, 4), [][]string{{"1", "2"}, {"3", "32768"}}, types.INT16, "row 5, col 1:"},
		{"int8 overflow", make([]int8, 4), [][]string{{"1", "2"}, {"3", "128"}}, types.INT8, "row 5, col 1:"},
		{"uint8 negative", make([]uint8, 4), [][]string{{"1", "2"}, {"3", "-1"}}, types.UINT8, "row 5, col 1:"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := fill2D(c.data, c.rows, c.dtype, 2, 4)
			require.Error(t, err)
			assert.Contains(t, err.Error(), c.msg)
		})
	}
}

// A cell past the end of the data is an error naming its row (with startRow)
// and column; it used to panic with an index error.
func TestFillTensor2D_RowPastTheDataIsAnError(t *testing.T) {
	d := make([]float32, 3)
	err := fill2D(d, [][]string{{"1", "2"}, {"3", "4"}}, types.FP32, 2, 7)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "row 8, col 1:")
	assert.Equal(t, []float32{1, 2, 3}, d, "the cells that fit are kept")
}

// A row wider than numCols is an error naming the row and its width, even when
// its extra cell still lands inside the data: it would overwrite the first
// cell of the next row (it used to do that silently).
func TestFillTensor2D_WideRowIsAnError(t *testing.T) {
	d := make([]int32, 4)
	err := fill2D(d, [][]string{{"1", "2", "3"}, {"4", "5"}}, types.INT32, 2, 5)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "row 5 has 3 cells, numCols is 2")
	assert.Equal(t, []int32{0, 0, 0, 0}, d, "the offending row is not written at all")
}

// A row narrower than numCols is still allowed (the rest stays zero).
func TestFillTensor2D_NarrowRowIsAllowed(t *testing.T) {
	d := make([]int32, 4)
	require.NoError(t, fill2D(d, [][]string{{"1"}, {"4", "5"}}, types.INT32, 2, 0))
	assert.Equal(t, []int32{1, 0, 4, 5}, d)
}

// Through Unmarshal a ragged file never reaches the fill: encoding/csv
// refuses it (and the target checks every row against the first row's width).
func TestUnmarshalRaggedRowsAreRefusedBeforeTheFill(t *testing.T) {
	var out tensor.Tensor
	err := NewUnmarshaller().Unmarshal(strings.NewReader("1,2\n3,4,5\n"), &out, types.WithHint("tensor"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "wrong number of fields")
}
