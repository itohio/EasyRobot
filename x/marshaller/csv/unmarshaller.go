package csv

import (
	"bufio"
	"encoding/csv"
	"fmt"
	"io"
	"reflect"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Unmarshaller implements CSV-based unmarshalling.
type Unmarshaller struct {
	opts types.Options
}

// NewUnmarshaller creates a new CSV unmarshaller.
func NewUnmarshaller(opts ...types.Option) *Unmarshaller {
	u := &Unmarshaller{
		opts: types.Options{},
	}
	for _, opt := range opts {
		opt.Apply(&u.opts)
	}
	return u
}

// Format returns the format name.
func (u *Unmarshaller) Format() string {
	return "csv"
}

// Unmarshal decodes value from CSV format.
func (u *Unmarshaller) Unmarshal(r io.Reader, dst any, opts ...types.Option) error {
	// Apply additional options
	localOpts := u.opts
	for _, opt := range opts {
		opt.Apply(&localOpts)
	}

	// Use buffered reader to peek at first line for dtype comment
	bufReader := bufio.NewReader(r)

	// Read and parse dtype comment if present
	dtypeFromComment, err := u.readDataTypeComment(bufReader)
	if err != nil {
		return types.NewError("unmarshal", "csv", "failed to read dtype comment", err)
	}

	// If dtype found in comment, use it (unless explicitly overridden)
	if dtypeFromComment != types.DT_UNKNOWN && localOpts.DestinationType == types.DT_UNKNOWN {
		localOpts.DestinationType = dtypeFromComment
	}

	reader := csv.NewReader(bufReader)
	records, err := reader.ReadAll()
	if err != nil {
		return types.NewError("unmarshal", "csv", "failed to read CSV", err)
	}

	if len(records) == 0 {
		return types.NewError("unmarshal", "csv", "empty CSV file", nil)
	}

	// Check for header option
	hasHeader := localOpts.Metadata != nil && localOpts.Metadata["header"] == "true"

	// Auto-detect header: if header option is not set, check if first row is all numeric
	// If first row is all numeric, it's data (not header) - startRow = 0
	// If first row is not all numeric and header option not set, still treat as data
	// User must explicitly set WithHeader(true) to skip non-numeric first row
	startRow := 0
	if hasHeader {
		startRow = 1
	} else if len(records) > 0 && u.isAllNumeric(records[0]) {
		// First row is all numeric, definitely data (not header)
		startRow = 0
	}

	if len(records) <= startRow {
		return types.NewError("unmarshal", "csv", "no data rows", nil)
	}

	// Determine destination type and unmarshal
	dstValue := reflect.ValueOf(dst)
	if dstValue.Kind() != reflect.Ptr || dstValue.IsNil() {
		return types.NewError("unmarshal", "csv", "destination must be a non-nil pointer", nil)
	}

	dstElem := dstValue.Elem()
	dstType := dstElem.Type()

	// Check if destination is a pointer to interface
	if dstType.Kind() == reflect.Interface {
		// Try to infer from hint or default to tensor
		hint := localOpts.Hint
		if hint == "" {
			hint = "tensor"
		}
		return u.unmarshalToInterface(dst, records, startRow, hint, localOpts)
	}

	// Check for interface types by checking if dst can hold the interface
	// This handles *tensor.Tensor, *matTypes.Matrix, *vecTypes.Vector
	if dstType.Implements(reflect.TypeOf((*tensor.Tensor)(nil)).Elem()) {
		return u.unmarshalToTensor(dst, records, startRow, localOpts)
	}
	if dstType.Implements(reflect.TypeOf((*matTypes.Matrix)(nil)).Elem()) {
		return u.unmarshalToMatrix(dst, records, startRow, localOpts)
	}
	if dstType.Implements(reflect.TypeOf((*vecTypes.Vector)(nil)).Elem()) {
		return u.unmarshalToVector(dst, records, startRow, localOpts)
	}

	// Check for slice types (but not vec.Vector which is []float32)
	if dstType.Kind() == reflect.Slice {
		// vec.Vector is []float32, but we want to handle it as Vector interface
		// Check if it's specifically vec.Vector by checking the underlying type
		if dstType == reflect.TypeOf(vec.Vector(nil)) {
			return u.unmarshalToVector(dst, records, startRow, localOpts)
		}
		return u.unmarshalToSlice(dst, records, startRow, localOpts)
	}

	return types.NewError("unmarshal", "csv", fmt.Sprintf("unsupported destination type: %s", dstType), nil)
}

// unmarshalToInterface unmarshals to an interface type (Tensor, Matrix, Vector).
func (u *Unmarshaller) unmarshalToInterface(dst any, records [][]string, startRow int, hint string, opts types.Options) error {
	switch hint {
	case "tensor":
		var t tensor.Tensor
		if err := u.unmarshalToTensor(&t, records, startRow, opts); err != nil {
			return err
		}
		return u.assignToDst(dst, t)
	case "matrix":
		var m matTypes.Matrix
		if err := u.unmarshalToMatrix(&m, records, startRow, opts); err != nil {
			return err
		}
		return u.assignToDst(dst, m)
	case "vector":
		var v vecTypes.Vector
		if err := u.unmarshalToVector(&v, records, startRow, opts); err != nil {
			return err
		}
		return u.assignToDst(dst, v)
	default:
		return types.NewError("unmarshal", "csv", fmt.Sprintf("unknown hint: %s", hint), nil)
	}
}
