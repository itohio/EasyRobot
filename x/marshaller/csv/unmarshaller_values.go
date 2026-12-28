// Value parsing: cell values, floats, assignment, data type comments and numeric rows.

package csv

import (
	"bufio"
	"fmt"
	"io"
	"reflect"
	"strconv"
	"strings"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

// parseValue parses a string value to the target type.
func (u *Unmarshaller) parseValue(s string, targetType reflect.Type) (any, error) {
	switch targetType.Kind() {
	case reflect.Float32:
		return parseFloat32(s)
	case reflect.Float64:
		return parseFloat64(s)
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		val, err := strconv.ParseInt(s, 10, 64)
		if err != nil {
			return nil, err
		}
		return reflect.ValueOf(val).Convert(targetType).Interface(), nil
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		val, err := strconv.ParseUint(s, 10, 64)
		if err != nil {
			return nil, err
		}
		return reflect.ValueOf(val).Convert(targetType).Interface(), nil
	case reflect.String:
		return s, nil
	default:
		return nil, fmt.Errorf("unsupported type: %s", targetType)
	}
}

// parseFloat32 parses a float32 from string.
func parseFloat32(s string) (float32, error) {
	val, err := strconv.ParseFloat(s, 32)
	if err != nil {
		return 0, err
	}
	return float32(val), nil
}

// parseFloat64 parses a float64 from string.
func parseFloat64(s string) (float64, error) {
	return strconv.ParseFloat(s, 64)
}

// assignToDst assigns value to destination.
func (u *Unmarshaller) assignToDst(dst any, value any) error {
	dstValue := reflect.ValueOf(dst)
	if dstValue.Kind() != reflect.Ptr {
		return fmt.Errorf("destination must be a pointer")
	}

	dstElem := dstValue.Elem()
	valueValue := reflect.ValueOf(value)

	// Check if types are compatible
	if !valueValue.Type().AssignableTo(dstElem.Type()) {
		// Try to convert
		if !valueValue.Type().ConvertibleTo(dstElem.Type()) {
			return fmt.Errorf("cannot assign %T to %T", value, dstElem.Type())
		}
		valueValue = valueValue.Convert(dstElem.Type())
	}

	dstElem.Set(valueValue)
	return nil
}

// readDataTypeComment reads and parses the data type comment from the beginning of the file.
// Returns DT_UNKNOWN if no comment is found.
func (u *Unmarshaller) readDataTypeComment(r *bufio.Reader) (tensor.DataType, error) {
	// Peek at first line
	line, err := r.Peek(256) // Peek at first 256 bytes
	if err != nil && err != io.EOF {
		return types.DT_UNKNOWN, err
	}

	// Find first newline
	firstLine := string(line)
	if idx := strings.IndexByte(firstLine, '\n'); idx >= 0 {
		firstLine = firstLine[:idx]
	}

	// Check if it's a dtype comment
	firstLine = strings.TrimSpace(firstLine)
	if strings.HasPrefix(firstLine, dataTypeCommentPrefix) {
		// Extract dtype string
		dtypeStr := strings.TrimSpace(strings.TrimPrefix(firstLine, dataTypeCommentPrefix))
		dtype := stringToDataType(dtypeStr)

		// Read the line to consume it
		_, err := r.ReadString('\n')
		if err != nil && err != io.EOF {
			return types.DT_UNKNOWN, err
		}

		return dtype, nil
	}

	return types.DT_UNKNOWN, nil
}

// stringToDataType converts string representation to DataType.
func stringToDataType(s string) tensor.DataType {
	s = strings.ToUpper(strings.TrimSpace(s))
	switch s {
	case "FP32":
		return types.FP32
	case "FP64":
		return types.FP64
	case "INT32":
		return types.INT32
	case "INT16":
		return types.INT16
	case "INT8":
		return types.INT8
	case "INT64":
		return types.INT64
	case "UINT8":
		return types.UINT8
	default:
		return types.DT_UNKNOWN
	}
}

// isAllNumeric checks if all values in a CSV row are numeric.
func (u *Unmarshaller) isAllNumeric(row []string) bool {
	if len(row) == 0 {
		return false
	}

	for _, cell := range row {
		cell = strings.TrimSpace(cell)
		if cell == "" {
			return false // Empty cells are not numeric
		}
		// Try to parse as float
		_, err := strconv.ParseFloat(cell, 64)
		if err != nil {
			return false
		}
	}
	return true
}
