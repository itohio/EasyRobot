// Array nodes: star arrays, strided arrays and arrays of structs.

package peg

import (
	"fmt"
)

type arrayWithStarNode struct {
	spec     FieldSpec
	baseName string
}

func (n *arrayWithStarNode) eval(ctx *evalContext, data []byte, offset int, state State) (evalStatus, int, error) {
	// Read until exhausted - calculate remaining bytes from declared length or max length
	fieldSize := n.spec.TotalBytes()
	if fieldSize == 0 {
		// Variable length field (varint, string) - can't use star array easily
		return statusMatch, 0, fmt.Errorf("array with star not supported for variable-length fields")
	}

	// Calculate how many bytes remain after this array
	// We need to know the total packet length and what comes after this array
	declaredLen := state.DeclaredLength()
	maxLen := state.MaxLength()

	var availableBytes int
	if declaredLen > 0 {
		// Use declared length minus current offset and any fields after this array
		// For now, assume no fields after - this will be refined when we have full pattern context
		availableBytes = declaredLen - offset
	} else if maxLen > 0 {
		availableBytes = maxLen - offset
	} else {
		// No length constraint - read all available data
		availableBytes = len(data) - offset
	}

	if availableBytes < 0 {
		availableBytes = 0
	}

	// Read as many complete fields as fit
	curr := offset
	readCount := 0
	maxFields := availableBytes / fieldSize

	for readCount < maxFields && curr+fieldSize <= len(data) {
		value, err := decodeField(data[curr:curr+fieldSize], n.spec)
		if err != nil {
			break
		}
		var name string
		if n.baseName != "" {
			name = fmt.Sprintf("%s_%d", n.baseName, readCount)
		} else {
			name = fmt.Sprintf("%s_%d", n.spec.Name, readCount)
		}
		state.AddField(DecodedField{
			Name:   name,
			Offset: curr,
			Value:  value,
			Type:   n.spec.Type,
		})
		curr += fieldSize
		readCount++
	}

	if readCount == 0 && curr+fieldSize > len(data) {
		return statusNeedMore, 0, nil
	}

	return statusMatch, curr, nil
}

type arrayStrideNode struct {
	spec     FieldSpec
	baseName string
	count    int
	stride   int
}

func (n *arrayStrideNode) eval(ctx *evalContext, data []byte, offset int, state State) (evalStatus, int, error) {
	elemSize := n.spec.TotalBytes()
	curr := offset
	for i := 0; i < n.count; i++ {
		if curr+elemSize > len(data) {
			return statusNeedMore, 0, nil
		}
		value, err := decodeField(data[curr:curr+elemSize], n.spec)
		if err != nil {
			return statusMatch, 0, err
		}
		name := fmt.Sprintf("%s_%d", n.spec.Name, i)
		if n.baseName != "" {
			name = fmt.Sprintf("%s_%d", n.baseName, i)
		}
		state.AddField(DecodedField{
			Name:   name,
			Offset: curr,
			Value:  value,
			Type:   n.spec.Type,
		})
		curr += n.stride
	}
	return statusMatch, curr, nil
}

type arrayOfStructsNode struct {
	count       int
	useStar     bool
	baseName    string
	structSpecs []FieldSpec
}

func (n *arrayOfStructsNode) eval(ctx *evalContext, data []byte, offset int, state State) (evalStatus, int, error) {
	// Calculate struct size
	structSize := 0
	for _, spec := range n.structSpecs {
		size := spec.TotalBytes()
		if size == 0 {
			return statusMatch, 0, fmt.Errorf("array of structs with variable-length fields not yet supported")
		}
		structSize += size
	}

	if structSize == 0 {
		return statusMatch, 0, fmt.Errorf("empty struct in array")
	}

	curr := offset
	count := n.count

	if n.useStar {
		// Read until exhausted - calculate remaining bytes
		// This is complex - for now, read until we can't read a complete struct
		index := 0
		for curr+structSize <= len(data) {
			// Read one struct
			structOffset := curr
			for _, spec := range n.structSpecs {
				size := spec.TotalBytes()
				value, err := decodeField(data[structOffset:structOffset+size], spec)
				if err != nil {
					// Can't read more structs
					if curr == offset {
						return statusNeedMore, 0, nil
					}
					return statusMatch, curr, nil
				}
				fieldName := spec.Name
				if n.baseName != "" {
					fieldName = fmt.Sprintf("%s_%d_%s", n.baseName, index, spec.Name)
				}
				state.AddField(DecodedField{
					Name:   fieldName,
					Offset: structOffset,
					Value:  value,
					Type:   spec.Type,
				})
				structOffset += size
			}
			curr += structSize
			index++
		}

		if curr == offset {
			return statusNeedMore, 0, nil
		}
		return statusMatch, curr, nil
	}

	// Fixed count array
	if curr+structSize*count > len(data) {
		return statusNeedMore, 0, nil
	}

	for i := 0; i < count; i++ {
		structOffset := curr
		for _, spec := range n.structSpecs {
			size := spec.TotalBytes()
			value, err := decodeField(data[structOffset:structOffset+size], spec)
			if err != nil {
				return statusMatch, 0, err
			}
			fieldName := fmt.Sprintf("%s_%d", spec.Name, i)
			if n.baseName != "" {
				fieldName = fmt.Sprintf("%s_%d_%s", n.baseName, i, spec.Name)
			}
			state.AddField(DecodedField{
				Name:   fieldName,
				Offset: structOffset,
				Value:  value,
				Type:   spec.Type,
			})
			structOffset += size
		}
		curr += structSize
	}

	return statusMatch, curr, nil
}
