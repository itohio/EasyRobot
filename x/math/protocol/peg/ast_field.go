// The field node: reading a typed field.

package peg

import (
	"fmt"
)

type fieldNode struct {
	spec FieldSpec
}

func (n *fieldNode) eval(ctx *evalContext, data []byte, offset int, state State) (evalStatus, int, error) {
	// Use state's current offset if it differs (e.g., after offset jump)
	if state.Offset() != offset {
		offset = state.Offset()
	}
	switch n.spec.Type {
	case FieldStringPascal:
		if offset >= len(data) {
			return statusNeedMore, 0, nil
		}
		length := int(data[offset])
		end := offset + 1 + length
		if end > len(data) {
			return statusNeedMore, 0, nil
		}
		value := string(data[offset+1 : end])
		state.AddField(DecodedField{Name: n.spec.Name, Offset: offset, Type: n.spec.Type, Value: value})
		return statusMatch, end, nil
	case FieldStringC:
		i := offset
		for i < len(data) && data[i] != 0 {
			i++
		}
		if i >= len(data) {
			return statusNeedMore, 0, nil
		}
		value := string(data[offset:i])
		state.AddField(DecodedField{Name: n.spec.Name, Offset: offset, Type: n.spec.Type, Value: value})
		return statusMatch, i + 1, nil
	case FieldVarintU, FieldVarintS:
		// Varints are variable length, need to check if we have enough bytes
		// Try to decode with up to 10 bytes (max for uint64)
		maxLen := 10
		if offset+maxLen > len(data) {
			maxLen = len(data) - offset
		}
		if maxLen <= 0 {
			return statusNeedMore, 0, nil
		}
		var value interface{}
		var consumed int
		if n.spec.Type == FieldVarintU {
			val, nbytes := decodeVarintU(data[offset:])
			if nbytes <= 0 {
				// Incomplete varint - check if last byte has continuation bit
				if maxLen > 0 && len(data) > offset && (data[offset+maxLen-1]&0x80) != 0 {
					return statusNeedMore, 0, nil
				}
				// If we have less than 10 bytes and haven't hit end of data, might need more
				if maxLen < 10 {
					return statusNeedMore, 0, nil
				}
				return statusMatch, 0, fmt.Errorf("invalid varint")
			}
			value = val
			consumed = nbytes
		} else {
			val, nbytes := decodeVarintS(data[offset:])
			if nbytes <= 0 {
				// Incomplete varint - check if last byte has continuation bit
				if maxLen > 0 && len(data) > offset && (data[offset+maxLen-1]&0x80) != 0 {
					return statusNeedMore, 0, nil
				}
				if maxLen < 10 {
					return statusNeedMore, 0, nil
				}
				return statusMatch, 0, fmt.Errorf("invalid varint")
			}
			value = val
			consumed = nbytes
		}
		state.AddField(DecodedField{
			Name:   n.spec.Name,
			Offset: offset,
			Value:  value,
			Type:   n.spec.Type,
		})
		return statusMatch, offset + consumed, nil
	default:
		size := n.spec.TotalBytes()
		if size <= 0 {
			return statusMatch, 0, fmt.Errorf("field %s has invalid size", n.spec.Name)
		}
		end := offset + size
		if end > len(data) {
			return statusNeedMore, 0, nil
		}
		value, err := decodeField(data[offset:end], n.spec)
		if err != nil {
			return statusMatch, 0, err
		}
		state.AddField(DecodedField{
			Name:   n.spec.Name,
			Offset: offset,
			Value:  value,
			Type:   n.spec.Type,
		})
		if n.spec.Kind == FieldKindLength {
			switch v := value.(type) {
			case uint8:
				state.SetDeclaredLength(int(v))
			case uint16:
				state.SetDeclaredLength(int(v))
			}
		}
		return statusMatch, end, nil
	}
}
