// Position nodes: offset jumps and skip-until scans.

package peg

import (
	"bytes"
	"fmt"
)

type offsetNode struct {
	offset   int
	relative bool
}

func (n *offsetNode) eval(_ *evalContext, data []byte, offset int, state State) (evalStatus, int, error) {
	var targetOffset int
	if n.relative {
		targetOffset = offset + n.offset
	} else {
		targetOffset = n.offset
	}

	if targetOffset < 0 {
		return statusMatch, 0, fmt.Errorf("invalid negative offset %d", targetOffset)
	}

	// Check MaxLength
	maxLen := state.MaxLength()
	if maxLen > 0 && targetOffset > maxLen {
		// Offset exceeds MaxLength - drop the packet
		return statusMatch, 0, fmt.Errorf("offset %d exceeds MaxLength %d", targetOffset, maxLen)
	}

	if targetOffset > len(data) {
		return statusNeedMore, 0, nil
	}

	// Set state offset to the target offset
	state.SetOffset(targetOffset)
	return statusMatch, targetOffset, nil
}

type skipUntilNode struct {
	pattern []byte
}

func (n *skipUntilNode) eval(_ *evalContext, data []byte, offset int, _ State) (evalStatus, int, error) {
	if len(n.pattern) == 0 {
		return statusMatch, offset, nil
	}

	// Search for pattern starting from offset
	for i := offset; i <= len(data)-len(n.pattern); i++ {
		if bytes.Equal(data[i:i+len(n.pattern)], n.pattern) {
			return statusMatch, i + len(n.pattern), nil
		}
	}

	// Pattern not found yet, need more bytes
	return statusNeedMore, 0, nil
}
