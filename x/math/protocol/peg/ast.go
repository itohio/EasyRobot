package peg

import (
	"bytes"
	"fmt"
)

type evalStatus int

const (
	statusMatch evalStatus = iota
	statusNeedMore
)

type node interface {
	eval(ctx *evalContext, data []byte, offset int, state State) (evalStatus, int, error)
}

type sequenceNode struct {
	children []node
}

func (n *sequenceNode) eval(ctx *evalContext, data []byte, offset int, state State) (evalStatus, int, error) {
	state.SetOffset(offset)
	curr := offset
	for i, child := range n.children {
		// Use state's current offset (may have been changed by offset jumps)
		curr = state.Offset()

		// Special handling for wildcard nodes: if there are more children after this wildcard,
		// don't let it consume all bytes - it should leave room for subsequent fields
		if wc, ok := child.(*wildcardNode); ok && wc.count < 0 && i < len(n.children)-1 {
			// Wildcard with no count followed by more nodes
			// Calculate how many bytes remain and ensure we leave space for ALL remaining fields
			available := len(data) - curr

			// Calculate total size of all remaining fields after this wildcard
			totalRemainingSize := 0
			for j := i + 1; j < len(n.children); j++ {
				if fieldNode, ok := n.children[j].(*fieldNode); ok {
					fieldSize := fieldNode.spec.TotalBytes()
					if fieldSize > 0 {
						totalRemainingSize += fieldSize
					} else {
						// Variable-length field - can't calculate ahead, so don't restrict wildcard
						totalRemainingSize = 0
						break
					}
				} else if literalNode, ok := n.children[j].(*literalNode); ok {
					totalRemainingSize += len(literalNode.value)
				} else if _, ok := n.children[j].(*offsetNode); ok {
					// Offset jumps don't consume bytes, skip
					continue
				} else {
					// Unknown node type - can't calculate ahead, so don't restrict wildcard
					totalRemainingSize = 0
					break
				}
			}

			if totalRemainingSize > 0 {
				// Wildcard * when followed by fields should skip at least 1 byte
				// We need: 1 byte (wildcard) + totalRemainingSize bytes (fields) <= available
				minNeeded := 1 + totalRemainingSize
				if available < minNeeded {
					// Not enough bytes to skip 1 byte and read all fields
					// Set wildcard to require exactly minNeeded bytes - this will cause it
					// to return statusNeedMore when available < minNeeded
					wc.count = minNeeded
					// Don't continue - let the wildcard eval() return statusNeedMore
				} else {
					// Leave room for all remaining fields - wildcard should match available - totalRemainingSize
					// But ensure we skip at least 1 byte
					wc.count = available - totalRemainingSize
					if wc.count < 1 {
						wc.count = 1
					}
				}
			}
		}

		status, next, err := child.eval(ctx, data, curr, state)
		if err != nil {
			return statusMatch, 0, err
		}
		if status == statusNeedMore {
			return statusNeedMore, 0, nil
		}
		// Update state offset to next position
		state.SetOffset(next)
		curr = next

		// Restore wildcard count if we modified it
		if wc, ok := child.(*wildcardNode); ok && wc.count >= 0 {
			wc.count = -1
		}
	}
	return statusMatch, curr, nil
}

type choiceNode struct {
	branches []node
}

func (n *choiceNode) eval(ctx *evalContext, data []byte, offset int, state State) (evalStatus, int, error) {
	var needMore bool
	var lastErr error
	for _, branch := range n.branches {
		cloned := state.Clone()
		// Save original offset for backtracking
		originalOffset := cloned.Offset()
		cloned.SetOffset(offset)
		status, next, err := branch.eval(ctx, data, offset, cloned)
		if err == nil && status == statusMatch {
			// Restore offset to group start for backtracking
			cloned.SetOffset(originalOffset)
			state.Merge(cloned)
			return statusMatch, next, nil
		}
		if err != nil {
			lastErr = err
			continue
		}
		if status == statusNeedMore {
			needMore = true
		}
	}
	if needMore && lastErr == nil {
		return statusNeedMore, 0, nil
	}
	if lastErr != nil {
		return statusMatch, 0, lastErr
	}
	return statusMatch, 0, fmt.Errorf("no branch matched")
}

type literalNode struct {
	value []byte
}

func (n *literalNode) eval(_ *evalContext, data []byte, offset int, _ State) (evalStatus, int, error) {
	end := offset + len(n.value)
	if end > len(data) {
		return statusNeedMore, 0, nil
	}
	if !bytes.Equal(data[offset:end], n.value) {
		return statusMatch, 0, fmt.Errorf("literal mismatch at offset %d", offset)
	}
	return statusMatch, end, nil
}

type wildcardNode struct {
	count int
}

type lookaheadNode struct {
	child node
}

func (n *lookaheadNode) eval(ctx *evalContext, data []byte, offset int, state State) (evalStatus, int, error) {
	saved := state.Offset()
	state.SetOffset(offset)
	status, _, err := n.child.eval(ctx, data, offset, state)
	if err != nil {
		return statusMatch, 0, err
	}
	if status == statusNeedMore {
		return statusNeedMore, 0, nil
	}
	state.SetOffset(saved)
	return statusMatch, saved, nil
}

func (n *wildcardNode) eval(ctx *evalContext, data []byte, offset int, state State) (evalStatus, int, error) {
	var end int
	if n.count < 0 {
		// Negative count means "until MaxLength" - match all available bytes up to MaxLength
		maxLen := state.MaxLength()
		available := len(data) - offset

		if maxLen > 0 {
			// Match all available bytes, but don't exceed MaxLength
			maxAvailable := maxLen - offset
			if maxAvailable < 0 {
				maxAvailable = 0
			}
			if available > maxAvailable {
				available = maxAvailable
			}
		}

		// If we're in a sequence and there might be more nodes after this wildcard,
		// we need to leave at least some bytes. However, we don't know what comes next.
		// For now, match what's available but return needMore if we consumed everything
		// This will allow the next field to request more bytes if needed
		end = offset + available

		// Always return statusMatch for wildcard with * (no number) - it matches what's available
		return statusMatch, end, nil
	} else {
		end = offset + n.count
		if end > len(data) {
			return statusNeedMore, 0, nil
		}
	}
	return statusMatch, end, nil
}

// decodeField is defined in ops.go

type evalContext struct{}

// decodeVarintU and decodeVarintS are defined in ops.go
