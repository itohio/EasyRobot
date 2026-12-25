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

		var status evalStatus
		var next int
		var err error
		if wc, ok := child.(*wildcardNode); ok {
			// A wildcard with no count that is followed by more nodes must leave room for them. Its count for this call
			// is local: the node is shared by every call of the program and must not change.
			status, next, err = wc.evalCount(wc.lookaheadCount(n.children[i+1:], len(data)-curr), data, curr, state)
		} else {
			status, next, err = child.eval(ctx, data, curr, state)
		}
		if err != nil {
			return statusMatch, 0, err
		}
		if status == statusNeedMore {
			return statusNeedMore, 0, nil
		}
		// Update state offset to next position
		state.SetOffset(next)
		curr = next
	}
	return statusMatch, curr, nil
}

// lookaheadCount is the number of bytes this wildcard takes in a sequence in which rest follows it and available bytes
// remain. A wildcard with a count takes that count. A wildcard without one (*) followed by fixed-size nodes leaves room
// for them and takes at least one byte; when fewer bytes than that are available it asks for them (a count of one byte
// plus the size of rest, which evalCount answers with statusNeedMore). Otherwise (nothing follows, or a node of unknown
// size does) it stays without a count.
func (n *wildcardNode) lookaheadCount(rest []node, available int) int {
	if n.count >= 0 || len(rest) == 0 {
		return n.count
	}
	// Calculate total size of all remaining fields after this wildcard
	totalRemainingSize := 0
	for _, r := range rest {
		switch r := r.(type) {
		case *fieldNode:
			fieldSize := r.spec.TotalBytes()
			if fieldSize <= 0 {
				// Variable-length field - can't calculate ahead, so don't restrict wildcard
				return n.count
			}
			totalRemainingSize += fieldSize
		case *literalNode:
			totalRemainingSize += len(r.value)
		case *offsetNode:
			// Offset jumps don't consume bytes, skip
		default:
			// Unknown node type - can't calculate ahead, so don't restrict wildcard
			return n.count
		}
	}
	if totalRemainingSize == 0 {
		return n.count
	}
	// Wildcard * when followed by fields should skip at least 1 byte: 1 byte (wildcard) + totalRemainingSize bytes
	// (fields) must fit in the available bytes.
	minNeeded := 1 + totalRemainingSize
	if available < minNeeded {
		return minNeeded
	}
	// Leave room for all remaining fields: the wildcard matches available - totalRemainingSize, but at least 1.
	return max(available-totalRemainingSize, 1)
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
	return n.evalCount(n.count, data, offset, state)
}

// evalCount matches count bytes, or, for a negative count, all the available bytes up to MaxLength.
func (n *wildcardNode) evalCount(count int, data []byte, offset int, state State) (evalStatus, int, error) {
	var end int
	if count < 0 {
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
		end = offset + count
		if end > len(data) {
			return statusNeedMore, 0, nil
		}
	}
	return statusMatch, end, nil
}

// decodeField is defined in ops.go

type evalContext struct{}

// decodeVarintU and decodeVarintS are defined in ops.go
