package peg

import (
	"github.com/itohio/EasyRobot/internal/graphopt"
	"github.com/itohio/EasyRobot/x/math/graph"
)

var _ graphopt.ChildMapReuser = nodeData{}

type nodeData struct {
	Description string
}

// ReusesChildMap opts the program's graph into x/math/graph's reused child-output map (graphopt.ChildMapReuser): the root
// operation (newRootOp) ignores the map it is called with, so it cannot keep it.
func (nodeData) ReusesChildMap() {}

// Program represents a compiled PEG pattern backed by an expression tree.
type Program struct {
	*graph.GenericExpressionGraph[nodeData, float32, State, Decision]
	root        node
	anchorStart bool
	anchorEnd   bool
	maxLen      int
	rawPattern  string
}

// Encoded sizes in bytes used when estimating how much of a packet decoded fields cover.
const (
	size8Bit  = 1
	size16Bit = 2
	size32Bit = 4
	size64Bit = 8
)

func newProgram(pattern string, root node, anchorStart, anchorEnd bool, maxLen int) (*Program, error) {
	exprTree := graph.NewGenericExpressionGraph[nodeData, float32, State, Decision]()

	op := newRootOp(root, anchorEnd, maxLen)

	rootNode, err := exprTree.AddNode(nodeData{Description: "peg_root"}, op)
	if err != nil {
		return nil, err
	}
	exprTree.SetRoot(rootNode)

	return &Program{
		GenericExpressionGraph: exprTree,
		root:                   root,
		anchorStart:            anchorStart,
		anchorEnd:              anchorEnd,
		maxLen:                 maxLen,
		rawPattern:             pattern,
	}, nil
}

// programDrop records and returns the drop outcome.
func programDrop(state State) (Decision, bool) {
	state.SetDecision(DecisionDrop)
	return DecisionDrop, true
}

// newRootOp builds the root operation that evaluates root against the state's packet.
func newRootOp(root node, anchorEnd bool, maxLen int) func(State, map[int64]Decision) (Decision, bool) {
	return func(state State, _ map[int64]Decision) (Decision, bool) {
		if state == nil {
			state = NewDefaultState()
		}
		ctx := &evalContext{}
		packet := state.Packet()
		status, end, err := root.eval(ctx, packet, 0, state)
		if err != nil {
			return programDrop(state)
		}

		if status == statusNeedMore {
			if exceedsMaxLength(state, packet, maxLen) {
				return programDrop(state)
			}
			state.SetDecision(DecisionContinue)
			return DecisionContinue, true
		}

		if exceedsMaxLength(state, packet, maxLen) {
			return programDrop(state)
		}
		if dec, decided := checkDeclaredLength(state, packet); decided {
			return dec, true
		}
		if anchorEnd && !endAnchorSatisfied(state, packet, end) {
			return programDrop(state)
		}

		state.SetDecision(DecisionEmit)
		return DecisionEmit, true
	}
}

// exceedsMaxLength reports whether the packet is longer than the program or state maximum length.
func exceedsMaxLength(state State, packet []byte, maxLen int) bool {
	if maxLen > 0 && len(packet) > maxLen {
		return true
	}
	return state.MaxLength() > 0 && len(packet) > state.MaxLength()
}

// checkDeclaredLength compares the packet with the declared length; decided is true when the
// outcome (continue for short, drop for long) is already determined and recorded on state.
func checkDeclaredLength(state State, packet []byte) (dec Decision, decided bool) {
	declared := state.DeclaredLength()
	if declared <= 0 {
		return DecisionContinue, false
	}
	if len(packet) < declared {
		state.SetDecision(DecisionContinue)
		return DecisionContinue, true
	}
	if len(packet) > declared {
		state.SetDecision(DecisionDrop)
		return DecisionDrop, true
	}
	return DecisionContinue, false
}

// endAnchorSatisfied checks that all bytes were consumed.
// When we jump backward, the returned 'end' might be less than packet length
// but we still need to ensure all bytes were part of the match; for such patterns
// we check if all bytes were read through fields.
func endAnchorSatisfied(state State, packet []byte, end int) bool {
	// If final offset or returned end is at packet length, we're good
	if state.Offset() == len(packet) || end == len(packet) {
		return true
	}
	// Might be a backward jump case - check if all bytes were read through fields
	return maxFieldEnd(state.Fields()) >= len(packet)
}

// maxFieldEnd returns the largest end offset over the fields that actually consumed bytes.
func maxFieldEnd(fields []DecodedField) int {
	maxEnd := 0
	for _, f := range fields {
		if isDerivedExpressionField(f, fields) {
			continue
		}
		if fieldEnd := f.Offset + estimateFieldSize(f); fieldEnd > maxEnd {
			maxEnd = fieldEnd
		}
	}
	return maxEnd
}

// isDerivedExpressionField reports whether f is an expression-derived field (FieldFloat64).
// Such fields don't consume bytes themselves: their offset points to where the base field
// was decoded. A float64 is derived when another field exists at the same offset (the base
// field); otherwise it is a regular float64 field that does consume bytes.
func isDerivedExpressionField(f DecodedField, fields []DecodedField) bool {
	if f.Type != FieldFloat64 {
		return false
	}
	for _, other := range fields {
		if other != f && other.Offset == f.Offset {
			return true
		}
	}
	return false
}

// estimateFieldSize returns the number of bytes a decoded field occupied.
func estimateFieldSize(f DecodedField) int {
	switch f.Type {
	case FieldUint8, FieldInt8:
		return size8Bit
	case FieldUint16LE, FieldUint16BE, FieldInt16LE, FieldInt16BE:
		return size16Bit
	case FieldUint32LE, FieldUint32BE, FieldInt32LE, FieldInt32BE, FieldFloat32:
		return size32Bit
	case FieldUint64LE, FieldUint64BE, FieldInt64LE, FieldInt64BE, FieldFloat64:
		return size64Bit
	case FieldStringFixed:
		if str, ok := f.Value.(string); ok {
			return len(str)
		}
	case FieldStringPascal:
		if str, ok := f.Value.(string); ok {
			return 1 + len(str) // length byte + string
		}
	case FieldStringC:
		if str, ok := f.Value.(string); ok {
			return len(str) + 1 // string + null terminator
		}
	default:
		// For other types, try to estimate size: at least 1 byte
		return 1
	}
	return 0
}

// Decide evaluates the pattern for the current packet stored in state.
func (p *Program) Decide(state State) (Decision, error) {
	results, err := p.Compute(nil, state)
	if err != nil {
		return DecisionDrop, err
	}
	if len(results) == 0 {
		return DecisionDrop, nil
	}
	return results[0], nil
}
