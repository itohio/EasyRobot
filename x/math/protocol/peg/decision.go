package peg

// Decision indicates what the caller should do with the current
// packet accumulation after evaluating a pattern.
type Decision int

const (
	// DecisionContinue is the zero Decision: the pattern has matched so far or needs more bytes, so keep accumulating the
	// packet.
	DecisionContinue Decision = iota
	// DecisionDrop means the packet cannot match the pattern (a mismatch, a malformed field, a packet longer than its
	// declared or maximum length): discard it.
	DecisionDrop
	// DecisionEmit means the pattern matched: the packet is complete (when a length was declared, it is exactly that
	// long), so emit it.
	DecisionEmit
)
