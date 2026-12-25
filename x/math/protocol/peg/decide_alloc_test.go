package peg

import "testing"

// TestDecideAllocations pins what one Decide of an already compiled Program allocates, the work done for every received packet.
// Each case is a pattern of BenchmarkDecideWildcard and the packets it decides, with the decision checked, so the count is
// that of a Decide that does its job. The evaluation graph used to be walked and rebuilt on every call (maps, queues, wrapped
// nodes and edges, iterator closures: about 28 allocations of the ~31 of a Decide); what is left is the result slice of Compute,
// the copy Packet() makes (documented), the boxed value of a decoded field and an error value for a packet that breaks a literal.
func TestDecideAllocations(t *testing.T) {
	defer deadline(t)()
	if raceEnabled {
		t.Skip("allocation counts are not meaningful under -race")
	}
	for _, c := range []struct {
		name    string
		pattern string
		packet  []byte
		want    Decision
		max     float64
	}{
		{"bounded wildcard, emit", "^AA*4BB%u$16", []byte{0xAA, 1, 2, 3, 4, 0xBB, 0x42}, DecisionEmit, decideAllocsMax},
		{"bounded wildcard, short", "^AA*4BB%u$16", []byte{0xAA, 1, 2}, DecisionContinue, decideAllocsMax},
		{"bounded wildcard, drop", "^AA*4BB%u$16", []byte{0xAA, 1, 2, 3, 4, 0xCC, 0x42}, DecisionDrop, decideAllocsMax},
		{"wildcard and fields, emit", "^AA*%u%uu$32", []byte{0xAA, 0x01, 0x42, 0x34, 0x12}, DecisionEmit, decideAllocsMax},
		{"wildcard and fields, long emit", "^AA*%u%uu$32", []byte{0xAA, 0x11, 0x22, 0x33, 0x44, 0x55, 0x42, 0x34, 0x12}, DecisionEmit, decideAllocsMax},
		{"wildcard and fields, short", "^AA*%u%uu$32", []byte{0xAA, 0x01}, DecisionContinue, decideAllocsMax},
		{"wildcard and fields, drop", "^AA*%u%uu$32", []byte{0xBB, 0x01, 0x42, 0x34, 0x12}, DecisionDrop, decideAllocsMax},
	} {
		prog, err := Compile(c.pattern)
		if err != nil {
			t.Fatal(err)
		}
		st := NewDefaultState()
		decide := func() (Decision, error) {
			st.SetPacket(c.packet)
			st.SetOffset(0)
			st.ResetFields()
			st.SetDecision(DecisionContinue)
			return prog.Decide(st)
		}
		if got, err := decide(); err != nil || got != c.want {
			t.Fatalf("%s: Decide = %v, %v; want %v", c.name, got, err, c.want)
		}
		got := testing.AllocsPerRun(100, func() { _, _ = decide() })
		t.Logf("%s: %v allocations", c.name, got)
		if got > c.max {
			t.Errorf("%s: %v allocations per Decide, want at most %v", c.name, got, c.max)
		}
	}
}

// decideAllocsMax: the most allocations one Decide may make (measured: 2 for a packet that matches or is too short, 3 with decoded fields, 4 for a Drop).
const decideAllocsMax = 4
