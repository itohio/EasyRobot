package peg

import "testing"

// BenchmarkDecideWildcard times Program.Decide, which runs once per received packet, on patterns that put a wildcard
// inside a sequence, so that sequenceNode.eval works out the wildcard's count for every Decide. Each case decides a
// fixed set of packets: ones that match, ones that are still too short (the decision is Continue) and ones that break
// the pattern (Drop). The decisions are checked once before timing, so the benchmark cannot time a pattern that does
// not do what it claims. One benchmark iteration decides the whole set; the state is reused (its packet, offset, fields
// and decision are reset for each packet).
func BenchmarkDecideWildcard(b *testing.B) {
	cases := []struct {
		name    string
		pattern string
		packets [][]byte
		want    []Decision
	}{
		{
			// a wildcard with a count: lookaheadCount returns it at once
			name:    "bounded *4 then literal and field",
			pattern: "^AA*4BB%u$16",
			packets: [][]byte{
				{0xAA, 1, 2, 3, 4, 0xBB, 0x42},
				{0xAA, 1, 2},
				{0xAA, 1, 2, 3, 4, 0xCC, 0x42},
			},
			want: []Decision{DecisionEmit, DecisionContinue, DecisionDrop},
		},
		{
			// a wildcard without a count followed by fields: lookaheadCount adds up the size of what follows
			name:    "* followed by fields",
			pattern: "^AA*%u%uu$32",
			packets: [][]byte{
				{0xAA, 0x01, 0x42, 0x34, 0x12},
				{0xAA, 0x11, 0x22, 0x33, 0x44, 0x55, 0x42, 0x34, 0x12},
				{0xAA, 0x01},
				{0xBB, 0x01, 0x42, 0x34, 0x12},
			},
			want: []Decision{DecisionEmit, DecisionEmit, DecisionContinue, DecisionDrop},
		},
	}
	for _, c := range cases {
		b.Run(c.name, func(b *testing.B) {
			prog, err := Compile(c.pattern)
			if err != nil {
				b.Fatal(err)
			}
			st := NewDefaultState()
			decide := func(packet []byte) (Decision, error) {
				st.SetPacket(packet)
				st.SetOffset(0)
				st.ResetFields()
				st.SetDecision(DecisionContinue)
				return prog.Decide(st)
			}
			for i, p := range c.packets {
				got, err := decide(p)
				if err != nil || got != c.want[i] {
					b.Fatalf("packet %d % x: Decide = %v, %v; want %v", i, p, got, err, c.want[i])
				}
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				for _, p := range c.packets {
					if _, err := decide(p); err != nil {
						b.Fatal(err)
					}
				}
			}
		})
	}
}
