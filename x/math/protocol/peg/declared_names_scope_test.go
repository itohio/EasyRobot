package peg

import (
	"encoding/hex"
	"testing"

	"github.com/stretchr/testify/require"
)

// nv is a decoded field as the grammar declares it: its name and its value.
type nv struct {
	name  string
	value interface{}
}

// TestDeclaredNamesInChoicesAndStructs decodes packets that take each branch of a choice and each member of nested
// structs, and compares the names and values of the decoded fields with the ones the grammar declares. The tables are
// written from the grammar, not from the decoder's output: a field is called what the pattern calls it, whatever the
// branch or the depth.
func TestDeclaredNamesInChoicesAndStructs(t *testing.T) {
	defer deadline(t)()
	for _, c := range []struct {
		pattern string
		packet  string // hex
		want    Decision
		fields  []nv // checked when the packet is emitted
	}{
		// a field declared in each branch of a choice
		{"^(AA%x:u,BB%x:u)$", "AA05", DecisionEmit, []nv{{"x", uint8(5)}}},
		{"^(AA%x:u,BB%x:u)$", "BB07", DecisionEmit, []nv{{"x", uint8(7)}}},
		{"^(AA%x:u,BB%y:u)$", "AA05", DecisionEmit, []nv{{"x", uint8(5)}}},
		{"^(AA%x:u,BB%y:u)$", "BB07", DecisionEmit, []nv{{"y", uint8(7)}}},
		{"^(AA%x:u,BB)$", "AA05", DecisionEmit, []nv{{"x", uint8(5)}}},
		{"^(AA%x:u,BB)$", "BB", DecisionEmit, []nv{}},
		{"^(AA%x:u,BB%x:uu)$", "AA05", DecisionEmit, []nv{{"x", uint8(5)}}},
		{"^(AA%x:u,BB%x:uu)$", "BB0701", DecisionEmit, []nv{{"x", uint16(0x0107)}}},
		{"^(AA%x:(u*2),BB%x:(u+1))$", "AA05", DecisionEmit, []nv{{"x", float64(10)}}},
		{"^(AA%x:(u*2),BB%x:(u+1))$", "BB05", DecisionEmit, []nv{{"x", float64(6)}}},
		{"^AA(BB%y:u,CC%y:u,DD)$", "AABB01", DecisionEmit, []nv{{"y", uint8(1)}}},
		{"^AA(BB%y:u,CC%y:u,DD)$", "AACC02", DecisionEmit, []nv{{"y", uint8(2)}}},
		{"^AA(BB%y:u,CC%y:u,DD)$", "AADD", DecisionEmit, []nv{}},
		// a name declared in the branches is read after the choice
		{"^(AA%x:u,BB%x:u)%(x>3)$", "AA05", DecisionEmit, []nv{{"x", uint8(5)}}},
		{"^(AA%x:u,BB%x:u)%(x>3)$", "AA02", DecisionDrop, nil},
		{"^(AA%x:u,BB%x:u)%(x>3)$", "BB09", DecisionEmit, []nv{{"x", uint8(9)}}},
		// arrays in the branches: the name is the prefix of every element
		{"^(AA%v:*u,BB%v:*uu)$", "AA010203", DecisionEmit, []nv{{"v_0", uint8(1)}, {"v_1", uint8(2)}, {"v_2", uint8(3)}}},
		{"^(AA%v:*u,BB%v:*uu)$", "BB01000200", DecisionEmit, []nv{{"v_0", uint16(1)}, {"v_1", uint16(2)}}},
		{"^(AA%v:2u,BB%v:3u)$", "AA0102", DecisionEmit, []nv{{"v_0", uint8(1)}, {"v_1", uint8(2)}}},
		{"^(AA%v:2u,BB%v:3u)$", "BB010203", DecisionEmit, []nv{{"v_0", uint8(1)}, {"v_1", uint8(2)}, {"v_2", uint8(3)}}},
		// a struct in a branch
		{"^(AA%{x:%u,y:%u},BB%{x:%uu})$", "AA0102", DecisionEmit, []nv{{"x", uint8(1)}, {"y", uint8(2)}}},
		{"^(AA%{x:%u,y:%u},BB%{x:%uu})$", "BB0201", DecisionEmit, []nv{{"x", uint16(0x0102)}}},

		// a struct's members are called what the struct calls them, with or without the % of the member
		{"^%{x:%uu,y:%u}$", "341242", DecisionEmit, []nv{{"x", uint16(0x1234)}, {"y", uint8(0x42)}}},
		{"^%{x:uu,y:u}$", "341242", DecisionEmit, []nv{{"x", uint16(0x1234)}, {"y", uint8(0x42)}}},
		{"^%{len:%u,data:%s}$", "0303616263", DecisionEmit, []nv{{"len", uint8(3)}, {"data", "abc"}}},
		{"^%{a:%uu,b:%{x:%u,y:%u}}$", "12340102", DecisionEmit, []nv{{"a", uint16(0x3412)}, {"x", uint8(1)}, {"y", uint8(2)}}},
		{"^%{a:%u,b:%{c:%u,d:%{e:%u}}}$", "010203", DecisionEmit, []nv{{"a", uint8(1)}, {"c", uint8(2)}, {"e", uint8(3)}}},
		{"^%{a:%u,b:%{a:%u}}$", "0102", DecisionEmit, []nv{{"a", uint8(1)}, {"a", uint8(2)}}},
		{"^%{n:%u,v:%2u}$", "050102", DecisionEmit, []nv{{"n", uint8(5)}, {"v_0", uint8(1)}, {"v_1", uint8(2)}}},
		// a computed member, and an expression after the struct that reads its members by name
		{"^%{a:%u,b:%(a+1)}$", "05", DecisionEmit, []nv{{"a", uint8(5)}, {"b", float64(6)}}},
		{"^%{n:%u}%m:(n*2)$", "05", DecisionEmit, []nv{{"n", uint8(5)}, {"m", float64(10)}}},
		{"^%{n:%u}%(n>3)$", "05", DecisionEmit, []nv{{"n", uint8(5)}}},
		{"^%{n:%u}%(n>3)$", "02", DecisionDrop, nil},
	} {
		t.Run(c.pattern+" on "+c.packet, func(t *testing.T) {
			prog := mustCompile(t, c.pattern)
			raw, err := hex.DecodeString(c.packet)
			require.NoError(t, err)
			state := NewDefaultState()
			state.AppendPacket(raw...)
			got, err := prog.Decide(state)
			require.NoError(t, err, "%s on %s", c.pattern, c.packet)
			require.Equal(t, c.want, got, "%s on %s", c.pattern, c.packet)
			if c.want != DecisionEmit {
				return
			}
			var have []nv
			for _, f := range state.Fields() {
				have = append(have, nv{f.Name, f.Value})
			}
			if have == nil {
				have = []nv{}
			}
			require.Equal(t, c.fields, have, "%s on %s", c.pattern, c.packet)
		})
	}
}
