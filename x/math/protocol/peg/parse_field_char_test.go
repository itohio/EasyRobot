package peg

import (
	"fmt"
	"reflect"
	"strings"
	"testing"
)

// dumpNode renders a node tree: type names and field values, pointers followed, unexported fields included.
func dumpNode(v reflect.Value) string {
	switch v.Kind() {
	case reflect.Interface, reflect.Ptr:
		if v.IsNil() {
			return "nil"
		}
		if v.Kind() == reflect.Ptr {
			return "&" + dumpNode(v.Elem())
		}
		return dumpNode(v.Elem())
	case reflect.Struct:
		var parts []string
		for i := 0; i < v.NumField(); i++ {
			if !v.Field(i).IsZero() {
				parts = append(parts, v.Type().Field(i).Name+"="+dumpNode(v.Field(i)))
			}
		}
		return v.Type().Name() + "{" + strings.Join(parts, " ") + "}"
	case reflect.Slice:
		var parts []string
		for i := 0; i < v.Len(); i++ {
			parts = append(parts, dumpNode(v.Index(i)))
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case reflect.String:
		return fmt.Sprintf("%q", v.String())
	case reflect.Func:
		return "func"
	default:
		return fmt.Sprint(v)
	}
}

func parseFieldOf(src string) (string, string, int) {
	p := &parser{input: src}
	n, err := p.parseField()
	errText := ""
	if err != nil {
		errText = err.Error()
	}
	d := "nil"
	if n != nil {
		d = dumpNode(reflect.ValueOf(&n).Elem())
	}
	return d, errText, p.pos
}

// TestParseFieldCharacterisation pins what parseField makes of each field text (the node tree, the error, and where the
// parser stopped). "%Ns" is a fixed-size string of N bytes (SPEC.md: string := NUMBER "s"), not N Pascal strings; "%*2s"
// is still counted Pascal strings. Pinned oddities, not endorsed: a struct's name ("%n:{u}") is dropped; "%3:uu" stops
// at the colon with "missing field type".
func TestParseFieldCharacterisation(t *testing.T) {
	for _, c := range []struct {
		src, node, err string
		pos            int
	}{
		{"%u", "&fieldNode{spec=FieldSpec{Name=\"field_1\"}}", "", 2},
		{"%x:uu", "&fieldNode{spec=FieldSpec{Name=\"x\" Type=2}}", "", 5},
		{"%*u", "&arrayWithStarNode{spec=FieldSpec{Name=\"field_1\"}}", "", 3},
		{"%x:*u", "&arrayWithStarNode{spec=FieldSpec{Name=\"field_1\"} baseName=\"x\"}", "", 5},
		{"%*x:u", "&arrayWithStarNode{spec=FieldSpec{Name=\"field_1\"} baseName=\"x\"}", "", 5},
		{"%3u", "&sequenceNode{children=[&fieldNode{spec=FieldSpec{Name=\"field_1\"}}, &fieldNode{spec=FieldSpec{Name=\"field_2\"}}, &fieldNode{spec=FieldSpec{Name=\"field_3\"}}]}", "", 3},
		{"%n:3u", "&sequenceNode{children=[&fieldNode{spec=FieldSpec{Name=\"n_0\"}}, &fieldNode{spec=FieldSpec{Name=\"n_1\"}}, &fieldNode{spec=FieldSpec{Name=\"n_2\"}}]}", "", 5},
		{"%1u", "&fieldNode{spec=FieldSpec{Name=\"field_1\"}}", "", 3},
		{"%n:1u", "&fieldNode{spec=FieldSpec{Name=\"n_0\"}}", "", 5},
		{"%2:4uu", "&arrayStrideNode{spec=FieldSpec{Name=\"field_1\" Type=2} count=2 stride=4}", "", 6},
		{"%n:2:4uu", "&arrayStrideNode{spec=FieldSpec{Name=\"field_1\" Type=2} baseName=\"n\" count=2 stride=4}", "", 8},
		{"%2:1uu", "nil", "stride must be >= field size for uu", 6},
		{"%3:uu", "nil", "missing field type at 2", 2},
		{"%(u+1)", "&expressionNode{name=\"field_1\" expr=&binaryExpr{op=\"+\" left=&identifierExpr{name=\"u\"} right=&numberExpr{value=1}} exprSrc=\"u+1\" baseSpec=&FieldSpec{Name=\"field_1\"} baseType=\"u\"}", "", 6},
		{"%n:(u*2)", "&expressionNode{name=\"n\" expr=&binaryExpr{op=\"*\" left=&identifierExpr{name=\"u\"} right=&numberExpr{value=2}} exprSrc=\"u*2\" baseSpec=&FieldSpec{Name=\"field_1\"} baseType=\"u\"}", "", 8},
		{"%{u,uu}", "&sequenceNode{children=[&fieldNode{spec=FieldSpec{Name=\"field_1\"}}, &fieldNode{spec=FieldSpec{Name=\"field_2\" Type=2}}]}", "", 7},
		{"%{u}", "&fieldNode{spec=FieldSpec{Name=\"field_1\"}}", "", 4},
		{"%n:{a:u,b:uu}", "&sequenceNode{children=[&fieldNode{spec=FieldSpec{Name=\"a\"}}, &fieldNode{spec=FieldSpec{Name=\"b\" Type=2}}]}", "", 13},
		{"%2{u,uu}", "&arrayOfStructsNode{count=2 structSpecs=[FieldSpec{Name=\"field_1\"}, FieldSpec{Name=\"field_2\" Type=2}]}", "", 8},
		{"%*{u}", "&arrayOfStructsNode{useStar=true structSpecs=[FieldSpec{Name=\"field_1\"}]}", "", 5},
		{"%n:2{u,uu}", "&arrayOfStructsNode{count=2 baseName=\"n\" structSpecs=[FieldSpec{Name=\"field_1\"}, FieldSpec{Name=\"field_2\" Type=2}]}", "", 10},
		{"%{u", "nil", "expected , or } in struct at 3", 3},
		{"%{u u}", "nil", "expected , or } in struct at 3", 3},
		{"%2{", "nil", "missing field type in array struct at 3", 3},
		{"%", "nil", "missing field type at 1", 1},
		{"%4", "nil", "missing field type at 2", 2},
		{"%*", "nil", "missing field type at 2", 2},
		{"%4:", "nil", "missing field type at 2", 2},
		{"%zz", "nil", "missing field type at 1", 1},
		{"%(u", "nil", "missing closing ) for expression starting at 1", 3},
		{"%3zz", "nil", "missing field type at 2", 2},
		{"%x:", "nil", "missing field type at 3", 3},
		{"%2:4", "nil", "missing field type at 4", 4},
		{"%2s", fmt.Sprintf("&fieldNode{spec=FieldSpec{Name=\"field_1\" Type=%d Size=2}}", FieldStringFixed), "", 3},
		{"%n:12s", fmt.Sprintf("&fieldNode{spec=FieldSpec{Name=\"n\" Type=%d Size=12}}", FieldStringFixed), "", 6},
		{"%2:4s", "&arrayStrideNode{spec=FieldSpec{Name=\"field_1\" Type=18} count=2 stride=4}", "", 5},
		{"%0s", "nil", "fixed string size must be positive, got 0", 3},
		{"%*2s", "&sequenceNode{children=[&fieldNode{spec=FieldSpec{Name=\"field_1\" Type=18}}, &fieldNode{spec=FieldSpec{Name=\"field_2\" Type=18}}]}", "", 4},
		{"%*12s", "&sequenceNode{children=[&fieldNode{spec=FieldSpec{Name=\"field_1\" Type=18}}, &fieldNode{spec=FieldSpec{Name=\"field_2\" Type=18}}, &fieldNode{spec=FieldSpec{Name=\"field_3\" Type=18}}, &fieldNode{spec=FieldSpec{Name=\"field_4\" Type=18}}, &fieldNode{spec=FieldSpec{Name=\"field_5\" Type=18}}, &fieldNode{spec=FieldSpec{Name=\"field_6\" Type=18}}, &fieldNode{spec=FieldSpec{Name=\"field_7\" Type=18}}, &fieldNode{spec=FieldSpec{Name=\"field_8\" Type=18}}, &fieldNode{spec=FieldSpec{Name=\"field_9\" Type=18}}, &fieldNode{spec=FieldSpec{Name=\"field_10\" Type=18}}, &fieldNode{spec=FieldSpec{Name=\"field_11\" Type=18}}, &fieldNode{spec=FieldSpec{Name=\"field_12\" Type=18}}]}", "", 5},
		{"%S", "&fieldNode{spec=FieldSpec{Name=\"field_1\" Type=19}}", "", 2},
		{"%x:v", "&fieldNode{spec=FieldSpec{Name=\"x\" Type=16}}", "", 4},
		{"%s", "&fieldNode{spec=FieldSpec{Name=\"field_1\" Type=18}}", "", 2},
		{"%x:F", "&fieldNode{spec=FieldSpec{Name=\"x\" Type=15}}", "", 4},
	} {
		node, err, pos := parseFieldOf(c.src)
		if node != c.node || err != c.err || pos != c.pos {
			t.Errorf("%s:\n got  %s | %q | pos %d\n want %s | %q | pos %d", c.src, node, err, pos, c.node, c.err, c.pos)
		}
	}
}

// "%4s" end to end: four bytes, trailing NULs trimmed; fewer bytes wait for more.
func TestFixedStringPatternDecodes(t *testing.T) {
	prog, err := Compile("^AA%4s$")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name     string
		data     []byte
		decision Decision
		field    string // "" for no field decoded
	}{
		{"nul padded", []byte{0xAA, 'a', 'b', 0, 0}, DecisionEmit, "ab"},
		{"full", []byte{0xAA, 'a', 'b', 'c', 'd'}, DecisionEmit, "abcd"},
		{"short waits", []byte{0xAA, 'a', 'b', 'c'}, DecisionContinue, ""},
		{"long drops", []byte{0xAA, 'a', 'b', 'c', 'd', 'e'}, DecisionDrop, "abcd"},
	} {
		state := NewDefaultState()
		for _, b := range c.data {
			state.AppendPacket(b)
		}
		decision, err := prog.Decide(state)
		fields := state.Fields()
		got := ""
		if len(fields) == 1 {
			got, _ = fields[0].Value.(string)
		}
		if err != nil || decision != c.decision || got != c.field {
			t.Errorf("%s: decision %v err %v fields %v, want decision %v field %q", c.name, decision, err, fields, c.decision, c.field)
		}
	}
}
