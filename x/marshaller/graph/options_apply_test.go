package graph

import (
	"reflect"
	"testing"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/graph"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/wrapperspb"
)

func nodeOp(name string, in reflect.Type) withDecisionOp {
	return withDecisionOp{ops: []struct {
		name string
		info decisionNodeOpInfo
	}{{name: name, info: decisionNodeOpInfo{inputType: in}}}}
}

func edgeOp(name string, in reflect.Type) withDecisionEdge {
	return withDecisionEdge{ops: []struct {
		name string
		info decisionEdgeOpInfo
	}{{name: name, info: decisionEdgeOpInfo{inputType: in}}}}
}

func exprOp(name string, in reflect.Type) withExpressionOp {
	return withExpressionOp{ops: []struct {
		name string
		info expressionOpInfo
	}{{name: name, info: expressionOpInfo{inputType: in}}}}
}

func TestApplyOptions_Defaults(t *testing.T) {
	opts, cfg := applyOptions(types.Options{}, config{}, nil)
	require.NotNil(t, opts.Metadata)
	assert.Empty(t, opts.Metadata)
	assert.Equal(t, "graph.nodes.graph", cfg.nodePath)
	assert.Equal(t, "graph.edges.graph", cfg.edgePath)
	assert.Equal(t, "graph.data.graph", cfg.dataPath)
	assert.True(t, cfg.mirror)
	assert.False(t, cfg.readOnly)
	assert.Nil(t, cfg.onEqual)
	assert.Nil(t, cfg.onCompare)
	assert.Nil(t, cfg.onCost)
	require.NotNil(t, cfg.registeredTypes)
	require.NotNil(t, cfg.decisionNodeOps)
	require.NotNil(t, cfg.decisionEdgeOps)
	require.NotNil(t, cfg.expressionOps)
	assert.Empty(t, cfg.registeredTypes)
	assert.Empty(t, cfg.decisionNodeOps)
	assert.Empty(t, cfg.decisionEdgeOps)
	assert.Empty(t, cfg.expressionOps)
}

func TestApplyOptions_Paths(t *testing.T) {
	cases := []struct {
		name             string
		opts             []types.Option
		node, edge, data string
	}{
		{"base path", []types.Option{WithPath("a.nodes.graph")}, "a.nodes.graph", "a.edges.graph", "a.data.graph"},
		{"longer base", []types.Option{WithPath("dir/x.nodes.graph")}, "dir/x.nodes.graph", "dir/x.edges.graph", "dir/x.data.graph"},
		{"exactly suffix length", []types.Option{WithPath(".nodes.graph")}, ".nodes.graph", "graph.edges.graph", "graph.data.graph"},
		{"shorter than suffix", []types.Option{WithPath("n")}, "n", "graph.edges.graph", "graph.data.graph"},
		{"suffix not verified", []types.Option{WithPath("abcdefghijklm")}, "abcdefghijklm", "a.edges.graph", "a.data.graph"},
		{"explicit edge only", []types.Option{WithPath("a.nodes.graph"), WithEdgesPath("E")}, "a.nodes.graph", "E", "a.data.graph"},
		{"explicit data only", []types.Option{WithPath("a.nodes.graph"), WithLabelsPath("D")}, "a.nodes.graph", "a.edges.graph", "D"},
		{"explicit all", []types.Option{WithPath("N"), WithEdgesPath("E"), WithLabelsPath("D")}, "N", "E", "D"},
		{"edge without node", []types.Option{WithEdgesPath("E")}, "graph.nodes.graph", "E", "graph.data.graph"},
		{"empty node path option", []types.Option{WithPath("")}, "graph.nodes.graph", "graph.edges.graph", "graph.data.graph"},
		{"last wins", []types.Option{WithPath("x.nodes.graph"), WithPath("yy.nodes.graph")}, "yy.nodes.graph", "yy.edges.graph", "yy.data.graph"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, cfg := applyOptions(types.Options{}, config{}, tc.opts)
			assert.Equal(t, tc.node, cfg.nodePath)
			assert.Equal(t, tc.edge, cfg.edgePath)
			assert.Equal(t, tc.data, cfg.dataPath)
		})
	}
}

func TestApplyOptions_BaseConfigPathsKept(t *testing.T) {
	base := config{nodePath: "b.nodes.graph", edgePath: "BE", dataPath: "", readOnly: true}
	opts, cfg := applyOptions(types.Options{}, base, nil)
	assert.Equal(t, "b.nodes.graph", cfg.nodePath)
	assert.Equal(t, "BE", cfg.edgePath)
	assert.Equal(t, "b.data.graph", cfg.dataPath)
	assert.True(t, cfg.readOnly)
	assert.Empty(t, opts.Metadata)

	// metadata overrides base config
	_, cfg = applyOptions(types.Options{}, base, []types.Option{WithPath("m.nodes.graph"), WithEdgesPath("ME")})
	assert.Equal(t, "m.nodes.graph", cfg.nodePath)
	assert.Equal(t, "ME", cfg.edgePath)
}

func TestApplyOptions_Mirror(t *testing.T) {
	// base config mirror is overwritten with default true
	_, cfg := applyOptions(types.Options{}, config{mirror: false}, nil)
	assert.True(t, cfg.mirror)

	opts, cfg := applyOptions(types.Options{}, config{mirror: true}, []types.Option{WithMirror(false)})
	assert.False(t, cfg.mirror)
	assert.Equal(t, "false", opts.Metadata["graph.mirror"])

	opts, cfg = applyOptions(types.Options{}, config{}, []types.Option{WithMirror(true)})
	assert.True(t, cfg.mirror)
	assert.Equal(t, "true", opts.Metadata["graph.mirror"])

	// mirror from base metadata is honoured; anything but "true" is false
	_, cfg = applyOptions(types.Options{Metadata: map[string]string{"graph.mirror": "yes"}}, config{}, nil)
	assert.False(t, cfg.mirror)
	_, cfg = applyOptions(types.Options{Metadata: map[string]string{"graph.mirror": "false"}}, config{}, []types.Option{WithMirror(true)})
	assert.True(t, cfg.mirror)
}

func TestApplyOptions_BaseMetadata(t *testing.T) {
	baseMeta := map[string]string{"graph.nodePath": "bm.nodes.graph", "k": "v"}
	opts, cfg := applyOptions(types.Options{Metadata: baseMeta}, config{nodePath: "cfg"}, nil)
	assert.Equal(t, "bm.nodes.graph", cfg.nodePath)
	assert.Equal(t, "bm.edges.graph", cfg.edgePath)
	assert.Equal(t, "v", opts.Metadata["k"])

	// options apply to a copy: the base metadata map is not mutated, so a later call does not see them
	opts, _ = applyOptions(types.Options{Metadata: baseMeta}, config{}, []types.Option{WithEdgesPath("Z")})
	assert.NotContains(t, baseMeta, "graph.edgePath")
	assert.Equal(t, "Z", opts.Metadata["graph.edgePath"])
	opts, cfg = applyOptions(types.Options{Metadata: baseMeta}, config{}, nil)
	assert.NotContains(t, opts.Metadata, "graph.edgePath")
	assert.Equal(t, "bm.edges.graph", cfg.edgePath)

	// nil base metadata: fresh map created
	opts, _ = applyOptions(types.Options{}, config{}, []types.Option{WithPath("p")})
	assert.Equal(t, map[string]string{"graph.nodePath": "p"}, opts.Metadata)
}

func TestApplyOptions_Callbacks(t *testing.T) {
	eq := func(a, b graph.Node[any, any]) bool { return true }
	cmp := func(a, b graph.Node[any, any]) int { return 7 }
	cost := func(a, b graph.Node[any, any]) float32 { return 2.5 }
	baseEq := func(a, b graph.Node[any, any]) bool { return false }

	_, cfg := applyOptions(types.Options{}, config{onEqual: baseEq}, nil)
	assert.False(t, cfg.onEqual(nil, nil), "base callback preserved")

	_, cfg = applyOptions(types.Options{}, config{onEqual: baseEq}, []types.Option{WithEqual(eq), WithCompare(cmp), WithCost(cost)})
	assert.True(t, cfg.onEqual(nil, nil))
	assert.Equal(t, 7, cfg.onCompare(nil, nil))
	assert.Equal(t, float32(2.5), cfg.onCost(nil, nil))

	// nil callback overrides base
	_, cfg = applyOptions(types.Options{}, config{onEqual: baseEq}, []types.Option{WithEqual(nil)})
	assert.Nil(t, cfg.onEqual)

	// callbacks do not touch metadata
	opts, _ := applyOptions(types.Options{}, config{}, []types.Option{WithEqual(eq), WithCompare(cmp), WithCost(cost)})
	assert.Empty(t, opts.Metadata)
}

func TestApplyOptions_RegisteredTypes(t *testing.T) {
	sv := wrapperspb.String("proto")
	svName := protoTypeName(sv)
	require.Equal(t, "google.protobuf.StringValue", svName)

	_, cfg := applyOptions(types.Options{}, config{}, []types.Option{WithType(sv), WithType(wrapperspb.Int32(3))})
	require.Len(t, cfg.registeredTypes, 2)
	got := cfg.registeredTypes[svName]
	assert.True(t, proto.Equal(sv, got))
	assert.NotSame(t, sv, got, "registered prototype is cloned")

	// typed nil prototype ignored
	_, cfg = applyOptions(types.Options{}, config{}, []types.Option{withRegisteredType{}, WithType(sv)})
	assert.Len(t, cfg.registeredTypes, 1)

	// same name later replaces earlier
	_, cfg = applyOptions(types.Options{}, config{}, []types.Option{WithType(wrapperspb.String("a")), WithType(wrapperspb.String("b"))})
	require.Len(t, cfg.registeredTypes, 1)
	assert.Equal(t, "b", cfg.registeredTypes[svName].(*wrapperspb.StringValue).Value)

	// base map is deep-copied; nil prototypes dropped; base untouched
	baseProto := wrapperspb.String("base")
	base := config{registeredTypes: map[string]proto.Message{"base": baseProto, "nilone": nil}}
	_, cfg = applyOptions(types.Options{}, base, []types.Option{WithType(sv)})
	require.Len(t, cfg.registeredTypes, 2)
	assert.NotContains(t, cfg.registeredTypes, "nilone")
	assert.NotSame(t, baseProto, cfg.registeredTypes["base"])
	assert.True(t, proto.Equal(baseProto, cfg.registeredTypes["base"]))
	assert.Len(t, base.registeredTypes, 2, "base map not modified")
	assert.NotContains(t, base.registeredTypes, svName)
	cfg.registeredTypes["x"] = nil
	assert.NotContains(t, base.registeredTypes, "x")

	// metadata untouched by type options
	opts, _ := applyOptions(types.Options{}, config{}, []types.Option{WithType(sv)})
	assert.Empty(t, opts.Metadata)
}

func TestApplyOptions_Ops(t *testing.T) {
	tInt := reflect.TypeOf(0)
	tStr := reflect.TypeOf("")
	tF := reflect.TypeOf(1.5)

	_, cfg := applyOptions(types.Options{}, config{}, []types.Option{
		nodeOp("n1", tInt), nodeOp("", tStr), nodeOp("n2", tStr),
		edgeOp("e1", tInt), edgeOp("", tStr),
		exprOp("x1", tF), exprOp("", tStr),
		nodeOp("n1", tF), // overrides
	})
	require.Len(t, cfg.decisionNodeOps, 2)
	assert.Equal(t, tF, cfg.decisionNodeOps["n1"].inputType)
	assert.Equal(t, tStr, cfg.decisionNodeOps["n2"].inputType)
	require.Len(t, cfg.decisionEdgeOps, 1)
	assert.Equal(t, tInt, cfg.decisionEdgeOps["e1"].inputType)
	require.Len(t, cfg.expressionOps, 1)
	assert.Equal(t, tF, cfg.expressionOps["x1"].inputType)

	// multiple ops in one option
	multi := withDecisionOp{ops: append(nodeOp("a", tInt).ops, nodeOp("b", tStr).ops...)}
	_, cfg = applyOptions(types.Options{}, config{}, []types.Option{multi})
	assert.Len(t, cfg.decisionNodeOps, 2)

	// base maps are copied, kept, overridable, and not mutated
	base := config{
		decisionNodeOps: map[string]decisionNodeOpInfo{"n1": {inputType: tInt}, "keep": {inputType: tInt}},
		decisionEdgeOps: map[string]decisionEdgeOpInfo{"e1": {inputType: tInt}},
		expressionOps:   map[string]expressionOpInfo{"x1": {inputType: tInt}},
	}
	_, cfg = applyOptions(types.Options{}, base, []types.Option{nodeOp("n1", tStr), edgeOp("e2", tStr), exprOp("x2", tStr)})
	assert.Equal(t, tStr, cfg.decisionNodeOps["n1"].inputType)
	assert.Equal(t, tInt, cfg.decisionNodeOps["keep"].inputType)
	assert.Len(t, cfg.decisionEdgeOps, 2)
	assert.Len(t, cfg.expressionOps, 2)
	assert.Equal(t, tInt, base.decisionNodeOps["n1"].inputType)
	assert.Len(t, base.decisionEdgeOps, 1)
	assert.Len(t, base.expressionOps, 1)
	cfg.decisionEdgeOps["zz"] = decisionEdgeOpInfo{}
	cfg.expressionOps["zz"] = expressionOpInfo{}
	assert.NotContains(t, base.decisionEdgeOps, "zz")
	assert.NotContains(t, base.expressionOps, "zz")
}

// recordingOption records the order in which Apply is called and what metadata it sees.
type recordingOption struct {
	log  *[]string
	name string
}

func (r recordingOption) Apply(o *types.Options) {
	*r.log = append(*r.log, r.name)
	if o.Metadata == nil {
		*r.log = append(*r.log, "nilmeta")
	}
	o.Metadata["rec."+r.name] = "1"
}

func TestApplyOptions_AppliesEveryOptionInOrder(t *testing.T) {
	var log []string
	opts, _ := applyOptions(types.Options{}, config{}, []types.Option{
		recordingOption{&log, "a"}, WithPath("p.nodes.graph"), recordingOption{&log, "b"},
	})
	assert.Equal(t, []string{"a", "b"}, log)
	assert.Equal(t, "1", opts.Metadata["rec.a"])
	assert.Equal(t, "1", opts.Metadata["rec.b"])

	// Apply of an option sees the metadata filled by earlier ones (nodePath from WithPath visible to later)
	// and a nil-pointer registered type still gets Apply called.
	log = nil
	applyOptions(types.Options{}, config{}, []types.Option{withRegisteredType{}, recordingOption{&log, "c"}})
	assert.Equal(t, []string{"c"}, log)
}

func TestApplyOptions_Isolation(t *testing.T) {
	// results from separate calls do not share the cfg maps
	_, c1 := applyOptions(types.Options{}, config{}, []types.Option{nodeOp("a", reflect.TypeOf(0))})
	_, c2 := applyOptions(types.Options{}, c1, nil)
	c2.decisionNodeOps["b"] = decisionNodeOpInfo{}
	assert.NotContains(t, c1.decisionNodeOps, "b")
}
