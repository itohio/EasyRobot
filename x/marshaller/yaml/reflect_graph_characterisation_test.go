package yaml

import (
	"iter"
	"reflect"
	"testing"
)

type rNode struct {
	id   int64
	data string
}

func (n *rNode) ID() int64    { return n.id }
func (n *rNode) Data() string { return n.data }

// bareNode has no ID method: the reflection capture skips it.
type bareNode struct{ x int }

type rEdge struct {
	from, to *rNode
	data     float32
}

func (e *rEdge) From() *rNode  { return e.from }
func (e *rEdge) To() *rNode    { return e.to }
func (e *rEdge) Data() float32 { return e.data }

// fromOnlyEdge lacks To: the capture skips it.
type fromOnlyEdge struct{ from *rNode }

func (e *fromOnlyEdge) From() *rNode { return e.from }

func rGraphNodes() []*rNode {
	return []*rNode{{1, "a"}, nil, {2, "b"}, {5, ""}}
}

func rGraphEdges() []*rEdge {
	n := rGraphNodes()
	return []*rEdge{{n[0], n[2], 0.5}, nil, {n[2], n[3], 2}}
}

// plainGraph has only Nodes and Edges.
type plainGraph struct{}

func (plainGraph) Nodes() iter.Seq[*rNode] {
	return func(yield func(*rNode) bool) {
		for _, n := range rGraphNodes() {
			if !yield(n) {
				return
			}
		}
	}
}

func (plainGraph) Edges() iter.Seq[*rEdge] {
	return func(yield func(*rEdge) bool) {
		for _, e := range rGraphEdges() {
			if !yield(e) {
				return
			}
		}
	}
}

type rootedGraph struct{ plainGraph }

func (rootedGraph) Root() *rNode { return &rNode{id: 2} }

type decisionGraph struct{ rootedGraph }

func (decisionGraph) Decide() {}

type computeGraph struct{ plainGraph }

func (computeGraph) Compute() {}

// oddGraph yields nodes without ID, edges without To, and Nodes that is not
// an iterator.
type oddGraph struct{}

func (oddGraph) Nodes() iter.Seq[*bareNode] {
	return func(yield func(*bareNode) bool) { yield(&bareNode{1}); yield(&bareNode{2}) }
}

func (oddGraph) Edges() iter.Seq[*fromOnlyEdge] {
	return func(yield func(*fromOnlyEdge) bool) { yield(&fromOnlyEdge{&rNode{id: 1}}) }
}

type notIterGraph struct{}

func (notIterGraph) Nodes() int   { return 3 }
func (notIterGraph) Edges() []int { return []int{1} }

type stoppingGraph struct{ stops *int }

func (g stoppingGraph) Nodes() iter.Seq[*rNode] {
	return func(yield func(*rNode) bool) {
		for i := int64(1); i <= 3; i++ {
			yield(&rNode{id: i})
			*g.stops++
		}
	}
}

// TestCaptureReflectionYAMLCharacterisation pins the reflection captures:
// identical but for the kind each forces (tree, expression_graph, and
// decision_tree for the decision wrapper).
func TestCaptureReflectionYAMLCharacterisation(t *testing.T) {
	nodes := []yamlGraphNode{{1, "a"}, {2, "b"}, {5, ""}}
	edges := []yamlGraphEdge{{1, 2, float32(0.5)}, {2, 5, float32(2)}}
	empty := &yamlGraph{Nodes: []yamlGraphNode{}, Edges: []yamlGraphEdge{}}
	cases := []struct {
		name  string
		value any
		root  int64
		empty bool
	}{
		{"plain graph by value", plainGraph{}, 0, false},
		{"plain graph by pointer", &plainGraph{}, 0, false},
		{"rooted", &rootedGraph{}, 2, false},
		{"decision tree keeps the root id", &decisionGraph{}, 2, false},
		{"expression graph", &computeGraph{}, 0, false},
		{"nodes without ID and edges without To are skipped", &oddGraph{}, 0, true},
		{"Nodes and Edges that are not iterators are skipped", &notIterGraph{}, 0, true},
		{"no methods at all", &struct{}{}, 0, true},
	}
	funcs := []struct {
		name string
		fn   func(any) (*yamlGraph, error)
		kind string
	}{
		{"tree", captureGenericTreeViaReflectionYAML, "tree"},
		{"expression", captureGenericExpressionGraphViaReflectionYAML, "expression_graph"},
		{"decision", captureGenericDecisionTreeViaReflectionYAML, "decision_tree"},
	}
	for _, f := range funcs {
		for _, tc := range cases {
			t.Run(f.name+"/"+tc.name, func(t *testing.T) {
				got, err := f.fn(tc.value)
				if err != nil {
					t.Fatal(err)
				}
				want := &yamlGraph{Nodes: nodes, Edges: edges}
				if tc.empty {
					want = empty
				}
				want.Metadata = &yamlGraphMetadata{Kind: f.kind, RootID: tc.root}
				if !reflect.DeepEqual(got, want) {
					t.Errorf("got  %+v %+v\nwant %+v %+v", got, got.Metadata, want, want.Metadata)
				}
			})
		}
	}
}

// The yield function always answers true: the iterator runs to its end.
func TestCaptureReflectionYAMLNeverStopsTheIteratorCharacterisation(t *testing.T) {
	for _, fn := range []func(any) (*yamlGraph, error){captureGenericTreeViaReflectionYAML, captureGenericExpressionGraphViaReflectionYAML} {
		stops := 0
		g, err := fn(&stoppingGraph{&stops})
		if err != nil || len(g.Nodes) != 3 || stops != 3 {
			t.Errorf("nodes %d, stops %d, err %v; want 3, 3, nil", len(g.Nodes), stops, err)
		}
	}
}
