package json

import (
	"encoding/json"
	"iter"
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

// TestCaptureReflectionCharacterisation pins the two reflection captures:
// they are identical but for the kind forced to "tree".
func TestCaptureReflectionCharacterisation(t *testing.T) {
	const nodes = `[{"id":1,"data":"a"},{"id":2,"data":"b"},{"id":5,"data":""}]`
	const edges = `[{"from_id":1,"to_id":2,"data":0.5},{"from_id":2,"to_id":5,"data":2}]`
	cases := []struct {
		name        string
		value       any
		graph, tree string
	}{
		{"plain graph by value", plainGraph{},
			`{"nodes":` + nodes + `,"edges":` + edges + `,"metadata":{"kind":"graph"}}`,
			`{"nodes":` + nodes + `,"edges":` + edges + `,"metadata":{"kind":"tree"}}`},
		{"plain graph by pointer", &plainGraph{},
			`{"nodes":` + nodes + `,"edges":` + edges + `,"metadata":{"kind":"graph"}}`,
			`{"nodes":` + nodes + `,"edges":` + edges + `,"metadata":{"kind":"tree"}}`},
		{"rooted", &rootedGraph{},
			`{"nodes":` + nodes + `,"edges":` + edges + `,"metadata":{"kind":"tree","root_id":2}}`,
			`{"nodes":` + nodes + `,"edges":` + edges + `,"metadata":{"kind":"tree","root_id":2}}`},
		{"decision tree keeps the root id", &decisionGraph{},
			`{"nodes":` + nodes + `,"edges":` + edges + `,"metadata":{"kind":"decision_tree","root_id":2}}`,
			`{"nodes":` + nodes + `,"edges":` + edges + `,"metadata":{"kind":"tree","root_id":2}}`},
		{"expression graph", &computeGraph{},
			`{"nodes":` + nodes + `,"edges":` + edges + `,"metadata":{"kind":"expression_graph"}}`,
			`{"nodes":` + nodes + `,"edges":` + edges + `,"metadata":{"kind":"tree"}}`},
		{"nodes without ID and edges without To are skipped", &oddGraph{},
			`{"nodes":[],"edges":[],"metadata":{"kind":"graph"}}`,
			`{"nodes":[],"edges":[],"metadata":{"kind":"tree"}}`},
		{"Nodes and Edges that are not iterators are skipped", &notIterGraph{},
			`{"nodes":[],"edges":[],"metadata":{"kind":"graph"}}`,
			`{"nodes":[],"edges":[],"metadata":{"kind":"tree"}}`},
		{"no methods at all", &struct{}{},
			`{"nodes":[],"edges":[],"metadata":{"kind":"graph"}}`,
			`{"nodes":[],"edges":[],"metadata":{"kind":"tree"}}`},
	}
	funcs := []struct {
		name string
		fn   func(any) (*jsonGraph, error)
		pick func(graph, tree string) string
	}{
		{"graph", captureGenericGraphViaReflection, func(g, _ string) string { return g }},
		{"tree", captureGenericTreeViaReflection, func(_, t string) string { return t }},
	}
	for _, f := range funcs {
		for _, tc := range cases {
			t.Run(f.name+"/"+tc.name, func(t *testing.T) {
				g, err := f.fn(tc.value)
				if err != nil {
					t.Fatal(err)
				}
				b, err := json.Marshal(g)
				if err != nil {
					t.Fatal(err)
				}
				if want := f.pick(tc.graph, tc.tree); string(b) != want {
					t.Errorf("got  %s\nwant %s", b, want)
				}
			})
		}
	}
}

// The yield function always answers true: the iterator runs to its end.
func TestCaptureReflectionNeverStopsTheIteratorCharacterisation(t *testing.T) {
	for _, fn := range []func(any) (*jsonGraph, error){captureGenericGraphViaReflection, captureGenericTreeViaReflection} {
		stops := 0
		g, err := fn(&stoppingGraph{&stops})
		if err != nil || len(g.Nodes) != 3 || stops != 3 {
			t.Errorf("nodes %d, stops %d, err %v; want 3, 3, nil", len(g.Nodes), stops, err)
		}
	}
}
