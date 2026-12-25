package graph

import (
	"iter"
	"reflect"
	"strings"
	"testing"
)

func opPositive(int) bool { return true }
func opNegative(int) bool { return false }
func opZero(int) bool     { return false }

type dNode struct {
	id int64
	fn func(int) bool
}

func (n *dNode) ID() int64                        { return n.id }
func (n *dNode) DecisionFunction() func(int) bool { return n.fn }

// bareDNode has no DecisionFunction.
type bareDNode struct{ id int64 }

func (n *bareDNode) ID() int64 { return n.id }

// twoResultNode's DecisionFunction returns two values.
type twoResultNode struct{ id int64 }

func (n *twoResultNode) ID() int64                                 { return n.id }
func (n *twoResultNode) DecisionFunction() (func(int) bool, error) { return opZero, nil }

// notFuncNode's DecisionFunction returns a string, which cannot be nil-tested.
type notFuncNode struct{ id int64 }

func (n *notFuncNode) ID() int64                { return n.id }
func (n *notFuncNode) DecisionFunction() string { return "x" }

type dEdge struct {
	from, to *dNode
	fn       func(int) bool
}

func (e *dEdge) From() *dNode                     { return e.from }
func (e *dEdge) To() *dNode                       { return e.to }
func (e *dEdge) Data() int                        { return 0 }
func (e *dEdge) CriteriaFunction() func(int) bool { return e.fn }

type dGraph[N any] struct {
	nodes []N
	edges []*dEdge
}

func (g dGraph[N]) Nodes() iter.Seq[N] {
	return func(yield func(N) bool) {
		for _, n := range g.nodes {
			if !yield(n) {
				return
			}
		}
	}
}

func (g dGraph[N]) Edges() iter.Seq[*dEdge] {
	return func(yield func(*dEdge) bool) {
		for _, e := range g.edges {
			if !yield(e) {
				return
			}
		}
	}
}

// nodesOnly has no Edges method.
type nodesOnly struct{}

func (nodesOnly) Nodes() iter.Seq[*dNode] { return func(func(*dNode) bool) {} }

// edgesOnly has no Nodes method.
type edgesOnly struct{}

func (edgesOnly) Edges() iter.Seq[*dEdge] { return func(func(*dEdge) bool) {} }

func TestCaptureDecisionMetadata(t *testing.T) {
	a, b, c := &dNode{id: 1, fn: opPositive}, &dNode{id: 2, fn: opNegative}, &dNode{id: 3}
	g := dGraph[*dNode]{
		nodes: []*dNode{a, b, c},
		edges: []*dEdge{{a, b, opZero}, {a, c, nil}, {b, c, opPositive}},
	}
	meta, err := captureDecisionMetadata(reflect.ValueOf(g))
	if err != nil {
		t.Fatal(err)
	}
	if meta == nil {
		t.Fatal("nil metadata")
	}
	if len(meta.NodeOps) != 2 || !strings.HasSuffix(meta.NodeOps[1], ".opPositive") || !strings.HasSuffix(meta.NodeOps[2], ".opNegative") {
		t.Errorf("NodeOps = %v (node 3 has a nil function and is skipped)", meta.NodeOps)
	}
	if len(meta.EdgeOps) != 2 {
		t.Fatalf("EdgeOps = %v", meta.EdgeOps)
	}
	for i, w := range []struct {
		parent, child int64
		op            string
	}{{1, 2, ".opZero"}, {2, 3, ".opPositive"}} {
		e := meta.EdgeOps[i]
		if e.ParentId != w.parent || e.ChildId != w.child || !strings.HasSuffix(e.OpName, w.op) {
			t.Errorf("edge %d = %v, want %d->%d %s", i, e, w.parent, w.child, w.op)
		}
	}
}

func TestCaptureDecisionMetadataOnlyNodeOps(t *testing.T) {
	a := &dNode{id: 7, fn: opPositive}
	meta, err := captureDecisionMetadata(reflect.ValueOf(dGraph[*dNode]{nodes: []*dNode{a}}))
	if err != nil || meta == nil {
		t.Fatalf("meta %v err %v", meta, err)
	}
	if len(meta.NodeOps) != 1 || meta.EdgeOps != nil {
		t.Errorf("NodeOps %v EdgeOps %v", meta.NodeOps, meta.EdgeOps)
	}
}

func TestCaptureDecisionMetadataOnlyEdgeOps(t *testing.T) {
	a, b := &dNode{id: 1}, &dNode{id: 2}
	meta, err := captureDecisionMetadata(reflect.ValueOf(dGraph[*dNode]{nodes: []*dNode{a, b}, edges: []*dEdge{{a, b, opZero}}}))
	if err != nil || meta == nil {
		t.Fatalf("meta %v err %v", meta, err)
	}
	if len(meta.NodeOps) != 0 || meta.NodeOps == nil || len(meta.EdgeOps) != 1 {
		t.Errorf("NodeOps %v EdgeOps %v", meta.NodeOps, meta.EdgeOps)
	}
}

func TestCaptureDecisionMetadataNothingToRecordIsNil(t *testing.T) {
	a, b := &dNode{id: 1}, &dNode{id: 2}
	for name, g := range map[string]any{
		"no functions":     dGraph[*dNode]{nodes: []*dNode{a, b}, edges: []*dEdge{{a, b, nil}}},
		"no methods":       dGraph[*bareDNode]{nodes: []*bareDNode{{1}, {2}}},
		"two-result nodes": dGraph[*twoResultNode]{nodes: []*twoResultNode{{1}}},
		"empty":            dGraph[*dNode]{},
	} {
		meta, err := captureDecisionMetadata(reflect.ValueOf(g))
		if err != nil || meta != nil {
			t.Errorf("%s: meta %v err %v, want nil, nil", name, meta, err)
		}
	}
}

func TestCaptureDecisionMetadataNeedsNodesAndEdges(t *testing.T) {
	if _, err := captureDecisionMetadata(reflect.ValueOf(edgesOnly{})); err == nil || !strings.Contains(err.Error(), "missing Nodes method") {
		t.Errorf("no Nodes: %v", err)
	}
	if _, err := captureDecisionMetadata(reflect.ValueOf(nodesOnly{})); err == nil || !strings.Contains(err.Error(), "missing Edges method") {
		t.Errorf("no Edges: %v", err)
	}
}

// A DecisionFunction or CriteriaFunction that does not return a function is
// skipped, like one that returns nothing usable (it used to panic in the IsNil
// test of a non-nilable result, e.g. a string).
func TestCaptureDecisionMetadataNonFunctionResultIsSkipped(t *testing.T) {
	a, b := &dNode{id: 1}, &dNode{id: 2}
	for name, g := range map[string]any{
		"string node function": dGraph[*notFuncNode]{nodes: []*notFuncNode{{1}}},
		"string edge function": dGraphWithEdges{nodes: []*dNode{a, b}, edges: []*notFuncEdge{{a, b}}},
	} {
		meta, err := captureDecisionMetadata(reflect.ValueOf(g))
		if err != nil || meta != nil {
			t.Errorf("%s: meta %v err %v, want nil, nil", name, meta, err)
		}
	}
}

// notFuncEdge's CriteriaFunction returns a string.
type notFuncEdge struct{ from, to *dNode }

func (e *notFuncEdge) From() *dNode             { return e.from }
func (e *notFuncEdge) To() *dNode               { return e.to }
func (e *notFuncEdge) Data() int                { return 0 }
func (e *notFuncEdge) CriteriaFunction() string { return "x" }

type dGraphWithEdges struct {
	nodes []*dNode
	edges []*notFuncEdge
}

func (g dGraphWithEdges) Nodes() iter.Seq[*dNode] { return dGraph[*dNode]{nodes: g.nodes}.Nodes() }
func (g dGraphWithEdges) Edges() iter.Seq[*notFuncEdge] {
	return func(yield func(*notFuncEdge) bool) {
		for _, e := range g.edges {
			if !yield(e) {
				return
			}
		}
	}
}
