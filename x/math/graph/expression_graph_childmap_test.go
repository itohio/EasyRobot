package graph_test

import (
	"maps"
	"reflect"
	"testing"

	"github.com/itohio/EasyRobot/x/math/graph"
)

// plainNode is node data that does not opt in to the reused child map; reusingNode does (graphopt.ChildMapReuser, internal to this module:
// a module outside it cannot).
type plainNode struct{ name string }
type reusingNode struct{ name string }

func (reusingNode) ReusesChildMap() {}

// childMapGraph builds sum(leaf1, leaf2) and returns it with the maps the sum operation was called with and a copy of each as it was.
func childMapGraph[N any](t *testing.T, mk func(string) N) (g *graph.GenericExpressionGraph[N, float32, float32, float32], seen *[]map[int64]float32, snaps *[]map[int64]float32) {
	t.Helper()
	g = graph.NewGenericExpressionGraph[N, float32, float32, float32]()
	seen, snaps = new([]map[int64]float32), new([]map[int64]float32)
	root, err := g.AddNode(mk("sum"), func(_ float32, c map[int64]float32) (float32, bool) {
		*seen = append(*seen, c)
		*snaps = append(*snaps, maps.Clone(c))
		var s float32
		for _, v := range c {
			s += v
		}
		return s, true
	})
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range []float32{1, 2} {
		leaf, err := g.AddNode(mk([]string{"one", "two"}[i]), func(in float32, _ map[int64]float32) (float32, bool) { return v + in, true })
		if err != nil {
			t.Fatal(err)
		}
		if err := g.AddEdge(root, leaf, 0); err != nil {
			t.Fatal(err)
		}
	}
	return g, seen, snaps
}

func mapID(m map[int64]float32) uintptr { return reflect.ValueOf(m).Pointer() }

// TestPlainOperationGetsANewChildMapEveryCall: the contract ExpressionOp has always had. An operation that keeps the map it was
// given finds it as it was, however many times the graph is computed afterwards, and no call is handed a map an earlier one had.
func TestPlainOperationGetsANewChildMapEveryCall(t *testing.T) {
	g, seen, snaps := childMapGraph(t, func(s string) plainNode { return plainNode{s} })
	for _, in := range []float32{0, 10, 20, 30, 40} {
		r, err := g.Compute(nil, in)
		if err != nil || r[0] != 3+2*in {
			t.Fatalf("Compute(%v) = %v, %v; want [%v]", in, r, err, 3+2*in)
		}
	}
	if len(*seen) != 5 {
		t.Fatalf("the operation ran %d times, want 5", len(*seen))
	}
	ids := map[uintptr]bool{}
	for i, m := range *seen {
		if ids[mapID(m)] {
			t.Errorf("call %d was handed a map an earlier call had", i)
		}
		ids[mapID(m)] = true
		if !maps.Equal(m, (*snaps)[i]) {
			t.Errorf("call %d: the map it kept is now %v, it was %v", i, m, (*snaps)[i])
		}
	}
}

// TestOptedInOperationGetsTheReusedChildMap: a node whose data type implements graphopt.ChildMapReuser gets one map for every call.
func TestOptedInOperationGetsTheReusedChildMap(t *testing.T) {
	if raceOn {
		t.Skip("under -race sync.Pool drops items at random: the map is not the same on every call")
	}
	g, seen, _ := childMapGraph(t, func(s string) reusingNode { return reusingNode{s} })
	for _, in := range []float32{0, 10, 20} {
		r, err := g.Compute(nil, in)
		if err != nil || r[0] != 3+2*in {
			t.Fatalf("Compute(%v) = %v, %v; want [%v]", in, r, err, 3+2*in)
		}
	}
	if len(*seen) != 3 {
		t.Fatalf("the operation ran %d times, want 3", len(*seen))
	}
	for i, m := range (*seen)[1:] {
		if mapID(m) != mapID((*seen)[0]) {
			t.Errorf("call %d got a different map than call 0: the reuse is not happening", i+1)
		}
	}
}
