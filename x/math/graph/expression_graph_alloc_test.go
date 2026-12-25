package graph

import (
	"testing"

	"github.com/itohio/EasyRobot/internal/graphopt"
)

// reusingData is node data that opts into the reused child map (graphopt.ChildMapReuser); ExpressionNodeData does not.
type reusingData struct{ ExpressionNodeData }

func (reusingData) ReusesChildMap() {}

var _ graphopt.ChildMapReuser = reusingData{}

func plainData(name string) ExpressionNodeData { return ExpressionNodeData{Description: name} }
func optedData(name string) reusingData        { return reusingData{ExpressionNodeData{Description: name}} }

// diamond builds the graph of TestExpressionGraph_Compute: mul(add(x, 2), 3), with mul as the root, on node data made by mk.
func diamond[N any](t *testing.T, mk func(string) N) (g *GenericExpressionGraph[N, float32, float32, float32], mul, add, x Node[N, float32]) {
	t.Helper()
	g = NewGenericExpressionGraph[N, float32, float32, float32]()
	node := func(name string, op ExpressionOp[float32, float32]) Node[N, float32] {
		n, err := g.AddNode(mk(name), op)
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	sum := func(_ float32, c map[int64]float32) (float32, bool) {
		var s float32
		for _, v := range c {
			s += v
		}
		return s, true
	}
	prod := func(_ float32, c map[int64]float32) (float32, bool) {
		p := float32(1)
		for _, v := range c {
			p *= v
		}
		return p, true
	}
	mul = node("mul", prod)
	add = node("add", sum)
	x = node("x", func(in float32, _ map[int64]float32) (float32, bool) { return in, true })
	c2 := node("2", func(float32, map[int64]float32) (float32, bool) { return 2, true })
	c3 := node("3", func(float32, map[int64]float32) (float32, bool) { return 3, true })
	for _, e := range [][2]Node[N, float32]{{add, x}, {add, c2}, {mul, add}, {mul, c3}} {
		if err := g.AddEdge(e[0], e[1], 0); err != nil {
			t.Fatal(err)
		}
	}
	return
}

// TestExpressionGraphComputeAllocations: a Compute of a graph that has not changed since the last one allocates only the slice it
// returns when the graph's node data opts in to the reused child map; a graph that does not opt in is handed a new child map
// per node and call, as ExpressionOp's contract has always said, and allocates for those maps only. Before the plan was kept it
// rebuilt the evaluation order (maps, queues, wrapped nodes and edges, iterator closures) on every call: 149 allocations for
// this 5-node graph with one input, 263 with three.
func TestExpressionGraphComputeAllocations(t *testing.T) {
	defer deadline(t)()
	if raceEnabled {
		t.Skip("allocation counts are not meaningful under -race")
	}
	g, _, _, _ := diamond(t, optedData)
	if r, err := g.Compute(nil, 4); err != nil || r[0] != 18 {
		t.Fatalf("Compute = %v, %v; want [18]", r, err)
	}
	if got := testing.AllocsPerRun(100, func() { _, _ = g.Compute(nil, 4) }); got > 1 {
		t.Errorf("opted in, one input: %v allocations, want at most 1 (the result slice)", got)
	}
	if got := testing.AllocsPerRun(100, func() { _, _ = g.Compute(nil, 1, 2, 3) }); got > 1 {
		t.Errorf("opted in, three inputs: %v allocations, want at most 1", got)
	}

	// not opted in: a new child map per node and input (5 nodes: 5 maps; the two inner nodes' maps also take a bucket) and the
	// result slice. Exactly: 1 + 7 per input (5 maps, and a bucket for each of the two inner nodes' maps).
	p, _, _, _ := diamond(t, plainData)
	_, _ = p.Compute(nil, 4)
	one := testing.AllocsPerRun(100, func() { _, _ = p.Compute(nil, 4) })
	three := testing.AllocsPerRun(100, func() { _, _ = p.Compute(nil, 1, 2, 3) })
	t.Logf("not opted in: %v allocations with one input, %v with three", one, three)
	if one > plainAllocsOneInput || three > plainAllocsThreeInputs {
		t.Errorf("not opted in: %v and %v allocations, want at most %v and %v", one, three, plainAllocsOneInput, plainAllocsThreeInputs)
	}
}

const (
	plainAllocsOneInput    = 8
	plainAllocsThreeInputs = 22
)

// TestExpressionGraphComputeFollowsChanges: what Compute does must not depend on an earlier call. The evaluation order is kept between
// calls, so it must be rebuilt when an edge is added, and an operation changed with SetNodeOpByID must take effect. Run for node data
// that opts in and for data that does not.
func TestExpressionGraphComputeFollowsChanges(t *testing.T) {
	defer deadline(t)()
	t.Run("plain", func(t *testing.T) { followsChanges(t, plainData) })
	t.Run("opted in", func(t *testing.T) { followsChanges(t, optedData) })
}

func followsChanges[N any](t *testing.T, mk func(string) N) {
	g, mul, add, x := diamond(t, mk)
	want := func(start Node[N, float32], in, expect float32) {
		t.Helper()
		r, err := g.Compute(start, in)
		if err != nil || len(r) != 1 || r[0] != expect {
			t.Errorf("Compute(%v, %v) = %v, %v; want [%v]", start, in, r, err, expect)
		}
	}
	// a node of the graph as the start: the nodes Nodes() yields have their edges (the ones AddNode returns are the nodes before
	// they were stored, without edges: Compute starting at one of those evaluates the node alone, as before)
	inGraph := func(id int64) Node[N, float32] {
		for n := range g.Nodes() {
			if n.ID() == id {
				return n
			}
		}
		t.Fatalf("no node %d", id)
		return nil
	}
	want(nil, 4, 18)               // (4+2)*3
	want(inGraph(mul.ID()), 4, 18) // an explicit start gives the same
	want(inGraph(add.ID()), 4, 6)  // a sub-graph
	want(inGraph(x.ID()), 4, 4)    // a leaf
	want(nil, 5, 21)               // the same graph, another input, after the cache is warm
	want(inGraph(add.ID()), 5, 7)  // and a sub-graph again

	// an operation replaced: the order is the same, the result is not
	g.SetNodeOpByID(add.ID(), func(_ float32, c map[int64]float32) (float32, bool) {
		var s float32
		for _, v := range c {
			s += 10 * v
		}
		return s, true
	})
	want(nil, 4, 180) // (10*4 + 10*2) * 3

	// an operation removed: the node cannot be evaluated
	g.SetNodeOpByID(add.ID(), nil)
	if _, err := g.Compute(nil, 4); err == nil {
		t.Error("a node without an operation was evaluated")
	}

	// an edge added: a new child of mul
	g.SetNodeOpByID(add.ID(), func(_ float32, c map[int64]float32) (float32, bool) {
		var s float32
		for _, v := range c {
			s += v
		}
		return s, true
	})
	want(nil, 4, 18)
	c10, err := g.AddNode(mk("10"), func(float32, map[int64]float32) (float32, bool) { return 10, true })
	if err != nil {
		t.Fatal(err)
	}
	if err := g.AddEdge(mul, c10, 0); err != nil {
		t.Fatal(err)
	}
	want(nil, 4, 180) // (4+2)*3*10

	// a node added below x after x has been evaluated: x's value is now its child's
	c7, _ := g.AddNode(mk("7"), func(float32, map[int64]float32) (float32, bool) { return 7, true })
	g.SetNodeOpByID(x.ID(), func(in float32, c map[int64]float32) (float32, bool) {
		for _, v := range c {
			return in + v, true
		}
		return in, true
	})
	if err := g.AddEdge(x, c7, 0); err != nil {
		t.Fatal(err)
	}
	want(nil, 4, 390) // x = 4+7 = 11: (11+2)*3*10
}

// TestExpressionGraphComputeErrors keeps the errors of the cases that cannot be computed.
func TestExpressionGraphComputeErrors(t *testing.T) {
	defer deadline(t)()
	g := NewGenericExpressionGraph[ExpressionNodeData, float32, float32, float32]()
	if _, err := g.Compute(nil, 1); err == nil {
		t.Error("an empty graph computed")
	}
	a, _ := g.AddNode(ExpressionNodeData{Description: "a"}, func(in float32, _ map[int64]float32) (float32, bool) { return in, true })
	b, _ := g.AddNode(ExpressionNodeData{Description: "b"}, func(in float32, _ map[int64]float32) (float32, bool) { return in, false })
	if _, err := g.Compute(nil); err == nil {
		t.Error("no inputs computed")
	}
	if r, err := g.Compute(a, 2); err != nil || r[0] != 2 {
		t.Errorf("a = %v, %v", r, err)
	}
	if _, err := g.Compute(b, 2); err == nil {
		t.Error("an operation that reports failure did not fail the Compute")
	}
	// a cycle is never evaluated
	if err := g.AddEdge(a, b, 0); err != nil {
		t.Fatal(err)
	}
	if err := g.AddEdge(b, a, 0); err != nil {
		t.Fatal(err)
	}
	if _, err := g.Compute(nil, 2); err == nil {
		t.Error("a cycle computed")
	}
}

// TestExpressionGraphComputeFollowsRoot: the plan belongs to the root it was built for.
func TestExpressionGraphComputeFollowsRoot(t *testing.T) {
	defer deadline(t)()
	g, mul, add, _ := diamond(t, optedData)
	for _, c := range []struct {
		root Node[reusingData, float32]
		want float32
	}{{nil, 18}, {add, 6}, {mul, 18}, {add, 6}} {
		if c.root != nil && !g.SetRoot(c.root) {
			t.Fatal("SetRoot failed")
		}
		if r, err := g.Compute(nil, 4); err != nil || r[0] != c.want {
			t.Errorf("root %v: Compute = %v, %v; want [%v]", c.root, r, err, c.want)
		}
	}
}

// TestExpressionGraphComputeConcurrent: Computes from several goroutines share the plan and the pool of working storage, and must
// not see each other's values (run with -race).
func TestExpressionGraphComputeConcurrent(t *testing.T) {
	defer deadline(t)()
	g, _, _, _ := diamond(t, optedData)
	errs := make(chan string, 8)
	done := make(chan struct{})
	for w := 0; w < 8; w++ {
		go func() {
			defer func() { done <- struct{}{} }()
			for i := 0; i < 300; i++ {
				in := float32(w*1000 + i)
				r, err := g.Compute(nil, in, in+1)
				if err != nil || r[0] != (in+2)*3 || r[1] != (in+3)*3 {
					select {
					case errs <- "wrong result":
					default:
					}
					return
				}
			}
		}()
	}
	for w := 0; w < 8; w++ {
		<-done
	}
	select {
	case e := <-errs:
		t.Error(e)
	default:
	}
}
