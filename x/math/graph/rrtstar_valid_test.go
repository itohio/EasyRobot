package graph

import (
	"math"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type vnode = GenericNode[vecTypes.Vector, float32]

// rrtScenario is a seeded, obstacle-free 2D RRT* problem on [0,box]^2.
type rrtScenario struct {
	graph       *GenericGraph[vecTypes.Vector, float32]
	rrt         *RRTStar[vecTypes.Vector]
	start, goal *vnode
}

func vdata(n Node[vecTypes.Vector, float32]) vecTypes.Vector { return n.(*vnode).Data() }

func newRRTScenario(seed int64, iters int, radius float32, goal vec.Vector2D, box, tol float32) *rrtScenario {
	g := NewGenericGraph[vecTypes.Vector, float32]()
	rng := rand.New(rand.NewSource(seed))
	sampler := func() Node[vecTypes.Vector, float32] {
		return &vnode{data: vec.Vector2D{rng.Float32() * box, rng.Float32() * box}, nodeIdx: -1}
	}
	goalChecker := func(n, gl Node[vecTypes.Vector, float32]) bool {
		return vdata(n).Distance(vdata(gl)) <= tol
	}
	mk := func(d vec.Vector2D) *vnode {
		n := &vnode{id: g.nextNodeID, data: d, nodeIdx: -1, graph: g}
		g.nextNodeID++
		return n
	}
	s := &rrtScenario{graph: g, start: mk(vec.Vector2D{1, 1}), goal: mk(goal)}
	g.SetCostCalculator(func(a, b Node[vecTypes.Vector, float32]) float32 {
		return vdata(a).Distance(vdata(b))
	})
	s.rrt = NewRRTStar(g, sampler, goalChecker, RRTStarOptions{RewireRadius: radius, MaxIterations: iters, Seed: seed})
	return s
}

// hasEdge reports whether the graph holds an edge a -> b.
func hasEdge(a, b Node[vecTypes.Vector, float32]) bool {
	for e := range a.Edges() {
		if e.To().ID() == b.ID() {
			return true
		}
	}
	return false
}

// A returned path must start at the start node, follow graph edges, end at
// the goal, and cost at least the straight-line distance.
func TestRRTStar_PathIsValid(t *testing.T) {
	for seed := int64(1); seed <= 50; seed++ {
		s := newRRTScenario(seed, 500, 3, vec.Vector2D{9, 9}, 10, 1)
		path := s.rrt.Search(s.start, s.goal)
		require.NotNil(t, path, "seed %d: goal is reachable in free space", seed)
		assert.Equal(t, s.start.ID(), path[0].ID(), "seed %d: path must begin at start", seed)
		assert.Equal(t, s.goal.ID(), path[len(path)-1].ID(), "seed %d: path must end at goal", seed)
		var cost float64
		for i := 0; i+1 < len(path); i++ {
			assert.True(t, hasEdge(path[i], path[i+1]), "seed %d: step %d has no edge", seed, i)
			cost += float64(vdata(path[i]).Distance(vdata(path[i+1])))
		}
		straight := math.Hypot(8, 8)
		assert.GreaterOrEqual(t, cost, straight-1e-3, "seed %d: cost below the straight line", seed)
	}
}

// Search documents a nil path when the goal is not reached within MaxIterations.
func TestRRTStar_UnreachableGoalReturnsNil(t *testing.T) {
	for seed := int64(1); seed <= 20; seed++ {
		s := newRRTScenario(seed, 100, 0, vec.Vector2D{100, 100}, 5, 0.1)
		assert.Nil(t, s.rrt.Search(s.start, s.goal), "seed %d: goal is 100 away from a 5x5 sample box", seed)
	}
}
