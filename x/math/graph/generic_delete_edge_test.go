package graph

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// edgeTargets returns the destination IDs of every edge leaving n.
func edgeTargets(n Node[int, float32]) []int64 {
	var ids []int64
	for e := range n.Edges() {
		ids = append(ids, e.To().ID())
	}
	return ids
}

func neighborIDs(n Node[int, float32]) []int64 {
	var ids []int64
	for m := range n.Neighbors() {
		ids = append(ids, m.ID())
	}
	return ids
}

// triangle builds A->B, B->C, A->C (edges stored in that order) and returns the nodes.
func triangle(t *testing.T) (g *GenericGraph[int, float32], a, b, c Node[int, float32]) {
	t.Helper()
	g = NewGenericGraph[int, float32]()
	for id := 1; id <= 3; id++ {
		require.NoError(t, g.AddNode(&GenericNode[int, float32]{data: id, id: int64(id), nodeIdx: -1}))
	}
	nodes := map[int64]Node[int, float32]{}
	for n := range g.Nodes() {
		nodes[n.ID()] = n
	}
	a, b, c = nodes[1], nodes[2], nodes[3]
	for _, p := range [][2]Node[int, float32]{{a, b}, {b, c}, {a, c}} {
		require.NoError(t, g.AddEdge(&rrtStarEdge[int]{from: p[0], to: p[1], cost: 1}))
	}
	require.Equal(t, 3, g.NumEdges())
	return g, a, b, c
}

func findEdge(from Node[int, float32], to int64) Edge[int, float32] {
	for e := range from.Edges() {
		if e.To().ID() == to {
			return e
		}
	}
	return nil
}

// Deleting an edge must leave every other node's edge list pointing at its own edges.
func TestGenericGraph_DeleteEdge_KeepsOtherNodesEdges(t *testing.T) {
	g, a, b, c := triangle(t)
	del := findEdge(a, 2)
	require.NotNil(t, del)

	require.NoError(t, g.DeleteEdge(del))

	assert.Equal(t, 2, g.NumEdges())
	assert.Equal(t, []int64{3}, edgeTargets(a), "A keeps only A->C")
	assert.Equal(t, []int64{3}, edgeTargets(b), "B keeps B->C; its edge index must follow the shifted slice")
	assert.Empty(t, edgeTargets(c))
	assert.Equal(t, []int64{3}, neighborIDs(a))
	assert.Equal(t, []int64{3}, neighborIDs(b))
}

// Deleting the edge stored last must not panic and must remove exactly that edge.
func TestGenericGraph_DeleteEdge_LastEdge(t *testing.T) {
	g, a, b, _ := triangle(t)
	del := findEdge(a, 3)
	require.NotNil(t, del)

	require.NotPanics(t, func() { require.NoError(t, g.DeleteEdge(del)) })

	assert.Equal(t, 2, g.NumEdges())
	assert.Equal(t, []int64{2}, edgeTargets(a))
	assert.Equal(t, []int64{3}, edgeTargets(b))
	assert.Equal(t, []int64{2}, neighborIDs(a))
}
