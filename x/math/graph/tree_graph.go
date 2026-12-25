// TreeGraphNode and TreeGraphEdge: the Graph view of a tree.

package graph

import (
	"iter"
)

// TreeGraphNode implements Node[N, E] for GenericTree
type TreeGraphNode[N any, E any] struct {
	tree *GenericTree[N, E]
	idx  int
}

// ID returns a unique identifier for this node
func (n TreeGraphNode[N, E]) ID() int64 {
	if n.tree == nil || n.idx < 0 || n.idx >= len(n.tree.nodes) {
		return 0
	}
	return n.tree.nodes[n.idx].id
}

// Equal implements Comparable[N, E]
func (n TreeGraphNode[N, E]) Equal(other Node[N, E]) bool {
	if other == nil {
		return false
	}
	o, ok := other.(TreeGraphNode[N, E])
	if !ok {
		return false
	}
	return n.tree == o.tree && n.idx == o.idx
}

// Compare implements Comparable[N, E]
func (n TreeGraphNode[N, E]) Compare(other Node[N, E]) int {
	if other == nil {
		return 1
	}
	o, ok := other.(TreeGraphNode[N, E])
	if !ok {
		return 0 // Can't compare different node types
	}
	if n.tree != o.tree {
		return 0 // Can't compare nodes from different trees
	}
	// Compare by index
	if n.idx < o.idx {
		return -1
	}
	if n.idx > o.idx {
		return 1
	}
	return 0
}

// Data returns the node's data
func (n TreeGraphNode[N, E]) Data() N {
	if n.tree == nil || n.idx < 0 || n.idx >= len(n.tree.nodes) {
		var zero N
		return zero
	}
	return n.tree.nodes[n.idx].data
}

// Neighbors returns an iterator over neighboring nodes (children)
func (n TreeGraphNode[N, E]) Neighbors() iter.Seq[Node[N, E]] {
	return func(yield func(Node[N, E]) bool) {
		if n.tree == nil || n.idx < 0 || n.idx >= len(n.tree.nodes) {
			return
		}

		node := n.tree.nodes[n.idx]
		for _, childIdx := range node.childIdxs {
			if childIdx >= 0 && childIdx < len(n.tree.nodes) {
				neighbor := TreeGraphNode[N, E]{
					tree: n.tree,
					idx:  childIdx,
				}
				if !yield(neighbor) {
					return
				}
			}
		}
	}
}

// NumNeighbors returns the number of neighboring nodes (children)
func (n TreeGraphNode[N, E]) NumNeighbors() int {
	if n.tree == nil || n.idx < 0 || n.idx >= len(n.tree.nodes) {
		return 0
	}
	node := n.tree.nodes[n.idx]
	count := 0
	for _, childIdx := range node.childIdxs {
		if childIdx >= 0 && childIdx < len(n.tree.nodes) {
			count++
		}
	}
	return count
}

// Edges returns an iterator over edges from this node
func (n TreeGraphNode[N, E]) Edges() iter.Seq[Edge[N, E]] {
	return func(yield func(Edge[N, E]) bool) {
		if n.tree == nil || n.idx < 0 || n.idx >= len(n.tree.nodes) {
			return
		}

		node := n.tree.nodes[n.idx]
		for _, childIdx := range node.childIdxs {
			if childIdx >= 0 && childIdx < len(n.tree.nodes) {
				toNode := TreeGraphNode[N, E]{
					tree: n.tree,
					idx:  childIdx,
				}
				var cost E
				if c, ok := n.tree.GetCost(n.idx, childIdx); ok {
					cost = c
				} else {
					// Default cost (for float32, this would be 1.0)
					var zero E
					var one E
					if any(zero) == float32(0) {
						one = any(float32(1.0)).(E)
					}
					cost = one
				}

				edge := TreeGraphEdge[N, E]{
					from: n,
					to:   toNode,
					data: cost,
				}
				if !yield(edge) {
					return
				}
			}
		}
	}
}

// Cost calculates the cost from this node to another node
func (n TreeGraphNode[N, E]) Cost(toOther Node[N, E]) float32 {
	if toOther == nil || n.tree == nil {
		return 0
	}
	to, ok := toOther.(TreeGraphNode[N, E])
	if !ok || n.tree != to.tree {
		return 0
	}
	// Find edge from this node to the other node
	for edge := range n.Edges() {
		if edge.To().ID() == toOther.ID() {
			return edge.Cost()
		}
	}
	return 0
}

// TreeGraphEdge implements Edge[N, E] for GenericTree
type TreeGraphEdge[N any, E any] struct {
	from TreeGraphNode[N, E]
	to   TreeGraphNode[N, E]
	data E
	id   int64
}

// ID returns a unique identifier for this edge
func (e TreeGraphEdge[N, E]) ID() int64 {
	return e.from.ID()*1000000 + e.to.ID()
}

// From returns the source node
func (e TreeGraphEdge[N, E]) From() Node[N, E] {
	return e.from
}

// To returns the destination node
func (e TreeGraphEdge[N, E]) To() Node[N, E] {
	return e.to
}

// Data returns the edge's data
func (e TreeGraphEdge[N, E]) Data() E {
	return e.data
}

// Cost returns the cost/weight of this edge
func (e TreeGraphEdge[N, E]) Cost() float32 {
	// Try to convert E to float32
	switch v := any(e.data).(type) {
	case float32:
		return v
	case float64:
		return float32(v)
	case int:
		return float32(v)
	case int32:
		return float32(v)
	case int64:
		return float32(v)
	}
	return 1.0 // Default cost
}
