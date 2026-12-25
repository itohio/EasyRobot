// Graph iteration over a tree: nodes, edges, neighbours and counts.

package graph

import (
	"iter"
)

// GenericTree implements Graph[N, E] interface
var _ Graph[any, float32] = (*GenericTree[any, float32])(nil)

// Nodes returns an iterator over all nodes in the tree
func (t *GenericTree[N, E]) Nodes() iter.Seq[Node[N, E]] {
	return func(yield func(Node[N, E]) bool) {
		for i := 0; i < len(t.nodes); i++ {
			// Skip removed nodes (parentIdx == -2)
			if t.nodes[i].parentIdx == -2 {
				continue
			}
			node := TreeGraphNode[N, E]{
				tree: t,
				idx:  i,
			}
			if !yield(node) {
				return
			}
		}
	}
}

// Edges returns an iterator over all edges in the tree
func (t *GenericTree[N, E]) Edges() iter.Seq[Edge[N, E]] {
	return func(yield func(Edge[N, E]) bool) {
		for node := range t.Nodes() {
			tn := node.(TreeGraphNode[N, E])
			for edge := range tn.Edges() {
				if !yield(edge) {
					return
				}
			}
		}
	}
}

// Neighbors returns an iterator over neighbors of a given node
func (t *GenericTree[N, E]) Neighbors(n Node[N, E]) iter.Seq[Node[N, E]] {
	return n.Neighbors()
}

// NumNodes returns the total number of nodes in the tree
func (t *GenericTree[N, E]) NumNodes() int {
	count := 0
	for i := 0; i < len(t.nodes); i++ {
		// Skip removed nodes (parentIdx == -2)
		if t.nodes[i].parentIdx != -2 {
			count++
		}
	}
	return count
}

// NumEdges returns the total number of edges in the tree
func (t *GenericTree[N, E]) NumEdges() int {
	count := 0
	for i := 0; i < len(t.nodes); i++ {
		// Skip removed nodes
		if t.nodes[i].parentIdx == -2 {
			continue
		}
		// Count children (each child is an edge)
		count += len(t.nodes[i].childIdxs)
	}
	return count
}
