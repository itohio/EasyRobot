// Graph iteration over a binary tree: nodes, edges, neighbours and counts.

package graph

import (
	"iter"
)

// GenericBinaryTree implements Graph[N, E] interface
var _ Graph[any, float32] = (*GenericBinaryTree[any, float32])(nil)

// Nodes returns an iterator over all nodes in the binary tree
func (t *GenericBinaryTree[N, E]) Nodes() iter.Seq[Node[N, E]] {
	return func(yield func(Node[N, E]) bool) {
		for i := 0; i < len(t.nodes); i++ {
			// Skip removed nodes (parentIdx == -2)
			if t.nodes[i].parentIdx == -2 {
				continue
			}
			node := BinaryTreeGraphNode[N, E]{
				tree: t,
				idx:  i,
			}
			if !yield(node) {
				return
			}
		}
	}
}

// Edges returns an iterator over all edges in the binary tree
func (t *GenericBinaryTree[N, E]) Edges() iter.Seq[Edge[N, E]] {
	return func(yield func(Edge[N, E]) bool) {
		for node := range t.Nodes() {
			btn := node.(BinaryTreeGraphNode[N, E])
			for edge := range btn.Edges() {
				if !yield(edge) {
					return
				}
			}
		}
	}
}

// Neighbors returns an iterator over neighbors of a given node
func (t *GenericBinaryTree[N, E]) Neighbors(n Node[N, E]) iter.Seq[Node[N, E]] {
	return n.Neighbors()
}

// NumNodes returns the total number of nodes in the binary tree
func (t *GenericBinaryTree[N, E]) NumNodes() int {
	count := 0
	for i := 0; i < len(t.nodes); i++ {
		// Skip removed nodes (parentIdx == -2)
		if t.nodes[i].parentIdx != -2 {
			count++
		}
	}
	return count
}

// NumEdges returns the total number of edges in the binary tree
func (t *GenericBinaryTree[N, E]) NumEdges() int {
	count := 0
	for i := 0; i < len(t.nodes); i++ {
		// Skip removed nodes
		if t.nodes[i].parentIdx == -2 {
			continue
		}
		// Count left and right children (each is an edge)
		if t.nodes[i].leftIdx >= 0 && t.nodes[i].leftIdx < len(t.nodes) {
			count++
		}
		if t.nodes[i].rightIdx >= 0 && t.nodes[i].rightIdx < len(t.nodes) {
			count++
		}
	}
	return count
}
