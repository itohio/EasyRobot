// Tree queries: root, node count and lookup, paths to the root, depth, height and search by data.

package graph

// RootIdx returns the index of the root node
func (t *GenericTree[N, E]) RootIdx() int {
	return t.rootIdx
}

// Root returns the root node of the tree, or nil if empty
func (t *GenericTree[N, E]) Root() Node[N, E] {
	if t.rootIdx < 0 || t.rootIdx >= len(t.nodes) {
		return nil
	}
	return TreeGraphNode[N, E]{tree: t, idx: t.rootIdx}
}

// NodeCount returns the number of nodes in the tree
func (t *GenericTree[N, E]) NodeCount() int {
	return len(t.nodes)
}

// GetNode returns the node at the given index
func (t *GenericTree[N, E]) GetNode(idx int) *TreeNodeValue[N] {
	if idx < 0 || idx >= len(t.nodes) {
		return nil
	}
	return &t.nodes[idx]
}

// FindPathToRoot returns path from node to root as indices
func (t *GenericTree[N, E]) FindPathToRoot(nodeIdx int) []int {
	if nodeIdx < 0 || nodeIdx >= len(t.nodes) {
		return nil
	}

	var path []int
	current := nodeIdx

	for current >= 0 && current < len(t.nodes) {
		path = append(path, current)
		parentIdx := t.nodes[current].parentIdx
		if parentIdx < 0 {
			break
		}
		current = parentIdx
	}

	return path
}

// GetDepth returns depth of node (distance from root)
func (t *GenericTree[N, E]) GetDepth(nodeIdx int) int {
	if nodeIdx < 0 || nodeIdx >= len(t.nodes) {
		return -1
	}

	depth := 0
	current := nodeIdx

	for current >= 0 && current < len(t.nodes) {
		parentIdx := t.nodes[current].parentIdx
		if parentIdx < 0 {
			break
		}
		depth++
		current = parentIdx
	}

	return depth
}

// GetHeight returns height of tree (max depth from root)
func (t *GenericTree[N, E]) GetHeight() int {
	if t.rootIdx < 0 {
		return -1
	}
	return t.getHeightRecursive(t.rootIdx)
}

func (t *GenericTree[N, E]) getHeightRecursive(nodeIdx int) int {
	if nodeIdx < 0 || nodeIdx >= len(t.nodes) {
		return -1
	}

	node := t.nodes[nodeIdx]
	maxChildHeight := -1

	for _, childIdx := range node.childIdxs {
		childHeight := t.getHeightRecursive(childIdx)
		if childHeight > maxChildHeight {
			maxChildHeight = childHeight
		}
	}

	return maxChildHeight + 1
}

// FindNodeByData finds first node with matching data and returns its index
// It compares the data with == (through Node.Equal on a data wrapper); Node.Compare() is not used.
func (t *GenericTree[N, E]) FindNodeByData(data N) int {
	return t.findNodeRecursive(t.rootIdx, data)
}

func (t *GenericTree[N, E]) findNodeRecursive(nodeIdx int, data N) int {
	if nodeIdx < 0 || nodeIdx >= len(t.nodes) {
		return -1
	}

	node := TreeGraphNode[N, E]{
		tree: t,
		idx:  nodeIdx,
	}

	// Create a temporary node with the target data for comparison
	dataNode := &dataNodeWrapper[N, E]{data: data}

	// Compare data values (call Equal on dataNode: TreeGraphNode.Equal only matches another TreeGraphNode)
	if dataNode.Equal(node) {
		return nodeIdx
	}

	for _, childIdx := range t.nodes[nodeIdx].childIdxs {
		if found := t.findNodeRecursive(childIdx, data); found >= 0 {
			return found
		}
	}

	return -1
}
