// Binary tree queries: root, node count and lookup, paths to the root, depth, height and search by data.

package graph

// RootIdx returns the index of the root node
func (t *GenericBinaryTree[N, E]) RootIdx() int {
	return t.rootIdx
}

// Root returns the root node of the tree, or nil if empty
func (t *GenericBinaryTree[N, E]) Root() Node[N, E] {
	if t.rootIdx < 0 || t.rootIdx >= len(t.nodes) {
		return nil
	}
	return BinaryTreeGraphNode[N, E]{tree: t, idx: t.rootIdx}
}

// NodeCount returns the number of nodes in the tree
func (t *GenericBinaryTree[N, E]) NodeCount() int {
	return len(t.nodes)
}

// GetNode returns the node at the given index
func (t *GenericBinaryTree[N, E]) GetNode(idx int) *BinaryTreeNodeValue[N] {
	if idx < 0 || idx >= len(t.nodes) {
		return nil
	}
	return &t.nodes[idx]
}

// FindPathToRoot returns path from node to root as indices
func (t *GenericBinaryTree[N, E]) FindPathToRoot(nodeIdx int) []int {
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
func (t *GenericBinaryTree[N, E]) GetDepth(nodeIdx int) int {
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
func (t *GenericBinaryTree[N, E]) GetHeight() int {
	if t.rootIdx < 0 {
		return -1
	}
	return t.getHeightRecursive(t.rootIdx)
}

func (t *GenericBinaryTree[N, E]) getHeightRecursive(nodeIdx int) int {
	if nodeIdx < 0 || nodeIdx >= len(t.nodes) {
		return -1
	}

	node := t.nodes[nodeIdx]
	leftHeight := t.getHeightRecursive(node.leftIdx)
	rightHeight := t.getHeightRecursive(node.rightIdx)

	maxChildHeight := leftHeight
	if rightHeight > leftHeight {
		maxChildHeight = rightHeight
	}

	return maxChildHeight + 1
}

// FindNodeByData finds first node with matching data and returns its index
// It compares the data with == (through Node.Equal on a data wrapper); Node.Compare() is not used.
func (t *GenericBinaryTree[N, E]) FindNodeByData(data N) int {
	return t.findNodeRecursive(t.rootIdx, data)
}

func (t *GenericBinaryTree[N, E]) findNodeRecursive(nodeIdx int, data N) int {
	if nodeIdx < 0 || nodeIdx >= len(t.nodes) {
		return -1
	}

	node := BinaryTreeGraphNode[N, E]{
		tree: t,
		idx:  nodeIdx,
	}

	// Create a temporary node with the target data for comparison
	dataNode := &dataNodeWrapper[N, E]{data: data}

	// Compare data values (call Equal on dataNode to use its comparison logic)
	if dataNode.Equal(node) {
		return nodeIdx
	}

	// Search both subtrees (binary tree, not necessarily a BST)
	// Search left subtree
	if t.nodes[nodeIdx].leftIdx >= 0 {
		if found := t.findNodeRecursive(t.nodes[nodeIdx].leftIdx, data); found >= 0 {
			return found
		}
	}

	// Search right subtree
	if t.nodes[nodeIdx].rightIdx >= 0 {
		if found := t.findNodeRecursive(t.nodes[nodeIdx].rightIdx, data); found >= 0 {
			return found
		}
	}

	return -1
}
