package graph

// BinaryTreeNodeValue represents a node in a generic binary tree stored as a value
// Uses indices instead of pointers for left/right/parent relationships
type BinaryTreeNodeValue[N any] struct {
	id        int64
	data      N
	parentIdx int // Index of parent node (-1 for root)
	leftIdx   int // Index of left child (-1 if none)
	rightIdx  int // Index of right child (-1 if none)
}

// GenericBinaryTree represents a binary tree structure using value arrays
// Node data type: N (generic)
// Edge data type: E (generic, typically float32 for cost)
type GenericBinaryTree[N any, E any] struct {
	nodes   []BinaryTreeNodeValue[N] // Array of node values
	nodeMap map[int64]int            // ID -> index in nodes array
	nextID  int64
	costMap map[int]map[int]E // parentIdx -> childIdx -> cost
	rootIdx int               // Index of root node (-1 if empty)
}

// NewGenericBinaryTree creates a new generic binary tree with a root node
func NewGenericBinaryTree[N any, E any](rootData N) *GenericBinaryTree[N, E] {
	t := &GenericBinaryTree[N, E]{
		nodes:   make([]BinaryTreeNodeValue[N], 0),
		nodeMap: make(map[int64]int),
		nextID:  1,
		costMap: make(map[int]map[int]E),
		rootIdx: -1,
	}

	// Add root node
	rootIdx := t.addNode(rootData, -1)
	t.rootIdx = rootIdx
	return t
}

// addNode adds a node to the tree and returns its index
func (t *GenericBinaryTree[N, E]) addNode(data N, parentIdx int) int {
	id := t.nextID
	t.nextID++

	node := BinaryTreeNodeValue[N]{
		id:        id,
		data:      data,
		parentIdx: parentIdx,
		leftIdx:   -1,
		rightIdx:  -1,
	}

	idx := len(t.nodes)
	t.nodes = append(t.nodes, node)
	t.nodeMap[id] = idx

	return idx
}

// SetLeft sets the left child of the given node and returns the new node's index
func (t *GenericBinaryTree[N, E]) SetLeft(parentIdx int, data N) int {
	if parentIdx < 0 || parentIdx >= len(t.nodes) {
		return -1
	}

	// Check if left child already exists
	if t.nodes[parentIdx].leftIdx >= 0 {
		// Update existing node's data
		leftIdx := t.nodes[parentIdx].leftIdx
		t.nodes[leftIdx].data = data
		return leftIdx
	}

	// Create new left child
	leftIdx := t.addNode(data, parentIdx)
	t.nodes[parentIdx].leftIdx = leftIdx
	return leftIdx
}

// SetRight sets the right child of the given node and returns the new node's index
func (t *GenericBinaryTree[N, E]) SetRight(parentIdx int, data N) int {
	if parentIdx < 0 || parentIdx >= len(t.nodes) {
		return -1
	}

	// Check if right child already exists
	if t.nodes[parentIdx].rightIdx >= 0 {
		// Update existing node's data
		rightIdx := t.nodes[parentIdx].rightIdx
		t.nodes[rightIdx].data = data
		return rightIdx
	}

	// Create new right child
	rightIdx := t.addNode(data, parentIdx)
	t.nodes[parentIdx].rightIdx = rightIdx
	return rightIdx
}

// Insert inserts a node using the provided binary insertion strategy
func (t *GenericBinaryTree[N, E]) Insert(data N, strategy BinaryInsertionStrategy[N, E]) int {
	if strategy == nil {
		// Default: insert at root as left child if available, else right
		if t.rootIdx < 0 {
			return -1
		}
		if t.nodes[t.rootIdx].leftIdx < 0 {
			return t.SetLeft(t.rootIdx, data)
		}
		return t.SetRight(t.rootIdx, data)
	}

	parentIdx, shouldGoLeft := strategy(t, data, t.rootIdx)
	if parentIdx < 0 {
		return -1
	}

	if shouldGoLeft {
		return t.SetLeft(parentIdx, data)
	}
	return t.SetRight(parentIdx, data)
}

// nodeData represents a node's data and ID for tree rebuilding
type nodeData[N any] struct {
	data N
	id   int64
}

// Balance attempts to balance the binary tree
// Uses a simple approach: rebuild tree from sorted nodes
func (t *GenericBinaryTree[N, E]) Balance(compare ComparisonStrategy[N]) {
	if t.rootIdx < 0 || len(t.nodes) == 0 {
		return
	}

	// Collect all nodes with their data
	var nodes []nodeData[N]
	t.collectNodes(t.rootIdx, &nodes)

	// Sort nodes by data using comparison strategy
	if compare != nil {
		// Simple bubble sort (could be optimized)
		for i := 0; i < len(nodes)-1; i++ {
			for j := i + 1; j < len(nodes); j++ {
				if compare(nodes[i].data, nodes[j].data) > 0 {
					nodes[i], nodes[j] = nodes[j], nodes[i]
				}
			}
		}
	}

	// Rebuild tree as balanced BST
	t.nodes = make([]BinaryTreeNodeValue[N], 0)
	t.nodeMap = make(map[int64]int)
	t.nextID = 1
	t.rootIdx = -1
	t.costMap = make(map[int]map[int]E)

	// Build balanced tree from sorted nodes
	if len(nodes) > 0 {
		t.rootIdx = t.buildBalancedBST(nodes, 0, len(nodes)-1, compare, -1)
	}
}

func (t *GenericBinaryTree[N, E]) collectNodes(nodeIdx int, nodes *[]nodeData[N]) {
	if nodeIdx < 0 || nodeIdx >= len(t.nodes) {
		return
	}

	node := t.nodes[nodeIdx]
	*nodes = append(*nodes, nodeData[N]{data: node.data, id: node.id})

	if node.leftIdx >= 0 {
		t.collectNodes(node.leftIdx, nodes)
	}
	if node.rightIdx >= 0 {
		t.collectNodes(node.rightIdx, nodes)
	}
}

func (t *GenericBinaryTree[N, E]) buildBalancedBST(nodes []nodeData[N], start, end int, compare ComparisonStrategy[N], parentIdx int) int {
	if start > end {
		return -1
	}

	mid := (start + end) / 2
	nodeData := nodes[mid]

	// Create node
	id := t.nextID
	t.nextID++

	node := BinaryTreeNodeValue[N]{
		id:        id,
		data:      nodeData.data,
		parentIdx: parentIdx,
		leftIdx:   -1,
		rightIdx:  -1,
	}

	idx := len(t.nodes)
	t.nodes = append(t.nodes, node)
	t.nodeMap[id] = idx

	// Recursively build left and right subtrees
	leftIdx := t.buildBalancedBST(nodes, start, mid-1, compare, idx)
	rightIdx := t.buildBalancedBST(nodes, mid+1, end, compare, idx)

	// Update node with children indices
	t.nodes[idx].leftIdx = leftIdx
	t.nodes[idx].rightIdx = rightIdx

	// Update parent pointers for children
	if leftIdx >= 0 && leftIdx < len(t.nodes) {
		t.nodes[leftIdx].parentIdx = idx
	}
	if rightIdx >= 0 && rightIdx < len(t.nodes) {
		t.nodes[rightIdx].parentIdx = idx
	}

	return idx
}

// RemoveLeft removes the left child of the given node
func (t *GenericBinaryTree[N, E]) RemoveLeft(parentIdx int) bool {
	if parentIdx < 0 || parentIdx >= len(t.nodes) {
		return false
	}

	leftIdx := t.nodes[parentIdx].leftIdx
	if leftIdx < 0 {
		return false
	}

	// Mark node as removed (set parentIdx to -2)
	t.nodes[leftIdx].parentIdx = -2
	t.nodes[parentIdx].leftIdx = -1

	// Remove from cost map
	if costs, exists := t.costMap[parentIdx]; exists {
		delete(costs, leftIdx)
	}

	return true
}

// RemoveRight removes the right child of the given node
func (t *GenericBinaryTree[N, E]) RemoveRight(parentIdx int) bool {
	if parentIdx < 0 || parentIdx >= len(t.nodes) {
		return false
	}

	rightIdx := t.nodes[parentIdx].rightIdx
	if rightIdx < 0 {
		return false
	}

	// Mark node as removed (set parentIdx to -2)
	t.nodes[rightIdx].parentIdx = -2
	t.nodes[parentIdx].rightIdx = -1

	// Remove from cost map
	if costs, exists := t.costMap[parentIdx]; exists {
		delete(costs, rightIdx)
	}

	return true
}

// SetCost sets the cost for edge from parent to child
func (t *GenericBinaryTree[N, E]) SetCost(parentIdx, childIdx int, cost E) {
	if parentIdx < 0 || parentIdx >= len(t.nodes) ||
		childIdx < 0 || childIdx >= len(t.nodes) {
		return
	}

	if t.costMap[parentIdx] == nil {
		t.costMap[parentIdx] = make(map[int]E)
	}
	t.costMap[parentIdx][childIdx] = cost
}

// GetCost returns the cost for edge from parent to child
func (t *GenericBinaryTree[N, E]) GetCost(parentIdx, childIdx int) (E, bool) {
	if parentIdx < 0 || parentIdx >= len(t.nodes) ||
		childIdx < 0 || childIdx >= len(t.nodes) {
		var zero E
		return zero, false
	}

	if costs, exists := t.costMap[parentIdx]; exists {
		if cost, exists := costs[childIdx]; exists {
			return cost, true
		}
	}
	var zero E
	return zero, false
}

// dataNodeWrapper is defined in tree.go - reuse it here
