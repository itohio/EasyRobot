package graph

// TreeNodeValue represents a node in a generic tree stored as a value
// Uses indices instead of pointers for parent/child relationships
type TreeNodeValue[N any] struct {
	id        int64
	data      N
	parentIdx int   // Index of parent node (-1 for root)
	childIdxs []int // Indices of child nodes
}

// GenericTree represents a hierarchical tree structure using value arrays
// Node data type: N (generic)
// Edge data type: E (generic, typically float32 for cost)
type GenericTree[N any, E any] struct {
	nodes   []TreeNodeValue[N] // Array of node values
	nodeMap map[int64]int      // ID -> index in nodes array
	nextID  int64
	costMap map[int]map[int]E // parentIdx -> childIdx -> cost
	rootIdx int               // Index of root node (-1 if empty)
}

// NewGenericTree creates a new generic tree with a root node
func NewGenericTree[N any, E any](rootData N) *GenericTree[N, E] {
	t := &GenericTree[N, E]{
		nodes:   make([]TreeNodeValue[N], 0),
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
func (t *GenericTree[N, E]) addNode(data N, parentIdx int) int {
	id := t.nextID
	t.nextID++

	node := TreeNodeValue[N]{
		id:        id,
		data:      data,
		parentIdx: parentIdx,
		childIdxs: make([]int, 0),
	}

	idx := len(t.nodes)
	t.nodes = append(t.nodes, node)
	t.nodeMap[id] = idx

	// Update parent's child list
	if parentIdx >= 0 && parentIdx < len(t.nodes) {
		t.nodes[parentIdx].childIdxs = append(t.nodes[parentIdx].childIdxs, idx)
	}

	return idx
}

// AddChild adds a child node to the given parent and returns the new node's index
func (t *GenericTree[N, E]) AddChild(parentIdx int, childData N) int {
	if parentIdx < 0 || parentIdx >= len(t.nodes) {
		return -1
	}
	return t.addNode(childData, parentIdx)
}

// AddChildAtPosition adds a child node at a specific position in the parent's child list.
// position: 0 = first child, 1 = second child, etc. Use -1 to append at end.
// Returns the new node's index, or -1 on error.
func (t *GenericTree[N, E]) AddChildAtPosition(parentIdx int, childData N, position int) int {
	if parentIdx < 0 || parentIdx >= len(t.nodes) {
		return -1
	}

	childIdx := t.addNode(childData, parentIdx)
	if childIdx < 0 {
		return -1
	}

	parent := &t.nodes[parentIdx]
	if position < 0 || position >= len(parent.childIdxs) {
		// Append at end (already done by addNode)
		return childIdx
	}

	// Insert at specific position
	// Remove from end (where addNode added it)
	parent.childIdxs = parent.childIdxs[:len(parent.childIdxs)-1]
	// Insert at desired position
	parent.childIdxs = append(parent.childIdxs[:position], append([]int{childIdx}, parent.childIdxs[position:]...)...)

	return childIdx
}

// ReorderChildren changes the order of children for a given parent node.
// newOrder: slice of child indices in the desired order.
// Returns true if reordering succeeded, false otherwise.
func (t *GenericTree[N, E]) ReorderChildren(parentIdx int, newOrder []int) bool {
	if parentIdx < 0 || parentIdx >= len(t.nodes) {
		return false
	}

	parent := &t.nodes[parentIdx]

	// Validate that all indices in newOrder are valid children
	childSet := make(map[int]bool)
	for _, childIdx := range parent.childIdxs {
		childSet[childIdx] = true
	}

	for _, idx := range newOrder {
		if !childSet[idx] {
			return false // Invalid child index
		}
		if idx < 0 || idx >= len(t.nodes) {
			return false // Index out of bounds
		}
	}

	// Validate that all children are included
	if len(newOrder) != len(parent.childIdxs) {
		return false // Missing or extra children
	}

	// Update child order
	parent.childIdxs = make([]int, len(newOrder))
	copy(parent.childIdxs, newOrder)

	return true
}

// SwapChildren swaps two children at given positions.
// Returns true if swap succeeded, false otherwise.
func (t *GenericTree[N, E]) SwapChildren(parentIdx int, pos1, pos2 int) bool {
	if parentIdx < 0 || parentIdx >= len(t.nodes) {
		return false
	}

	parent := &t.nodes[parentIdx]
	if pos1 < 0 || pos1 >= len(parent.childIdxs) ||
		pos2 < 0 || pos2 >= len(parent.childIdxs) {
		return false
	}

	parent.childIdxs[pos1], parent.childIdxs[pos2] = parent.childIdxs[pos2], parent.childIdxs[pos1]
	return true
}

// Insert inserts a node using the provided insertion strategy
func (t *GenericTree[N, E]) Insert(data N, strategy InsertionStrategy[N, E]) int {
	if strategy == nil {
		// Default: insert at root
		if t.rootIdx < 0 {
			return -1
		}
		return t.AddChild(t.rootIdx, data)
	}

	parentIdx := strategy(t, data, t.rootIdx)
	if parentIdx < 0 {
		return -1
	}
	return t.AddChild(parentIdx, data)
}

// countDescendants counts the number of descendants of a node (including the node itself)
func (t *GenericTree[N, E]) countDescendants(nodeIdx int) int {
	if nodeIdx < 0 || nodeIdx >= len(t.nodes) {
		return 0
	}

	count := 1 // Count this node
	for _, childIdx := range t.nodes[nodeIdx].childIdxs {
		count += t.countDescendants(childIdx)
	}
	return count
}

// Balance attempts to balance the tree by redistributing nodes.
// This reorders children so that subtrees with fewer nodes come first,
// helping to balance the tree structure.
func (t *GenericTree[N, E]) Balance() {
	if t.rootIdx < 0 {
		return
	}
	t.balanceRecursive(t.rootIdx)
}

func (t *GenericTree[N, E]) balanceRecursive(nodeIdx int) {
	if nodeIdx < 0 || nodeIdx >= len(t.nodes) {
		return
	}

	node := &t.nodes[nodeIdx]
	if len(node.childIdxs) <= 1 {
		// Already balanced or no children
		return
	}

	// Count descendants for each child and sort by count (ascending)
	type childInfo struct {
		idx   int
		count int
	}
	children := make([]childInfo, len(node.childIdxs))
	for i, childIdx := range node.childIdxs {
		count := t.countDescendants(childIdx)
		children[i] = childInfo{idx: childIdx, count: count}
	}

	// Sort by count (ascending) - smaller subtrees first
	for i := 0; i < len(children)-1; i++ {
		for j := i + 1; j < len(children); j++ {
			if children[i].count > children[j].count {
				children[i], children[j] = children[j], children[i]
			}
		}
	}

	// Reorder children based on sorted order
	newOrder := make([]int, len(children))
	for i, info := range children {
		newOrder[i] = info.idx
	}
	t.ReorderChildren(nodeIdx, newOrder)

	// Recursively balance children
	for _, childIdx := range node.childIdxs {
		t.balanceRecursive(childIdx)
	}
}

// RemoveChild removes a child node from the given parent
func (t *GenericTree[N, E]) RemoveChild(parentIdx, childIdx int) bool {
	if parentIdx < 0 || parentIdx >= len(t.nodes) ||
		childIdx < 0 || childIdx >= len(t.nodes) {
		return false
	}

	// Check if child belongs to parent
	parent := &t.nodes[parentIdx]
	found := false
	for i, cIdx := range parent.childIdxs {
		if cIdx == childIdx {
			parent.childIdxs = append(parent.childIdxs[:i], parent.childIdxs[i+1:]...)
			found = true
			break
		}
	}

	if !found {
		return false
	}

	// Mark node as removed (set parentIdx to -2 to indicate removed)
	t.nodes[childIdx].parentIdx = -2

	// Remove from cost map
	if costs, exists := t.costMap[parentIdx]; exists {
		delete(costs, childIdx)
	}

	return true
}

// SetCost sets the cost for edge from parent to child
func (t *GenericTree[N, E]) SetCost(parentIdx, childIdx int, cost E) {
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
func (t *GenericTree[N, E]) GetCost(parentIdx, childIdx int) (E, bool) {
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
