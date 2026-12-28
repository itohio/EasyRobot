package json

import (
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"reflect"
	"strings"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/graph"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

// Unmarshaller implements JSON-based unmarshalling.
type Unmarshaller struct {
	opts types.Options
}

// NewUnmarshaller creates a new JSON unmarshaller.
func NewUnmarshaller(opts ...types.Option) *Unmarshaller {
	u := &Unmarshaller{
		opts: types.Options{},
	}
	for _, opt := range opts {
		opt.Apply(&u.opts)
	}
	return u
}

// Format returns the format name.
func (u *Unmarshaller) Format() string {
	return "json"
}

// Unmarshal decodes value from JSON format.
func (u *Unmarshaller) Unmarshal(r io.Reader, dst any, opts ...types.Option) error {
	// Apply additional options
	localOpts := u.opts
	for _, opt := range opts {
		opt.Apply(&localOpts)
	}

	decoder := json.NewDecoder(r)

	// Decode jsonValue
	var jv jsonValue
	if err := decoder.Decode(&jv); err != nil {
		return types.NewError("unmarshal", "json", "decoding", err)
	}

	// Get destination type for graph unmarshalling
	var dstType reflect.Type
	if dst != nil {
		dstVal := reflect.ValueOf(dst)
		if dstVal.Kind() == reflect.Ptr && !dstVal.IsNil() {
			dstType = dstVal.Elem().Type()
		}
	}

	// Convert jsonValue to actual value
	value, err := u.jsonToValue(&jv, localOpts, dstType)
	if err != nil {
		return types.NewError("unmarshal", "json", "conversion", err)
	}

	// Assign to dst
	if err := u.assignToDst(dst, value); err != nil {
		return types.NewError("unmarshal", "json", "assignment", err)
	}

	return nil
}

func (u *Unmarshaller) jsonToValue(jv *jsonValue, opts types.Options, dstType reflect.Type) (any, error) {
	if jv == nil {
		return nil, fmt.Errorf("nil jsonValue")
	}

	// Get tensor factory from options, default to tensor.New wrapped
	tensorFactory := opts.TensorFactory
	if tensorFactory == nil {
		tensorFactory = func(dtype tensor.DataType, shape types.Shape) tensor.Tensor {
			return tensor.New(dtype, shape)
		}
	}

	switch jv.Kind {
	case "tensor":
		if jv.Tensor == nil {
			return nil, fmt.Errorf("nil tensor in jsonValue")
		}
		return jsonToTensor(jv.Tensor, opts.DestinationType, tensorFactory)

	case "layer":
		if jv.Layer == nil {
			return nil, fmt.Errorf("nil layer in jsonValue")
		}
		// For layers, we cannot fully reconstruct them without type information
		return *jv.Layer, nil

	case "model":
		if jv.Model == nil {
			return nil, fmt.Errorf("nil model in jsonValue")
		}
		// For models, similar to layers, we cannot fully reconstruct them
		return *jv.Model, nil

	case "graph", "tree", "decision_tree", "expression_graph", "generic":
		if jv.Graph == nil {
			return nil, fmt.Errorf("nil graph in jsonValue")
		}
		return jsonToGraph(jv.Graph, opts, dstType)

	case "slice":
		// For slices, JSON already decoded the data, but we need to convert types
		return convertSliceData(jv.SliceData, jv.SliceType)

	default:
		return nil, fmt.Errorf("unknown jsonValue kind: %s", jv.Kind)
	}
}

func jsonToTensor(jt *jsonTensor, destType tensor.DataType, tensorFactory func(tensor.DataType, types.Shape) tensor.Tensor) (tensor.Tensor, error) {
	if jt == nil || len(jt.Shape) == 0 {
		return nil, fmt.Errorf("invalid tensor data")
	}

	dtype := stringToDtype(jt.DataType)
	shape := types.Shape(jt.Shape)

	// Create tensor
	var t tensor.Tensor
	if destType != 0 {
		// Create with destination type for conversion
		t = tensorFactory(destType, shape)
	} else {
		t = tensorFactory(dtype, shape)
	}

	// Copy data from JSON - need to handle type conversion
	// JSON decodes numbers as float64 by default
	dataSlice, ok := jt.Data.([]any)
	if !ok {
		return nil, fmt.Errorf("tensor data is %T, want a list of numbers", jt.Data)
	}
	if len(dataSlice) != t.Size() {
		return nil, fmt.Errorf("tensor shape %v holds %d elements, data has %d", shape, t.Size(), len(dataSlice))
	}
	for i, v := range dataSlice {
		var val float64
		switch v := v.(type) {
		case float64:
			val = v
		case float32:
			val = float64(v)
		case int:
			val = float64(v)
		case int64:
			val = float64(v)
		default:
			return nil, fmt.Errorf("unsupported data type in JSON: %T", v)
		}
		t.SetAt(val, i)
	}

	return t, nil
}

func convertSliceData(data any, sliceType string) (any, error) {
	// JSON decodes numeric arrays as []any, we need to convert to proper type
	if data == nil {
		return nil, fmt.Errorf("nil slice data")
	}

	anySlice, ok := data.([]any)
	if !ok {
		// Data is already the correct type
		return data, nil
	}

	// Convert based on slice type
	switch sliceType {
	case "[]float32":
		return convertNumbers(anySlice, func(f float64) float32 { return float32(f) })
	case "[]float64":
		return convertNumbers(anySlice, func(f float64) float64 { return f })
	case "[]int":
		return convertNumbers(anySlice, func(f float64) int { return int(f) })
	case "[]int64":
		return convertNumbers(anySlice, func(f float64) int64 { return int64(f) })
	case "[]int32":
		return convertNumbers(anySlice, func(f float64) int32 { return int32(f) })
	case "[]complex64":
		return convertComplex64s(anySlice)
	default:
		return data, nil
	}
}

// convertNumbers converts the entries of s with conv; an entry that is not a number is an error.
func convertNumbers[T any](s []any, conv func(float64) T) ([]T, error) {
	result := make([]T, len(s))
	for i, v := range s {
		f, ok := v.(float64)
		if !ok {
			return nil, fmt.Errorf("slice element %d is %T, want a number", i, v)
		}
		result[i] = conv(f)
	}
	return result, nil
}

// convertComplex64s converts [real, imag] pairs of float64 to complex64. JSON complex numbers are represented as
// [real, imag] pairs; an entry that is not a pair of numbers is an error.
func convertComplex64s(s []any) ([]complex64, error) {
	result := make([]complex64, len(s))
	for i, v := range s {
		pair, ok := v.([]any)
		if !ok || len(pair) != 2 {
			return nil, fmt.Errorf("slice element %d is not a [real, imag] pair", i)
		}
		re, ok := pair[0].(float64)
		if !ok {
			return nil, fmt.Errorf("slice element %d: real part is %T, want a number", i, pair[0])
		}
		im, ok := pair[1].(float64)
		if !ok {
			return nil, fmt.Errorf("slice element %d: imaginary part is %T, want a number", i, pair[1])
		}
		result[i] = complex(float32(re), float32(im))
	}
	return result, nil
}

func (u *Unmarshaller) assignToDst(dst any, value any) error {
	if dst == nil {
		return fmt.Errorf("dst is nil")
	}

	// dst should be a pointer
	dstVal := reflect.ValueOf(dst)
	if dstVal.Kind() != reflect.Ptr {
		return fmt.Errorf("dst must be a pointer, got %s", dstVal.Kind())
	}
	if dstVal.IsNil() {
		return fmt.Errorf("dst is a nil %s", dstVal.Type())
	}

	// Get the element the pointer points to
	dstElem := dstVal.Elem()
	if !dstElem.CanSet() {
		return fmt.Errorf("dst element cannot be set")
	}

	// Set the value
	valueVal := reflect.ValueOf(value)
	if !valueVal.Type().AssignableTo(dstElem.Type()) {
		return fmt.Errorf("cannot assign %s to %s", valueVal.Type(), dstElem.Type())
	}

	dstElem.Set(valueVal)
	return nil
}

// jsonToGraph reconstructs a graph from JSON representation.
// Returns GenericGraph, GenericTree, GenericDecisionTree, or GenericExpressionGraph
// based on the metadata kind or destination type. Unmarshals into Generic* types with any for node and edge data.
func jsonToGraph(jg *jsonGraph, opts types.Options, dstType reflect.Type) (any, error) {
	if jg == nil {
		return nil, fmt.Errorf("nil jsonGraph")
	}

	// First, try to determine type from destination
	if dstType != nil {
		typeName := dstType.String()
		if strings.Contains(typeName, "GenericDecisionTree") {
			return jsonToDecisionTree(jg, opts)
		}
		if strings.Contains(typeName, "GenericExpressionGraph") {
			return jsonToExpressionGraph(jg, opts)
		}
		if strings.Contains(typeName, "GenericTree") {
			return jsonToTree(jg)
		}
	}

	// Fall back to metadata kind
	kind := "graph"
	if jg.Metadata != nil {
		kind = jg.Metadata.Kind
	}

	switch kind {
	case "tree":
		return jsonToTree(jg)
	case "decision_tree":
		return jsonToDecisionTree(jg, opts)
	case "expression_graph":
		return jsonToExpressionGraph(jg, opts)
	default:
		return jsonToGenericGraph(jg)
	}
}

// tempGraphNode is a temporary node implementation for graph reconstruction.
type tempGraphNode[N any, E any] struct {
	id   int64
	data N
}

func (n *tempGraphNode[N, E]) ID() int64 { return n.id }
func (n *tempGraphNode[N, E]) Data() N   { return n.data }
func (n *tempGraphNode[N, E]) Equal(other graph.Node[N, E]) bool {
	if other == nil {
		return false
	}
	return n.id == other.ID()
}
func (n *tempGraphNode[N, E]) Compare(other graph.Node[N, E]) int {
	if other == nil {
		return 1
	}
	if n.id < other.ID() {
		return -1
	}
	if n.id > other.ID() {
		return 1
	}
	return 0
}
func (n *tempGraphNode[N, E]) Neighbors() iter.Seq[graph.Node[N, E]] {
	return func(yield func(graph.Node[N, E]) bool) {}
}
func (n *tempGraphNode[N, E]) Edges() iter.Seq[graph.Edge[N, E]] {
	return func(yield func(graph.Edge[N, E]) bool) {}
}
func (n *tempGraphNode[N, E]) NumNeighbors() int                     { return 0 }
func (n *tempGraphNode[N, E]) Cost(toOther graph.Node[N, E]) float32 { return 0 }

// jsonToGenericGraph reconstructs a GenericGraph[any, any].
func jsonToGenericGraph(jg *jsonGraph) (*graph.GenericGraph[any, any], error) {
	g := graph.NewGenericGraph[any, any]()

	// Create node map for quick lookup (stores the actual nodes from the graph)
	nodeMap := make(map[int64]graph.Node[any, any])

	// Add nodes
	for _, jn := range jg.Nodes {
		tempNode := &tempGraphNode[any, any]{
			id:   jn.ID,
			data: jn.Data,
		}
		if err := g.AddNode(tempNode); err != nil {
			return nil, fmt.Errorf("failed to add node %d: %w", jn.ID, err)
		}
		// Retrieve the actual node from the graph
		for node := range g.Nodes() {
			if node.ID() == jn.ID {
				nodeMap[jn.ID] = node
				break
			}
		}
	}

	// Add edges
	for _, je := range jg.Edges {
		fromNode, okFrom := nodeMap[je.FromID]
		toNode, okTo := nodeMap[je.ToID]
		if !okFrom || !okTo {
			continue // Skip invalid edges
		}

		// Create a temporary edge that implements Edge interface
		tempEdge := &tempGraphEdge[any, any]{
			from: fromNode,
			to:   toNode,
			data: je.Data,
		}
		if err := g.AddEdge(tempEdge); err != nil {
			return nil, fmt.Errorf("failed to add edge %d->%d: %w", je.FromID, je.ToID, err)
		}
	}

	return g, nil
}

// tempGraphEdge is a temporary edge implementation for graph reconstruction.
type tempGraphEdge[N any, E any] struct {
	from graph.Node[N, E]
	to   graph.Node[N, E]
	data E
	id   int64
}

func (e *tempGraphEdge[N, E]) ID() int64 {
	if e.id == 0 {
		e.id = e.from.ID()*1000000 + e.to.ID()
	}
	return e.id
}

func (e *tempGraphEdge[N, E]) From() graph.Node[N, E] { return e.from }
func (e *tempGraphEdge[N, E]) To() graph.Node[N, E]   { return e.to }
func (e *tempGraphEdge[N, E]) Data() E                { return e.data }
func (e *tempGraphEdge[N, E]) Cost() float32 {
	switch v := any(e.data).(type) {
	case float32:
		return v
	case float64:
		return float32(v)
	case int:
		return float32(v)
	case int64:
		return float32(v)
	default:
		return 0
	}
}

// jsonToTree reconstructs a GenericTree[any, any].
func jsonToTree(jg *jsonGraph) (*graph.GenericTree[any, any], error) {
	// If no nodes/edges, return empty tree with default root
	if len(jg.Nodes) == 0 {
		return graph.NewGenericTree[any, any](nil), nil
	}

	// Try to find root from metadata or use first node
	var rootID int64
	if jg.Metadata != nil && jg.Metadata.RootID != 0 {
		rootID = jg.Metadata.RootID
	} else if len(jg.Nodes) > 0 {
		// Use first node as root if no root ID specified
		rootID = jg.Nodes[0].ID
	} else {
		return nil, fmt.Errorf("tree requires at least one node")
	}

	// Find root node
	var rootData any
	for _, jn := range jg.Nodes {
		if jn.ID == rootID {
			rootData = jn.Data
			break
		}
	}
	if rootData == nil {
		// If root not found, use nil
		rootData = nil
	}

	tree := graph.NewGenericTree[any, any](rootData)

	// Create node map
	nodeMap := make(map[int64]int) // ID -> index
	nodeMap[rootID] = tree.RootIdx()

	// Add child nodes (we need to build parent-child relationships from edges)
	// For trees, edges represent parent->child relationships
	for _, je := range jg.Edges {
		parentIdx, ok := nodeMap[je.FromID]
		if !ok {
			// Parent not yet added, find its data
			var parentData any
			for _, jn := range jg.Nodes {
				if jn.ID == je.FromID {
					parentData = jn.Data
					break
				}
			}
			if parentData == nil {
				continue
			}
			// This shouldn't happen in a valid tree, but handle it
			continue
		}

		// Find child data
		var childData any
		for _, jn := range jg.Nodes {
			if jn.ID == je.ToID {
				childData = jn.Data
				break
			}
		}
		if childData == nil {
			continue
		}

		// Add child
		childIdx := tree.AddChild(parentIdx, childData)
		nodeMap[je.ToID] = childIdx

		// Set edge cost if provided
		if je.Data != nil {
			tree.SetCost(parentIdx, childIdx, je.Data)
		}
	}

	return tree, nil
}

// jsonToDecisionTree reconstructs a GenericDecisionTree[any, any, any, any].
// Operations must be registered via options (similar to graph marshaller).
func jsonToDecisionTree(jg *jsonGraph, opts types.Options) (*graph.GenericDecisionTree[any, any, any, any], error) {
	// If no nodes/edges, return empty decision tree with default root
	if len(jg.Nodes) == 0 {
		return graph.NewGenericDecisionTree[any, any, any, any](nil), nil
	}

	// Try to find root from metadata or use first node
	var rootID int64
	if jg.Metadata != nil && jg.Metadata.RootID != 0 {
		rootID = jg.Metadata.RootID
	} else if len(jg.Nodes) > 0 {
		// Use first node as root if no root ID specified
		rootID = jg.Nodes[0].ID
	} else {
		return nil, fmt.Errorf("decision tree requires at least one node")
	}

	// Find root node
	var rootData any
	for _, jn := range jg.Nodes {
		if jn.ID == rootID {
			rootData = jn.Data
			break
		}
	}
	if rootData == nil {
		// If root not found, use nil
		rootData = nil
	}

	dt := graph.NewGenericDecisionTree[any, any, any, any](rootData)

	// Build tree structure first (same as jsonToTree)
	nodeMap := make(map[int64]int)
	nodeMap[rootID] = dt.RootIdx()

	for _, je := range jg.Edges {
		parentIdx, ok := nodeMap[je.FromID]
		if !ok {
			continue
		}

		var childData any
		for _, jn := range jg.Nodes {
			if jn.ID == je.ToID {
				childData = jn.Data
				break
			}
		}
		if childData == nil {
			continue
		}

		childIdx := dt.AddChild(parentIdx, childData)
		nodeMap[je.ToID] = childIdx

		if je.Data != nil {
			dt.SetCost(parentIdx, childIdx, je.Data)
		}
	}

	// Register operations from metadata (if available)
	// Operations should be registered via options similar to graph marshaller
	// For now, we'll leave this as a placeholder - operations need to be
	// registered via reflection-based options similar to graph marshaller

	return dt, nil
}

// jsonToExpressionGraph reconstructs a GenericExpressionGraph[any, any, any, any].
// Operations must be registered via options (similar to graph marshaller).
func jsonToExpressionGraph(jg *jsonGraph, opts types.Options) (*graph.GenericExpressionGraph[any, any, any, any], error) {
	eg := graph.NewGenericExpressionGraph[any, any, any, any]()

	// Create node map
	nodeMap := make(map[int64]graph.Node[any, any])

	// Add nodes
	for _, jn := range jg.Nodes {
		node, err := eg.AddNode(jn.Data, nil) // Operations registered separately
		if err != nil {
			return nil, fmt.Errorf("failed to add node %d: %w", jn.ID, err)
		}
		nodeMap[jn.ID] = node

		// Set as root if it's the expression root
		if jg.Metadata != nil && jg.Metadata.ExpressionRootID == jn.ID {
			eg.SetRoot(node)
		}
	}

	// Add edges
	for _, je := range jg.Edges {
		fromNode, okFrom := nodeMap[je.FromID]
		toNode, okTo := nodeMap[je.ToID]
		if !okFrom || !okTo {
			continue
		}

		var edgeData any
		if je.Data != nil {
			edgeData = je.Data
		}
		if err := eg.AddEdge(fromNode, toNode, edgeData); err != nil {
			return nil, fmt.Errorf("failed to add edge %d->%d: %w", je.FromID, je.ToID, err)
		}
	}

	// Register operations from metadata (if available)
	// Similar to decision tree, operations need to be registered via options

	return eg, nil
}
