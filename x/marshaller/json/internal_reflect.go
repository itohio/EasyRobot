// Graph capture through reflection: Nodes and Edges iterators, nodes, edges and their data.

package json

import (
	"reflect"
)

func captureGenericGraphViaReflection(value any) (*jsonGraph, error) {
	// For GenericGraph[T, U] where T, U are not any, we need reflection
	// Use the same approach as captureGenericTreeViaReflection
	val := reflect.ValueOf(value)
	if val.Kind() == reflect.Ptr {
		val = val.Elem()
		value = val.Addr().Interface()
		val = reflect.ValueOf(value)
	}

	nodes := reflectedNodes(val)
	edges := reflectedEdges(val)

	metadata, err := captureGraphMetadata(value)
	if err != nil {
		return nil, err
	}

	return &jsonGraph{
		Nodes:    nodes,
		Edges:    edges,
		Metadata: metadata,
	}, nil
}

func captureGenericTreeViaReflection(value any) (*jsonGraph, error) {
	// A tree is captured like a graph through its Nodes() and Edges()
	g, err := captureGenericGraphViaReflection(value)
	if err != nil {
		return nil, err
	}
	// Ensure metadata kind is "tree"
	if g.Metadata != nil {
		g.Metadata.Kind = "tree"
	}
	return g, nil
}

// reflectedSeq calls the iterator method (Nodes or Edges) of val and
// collects what it yields; the zero Value when val has no such method, or it does not
// return a one-argument iterator function.
func reflectedSeq(val reflect.Value, method string) reflect.Value {
	m := val.MethodByName(method)
	if !m.IsValid() {
		return reflect.Value{}
	}
	// The method returns iter.Seq[...] which is a function
	seqFunc := m.Call(nil)[0]
	if seqFunc.Kind() != reflect.Func {
		return reflect.Value{}
	}
	// Get the yield function type from the iterator function signature
	seqFuncType := seqFunc.Type()
	if seqFuncType.NumIn() != 1 {
		return reflect.Value{}
	}
	yieldType := seqFuncType.In(0)
	// Create a yield function that matches the iterator's expected type
	items := reflect.MakeSlice(reflect.SliceOf(reflect.TypeOf((*any)(nil)).Elem()), 0, 0)
	yieldFunc := reflect.MakeFunc(
		yieldType,
		func(args []reflect.Value) []reflect.Value {
			if len(args) > 0 && !args[0].IsNil() {
				items = reflect.Append(items, args[0])
			}
			return []reflect.Value{reflect.ValueOf(true)}
		},
	)
	seqFunc.Call([]reflect.Value{yieldFunc})
	return items
}

// reflectedNodes converts the nodes val yields through Nodes() to
// jsonGraphNodes; a node without an ID method is skipped.
func reflectedNodes(val reflect.Value) []jsonGraphNode {
	nodes := make([]jsonGraphNode, 0)
	nodeSlice := reflectedSeq(val, "Nodes")
	if !nodeSlice.IsValid() {
		return nodes
	}
	for i := 0; i < nodeSlice.Len(); i++ {
		node := nodeSlice.Index(i).Interface()
		nodeVal := reflect.ValueOf(node)
		if idMethod := nodeVal.MethodByName("ID"); idMethod.IsValid() {
			idResults := idMethod.Call(nil)
			if len(idResults) > 0 {
				nodes = append(nodes, jsonGraphNode{
					ID:   idResults[0].Int(),
					Data: getNodeData(node),
				})
			}
		}
	}
	return nodes
}

// reflectedEdges converts the edges val yields through Edges() to
// jsonGraphEdges; an edge without From and To methods is skipped.
func reflectedEdges(val reflect.Value) []jsonGraphEdge {
	edges := make([]jsonGraphEdge, 0)
	edgeSlice := reflectedSeq(val, "Edges")
	if !edgeSlice.IsValid() {
		return edges
	}
	for i := 0; i < edgeSlice.Len(); i++ {
		edge := edgeSlice.Index(i).Interface()
		edgeVal := reflect.ValueOf(edge)
		fromMethod := edgeVal.MethodByName("From")
		toMethod := edgeVal.MethodByName("To")
		if fromMethod.IsValid() && toMethod.IsValid() {
			fromNode := fromMethod.Call(nil)[0].Interface()
			toNode := toMethod.Call(nil)[0].Interface()
			fromID := reflect.ValueOf(fromNode).MethodByName("ID").Call(nil)[0].Int()
			toID := reflect.ValueOf(toNode).MethodByName("ID").Call(nil)[0].Int()
			edges = append(edges, jsonGraphEdge{
				FromID: fromID,
				ToID:   toID,
				Data:   getEdgeData(edge),
			})
		}
	}
	return edges
}

func captureGenericDecisionTreeViaReflection(value any) (*jsonGraph, error) {
	// Similar to GenericTree but for decision trees
	return captureGenericTreeViaReflection(value)
}

func captureGenericExpressionGraphViaReflection(value any) (*jsonGraph, error) {
	// Similar to GenericGraph but for expression graphs
	// Try to use it as a Graph interface
	return captureGenericGraphViaReflection(value)
}

func getNodeData(node any) any {
	if node == nil {
		return nil
	}
	val := reflect.ValueOf(node)
	dataMethod := val.MethodByName("Data")
	if dataMethod.IsValid() {
		results := dataMethod.Call(nil)
		if len(results) > 0 {
			return results[0].Interface()
		}
	}
	return nil
}

func getEdgeData(edge any) any {
	if edge == nil {
		return nil
	}
	val := reflect.ValueOf(edge)
	dataMethod := val.MethodByName("Data")
	if dataMethod.IsValid() {
		results := dataMethod.Call(nil)
		if len(results) > 0 {
			return results[0].Interface()
		}
	}
	return nil
}
