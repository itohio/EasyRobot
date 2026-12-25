// Graph capture through the public graph API: graph and tree types, reflection dispatch.

package json

import (
	"reflect"
	"strings"

	"github.com/itohio/EasyRobot/x/math/graph"
)

// graphToJSON converts a graph to JSON representation.
func graphToJSON(value any) (*jsonGraph, error) {
	// Use reflection for all graph types since Go doesn't have covariance
	return captureGraphViaReflection(value)
}

func captureGraphViaReflection(value any) (*jsonGraph, error) {
	// Try various GenericGraph concrete types
	switch g := value.(type) {
	case *graph.GenericGraph[any, any]:
		return captureGenericGraphPublicAPI(g)
	case *graph.GenericGraph[string, float32]:
		return captureGenericGraphStringFloat32(g)
	case *graph.GenericTree[any, any]:
		return captureGenericTreePublicAPI(g)
	case *graph.GenericTree[string, float32]:
		return captureGenericTreeFromGraph(g)
	}

	// Try to handle GenericTree, GenericDecisionTree, GenericExpressionGraph via reflection
	val := reflect.ValueOf(value)
	if val.Kind() == reflect.Ptr {
		val = val.Elem()
	}

	typeName := val.Type().String()

	// Check for tree types first (they don't contain "GenericGraph" in name)
	if strings.Contains(typeName, "GenericTree") && !strings.Contains(typeName, "DecisionTree") && !strings.Contains(typeName, "ExpressionGraph") {
		// Try type assertion to Graph interface first
		if treeGraph, ok := value.(graph.Graph[any, any]); ok {
			return captureGenericTreePublicAPI(treeGraph.(*graph.GenericTree[any, any]))
		}
		// Try with the actual generic types
		if treeGraph, ok := value.(graph.Graph[string, float32]); ok {
			return captureGenericTreeFromGraph(treeGraph)
		}
		return captureGenericTreeViaReflection(value)
	}
	if strings.Contains(typeName, "GenericDecisionTree") {
		return captureGenericDecisionTreeViaReflection(value)
	}
	if strings.Contains(typeName, "GenericExpressionGraph") {
		return captureGenericExpressionGraphViaReflection(value)
	}

	if strings.Contains(typeName, "GenericGraph") {
		// This is some form of GenericGraph, try to extract data
		return captureGenericGraphViaReflection(value)
	}

	// Fallback: capture metadata only
	metadata, err := captureGraphMetadata(value)
	if err != nil {
		return nil, err
	}

	return &jsonGraph{
		Nodes:    []jsonGraphNode{},
		Edges:    []jsonGraphEdge{},
		Metadata: metadata,
	}, nil
}

func captureGenericGraphStringFloat32(g *graph.GenericGraph[string, float32]) (*jsonGraph, error) {
	nodes := make([]jsonGraphNode, 0)
	edges := make([]jsonGraphEdge, 0)

	// Capture nodes using public API
	for node := range g.Nodes() {
		if node != nil {
			nodes = append(nodes, jsonGraphNode{
				ID:   node.ID(),
				Data: node.Data(),
			})
		}
	}

	// Capture edges using public API
	for edge := range g.Edges() {
		if edge != nil {
			from := edge.From()
			to := edge.To()
			if from != nil && to != nil {
				edges = append(edges, jsonGraphEdge{
					FromID: from.ID(),
					ToID:   to.ID(),
					Data:   edge.Data(),
				})
			}
		}
	}

	metadata, err := captureGraphMetadata(g)
	if err != nil {
		return nil, err
	}

	return &jsonGraph{
		Nodes:    nodes,
		Edges:    edges,
		Metadata: metadata,
	}, nil
}

func captureGenericGraphPublicAPI(g *graph.GenericGraph[any, any]) (*jsonGraph, error) {
	nodes := make([]jsonGraphNode, 0)
	edges := make([]jsonGraphEdge, 0)

	// Capture nodes using public API
	for node := range g.Nodes() {
		if node != nil {
			nodes = append(nodes, jsonGraphNode{
				ID:   node.ID(),
				Data: node.Data(),
			})
		}
	}

	// Capture edges using public API
	for edge := range g.Edges() {
		if edge != nil {
			from := edge.From()
			to := edge.To()
			if from != nil && to != nil {
				edges = append(edges, jsonGraphEdge{
					FromID: from.ID(),
					ToID:   to.ID(),
					Data:   edge.Data(),
				})
			}
		}
	}

	metadata, err := captureGraphMetadata(g)
	if err != nil {
		return nil, err
	}

	return &jsonGraph{
		Nodes:    nodes,
		Edges:    edges,
		Metadata: metadata,
	}, nil
}

func captureGenericTreePublicAPI(t *graph.GenericTree[any, any]) (*jsonGraph, error) {
	nodes := make([]jsonGraphNode, 0)
	edges := make([]jsonGraphEdge, 0)

	// Capture nodes using public API
	for node := range t.Nodes() {
		if node != nil {
			nodes = append(nodes, jsonGraphNode{
				ID:   node.ID(),
				Data: node.Data(),
			})
		}
	}

	// Capture edges using public API
	for edge := range t.Edges() {
		if edge != nil {
			from := edge.From()
			to := edge.To()
			if from != nil && to != nil {
				edges = append(edges, jsonGraphEdge{
					FromID: from.ID(),
					ToID:   to.ID(),
					Data:   edge.Data(),
				})
			}
		}
	}

	metadata, err := captureGraphMetadata(t)
	if err != nil {
		return nil, err
	}
	// Ensure metadata kind is "tree"
	if metadata != nil {
		metadata.Kind = "tree"
		// Set root ID from tree
		if root := t.Root(); root != nil {
			metadata.RootID = root.ID()
		}
	}

	return &jsonGraph{
		Nodes:    nodes,
		Edges:    edges,
		Metadata: metadata,
	}, nil
}

// captureGenericTreeFromGraph captures a tree from a Graph interface (for generic types like [string, float32])
func captureGenericTreeFromGraph(t graph.Graph[string, float32]) (*jsonGraph, error) {
	nodes := make([]jsonGraphNode, 0)
	edges := make([]jsonGraphEdge, 0)

	// Capture nodes using public API
	for node := range t.Nodes() {
		if node != nil {
			nodes = append(nodes, jsonGraphNode{
				ID:   node.ID(),
				Data: node.Data(),
			})
		}
	}

	// Capture edges using public API
	for edge := range t.Edges() {
		if edge != nil {
			from := edge.From()
			to := edge.To()
			if from != nil && to != nil {
				edges = append(edges, jsonGraphEdge{
					FromID: from.ID(),
					ToID:   to.ID(),
					Data:   edge.Data(),
				})
			}
		}
	}

	metadata, err := captureGraphMetadata(t)
	if err != nil {
		return nil, err
	}
	// Ensure metadata kind is "tree"
	if metadata != nil {
		metadata.Kind = "tree"
		// Try to get root ID if it's a tree
		if tree, ok := t.(interface {
			Root() graph.Node[string, float32]
		}); ok {
			if root := tree.Root(); root != nil {
				metadata.RootID = root.ID()
			}
		}
	}

	return &jsonGraph{
		Nodes:    nodes,
		Edges:    edges,
		Metadata: metadata,
	}, nil
}
