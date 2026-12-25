// Package graphopt holds the opt-in interfaces between x/math/graph and the packages of this module that build graphs on it.
// It is internal: a module outside this one cannot import it, so it cannot opt in, and the public contract of x/math/graph
// stays what its documentation says for every graph it builds.
package graphopt

// ChildMapReuser is implemented by the node data type (the N of a graph.GenericExpressionGraph) of a graph whose expression
// operations promise not to keep the map of child outputs they are called with, after they return. The graph then hands every
// operation of such a node the same map, emptied and refilled for each call, instead of a new one: no allocation per node and
// per evaluation. A graph whose node data type does not implement it keeps the contract ExpressionOp documents, a new map for
// every call, which an operation may keep.
//
// The method has no work to do; it only marks the type. It is looked up once per node, when the graph works out its evaluation
// plan, not per call.
type ChildMapReuser interface {
	ReusesChildMap()
}
