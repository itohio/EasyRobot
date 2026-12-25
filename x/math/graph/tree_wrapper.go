// dataNodeWrapper: the Node implementation over a tree's data.

package graph

import (
	"iter"
)

// dataNodeWrapper is a helper to compare node data using Node.Equal/Compare
type dataNodeWrapper[N any, E any] struct {
	data N
}

func (d *dataNodeWrapper[N, E]) ID() int64 {
	return 0
}

func (d *dataNodeWrapper[N, E]) Equal(other Node[N, E]) bool {
	if other == nil {
		return false
	}
	// Compare data values
	var dAny any = d.data
	var oAny any = other.Data()
	return dAny == oAny
}

func (d *dataNodeWrapper[N, E]) Compare(other Node[N, E]) int {
	if other == nil {
		return 1
	}
	// Compare data values
	var dAny any = d.data
	var oAny any = other.Data()
	// Try to use < operator if available
	switch da := dAny.(type) {
	case int:
		if db, ok := oAny.(int); ok {
			if da < db {
				return -1
			}
			if da > db {
				return 1
			}
			return 0
		}
	case float32:
		if db, ok := oAny.(float32); ok {
			if da < db {
				return -1
			}
			if da > db {
				return 1
			}
			return 0
		}
	case float64:
		if db, ok := oAny.(float64); ok {
			if da < db {
				return -1
			}
			if da > db {
				return 1
			}
			return 0
		}
	case string:
		if db, ok := oAny.(string); ok {
			if da < db {
				return -1
			}
			if da > db {
				return 1
			}
			return 0
		}
	}
	// Fallback: use equality
	if dAny == oAny {
		return 0
	}
	return 0
}

func (d *dataNodeWrapper[N, E]) Data() N {
	return d.data
}

func (d *dataNodeWrapper[N, E]) Neighbors() iter.Seq[Node[N, E]] {
	return func(yield func(Node[N, E]) bool) {}
}

func (d *dataNodeWrapper[N, E]) Edges() iter.Seq[Edge[N, E]] {
	return func(yield func(Edge[N, E]) bool) {}
}

func (d *dataNodeWrapper[N, E]) NumNeighbors() int {
	return 0
}

func (d *dataNodeWrapper[N, E]) Cost(toOther Node[N, E]) float32 {
	return 0
}
