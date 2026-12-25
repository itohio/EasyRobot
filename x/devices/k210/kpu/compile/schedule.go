package compile

import (
	"errors"

	"github.com/itohio/EasyRobot/x/math/nn/qnet"
)

// Schedule returns g with its layers reordered so that the branches of a
// tensor with several readers run right after its producer, before the layer
// that continues the chain (the producer's successor in g), and the
// permutation: layer k of the result is layer perm[k] of g. A detector
// exports its feature maps' heads after the whole backbone; run this way the
// heads read a feature map while the backbone has not yet overwritten it in
// KPU memory (see CompileChained). A graph without such a fork comes back in its
// own order. g is not changed; the result shares its layers' parameters. It returns
// an error, and no graph, if a layer reads a layer the graph does not have or the
// layers read each other in a cycle, and the error of g.Validate if the result is
// not valid.
func Schedule(g *qnet.Graph) (*qnet.Graph, []int, error) {
	n := len(g.Layers)
	st, err := newSchedState(g)
	if err != nil {
		return nil, nil, err
	}
	perm := make([]int, 0, n)
	pos := make([]int, n)
	for len(perm) < n {
		next := st.pick()
		if next < 0 {
			return nil, nil, errSchedule
		}
		st.done[next], pos[next] = true, len(perm)
		perm = append(perm, next)
	}
	out := &qnet.Graph{Layers: renumberLayers(g, perm, pos)}
	out.Outputs = renumberOutputs(g, pos)
	return out, perm, out.Validate()
}

// errSchedule is returned for a graph that cannot be scheduled: a layer reads a layer the graph does not have, or
// the layers read each other in a cycle.
var errSchedule = errors.New("compile: schedule: the graph has a cycle or a missing producer")

// schedState is the dependency graph of the layers and which of them are scheduled.
type schedState struct {
	deps    [][]int // producing layers of each layer; the graph input needs none
	readers [][]int // reading layers of each layer
	done    []bool
}

// newSchedState reads each layer's producers from From (the layer before it when From is nil, none for layer 0).
// It returns errSchedule if a producer is not a layer of g.
func newSchedState(g *qnet.Graph) (*schedState, error) {
	n := len(g.Layers)
	st := &schedState{deps: make([][]int, n), readers: make([][]int, n), done: make([]bool, n)}
	for i, l := range g.Layers {
		from := l.From
		if from == nil && i > 0 {
			from = []int{i - 1}
		}
		for _, p := range from {
			if p >= n {
				return nil, errSchedule
			}
			if p >= 0 {
				st.deps[i] = append(st.deps[i], p)
				st.readers[p] = append(st.readers[p], i)
			}
		}
	}
	return st, nil
}

// ready reports whether layer i is not scheduled and all its producers are.
func (st *schedState) ready(i int) bool {
	if st.done[i] {
		return false
	}
	for _, p := range st.deps[i] {
		if !st.done[p] {
			return false
		}
	}
	return true
}

// held reports whether layer i, the successor of its producer p in g, must
// wait for another reader of p that can run now: the branches first.
func (st *schedState) held(i int) bool {
	if len(st.deps[i]) != 1 || st.deps[i][0] != i-1 {
		return false
	}
	for _, r := range st.readers[i-1] {
		if r != i && st.ready(r) {
			return true
		}
	}
	return false
}

// pick returns the first layer in graph order that is ready and not held, or -1 if there is none.
func (st *schedState) pick() int {
	for i := range st.done {
		if st.ready(i) && !st.held(i) {
			return i
		}
	}
	return -1
}

// renumberLayers returns g's layers in the order perm (result layer k is layer perm[k]), their From rewritten to the
// new numbers through pos; a layer that read the layer before it and still does keeps From nil.
func renumberLayers(g *qnet.Graph, perm, pos []int) []qnet.Layer {
	layers := make([]qnet.Layer, len(g.Layers))
	for k, old := range perm {
		l := g.Layers[old]
		switch {
		case l.From == nil && old == 0:
			// reads the graph input
		case l.From == nil && pos[old-1] == k-1:
			// still reads the layer before it
		default:
			from := l.From
			if from == nil {
				from = []int{old - 1}
			}
			l.From = make([]int, len(from))
			for j, p := range from {
				l.From[j] = p
				if p >= 0 {
					l.From[j] = pos[p]
				}
			}
		}
		layers[k] = l
	}
	return layers
}

// renumberOutputs returns g's Outputs through pos; with none, the last layer is the output and is named only if it
// has moved.
func renumberOutputs(g *qnet.Graph, pos []int) []int {
	n := len(g.Layers)
	if g.Outputs == nil {
		if pos[n-1] != n-1 {
			return []int{pos[n-1]}
		}
		return nil
	}
	outputs := make([]int, len(g.Outputs))
	for k, o := range g.Outputs {
		outputs[k] = pos[o]
	}
	return outputs
}
