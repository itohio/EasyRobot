package compile

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/nn/qnet"
)

// Schedule returns g with its layers reordered so that the branches of a
// tensor with several readers run right after its producer, before the layer
// that continues the chain (the producer's successor in g), and the
// permutation: layer k of the result is layer perm[k] of g. A detector
// exports its feature maps' heads after the whole backbone; run this way the
// heads read a feature map while the backbone has not yet overwritten it in
// KPU memory (see CompileChained). A graph without such a fork comes back in its
// own order. g is not changed; the result shares its layers' parameters.
func Schedule(g *qnet.Graph) (*qnet.Graph, []int, error) {
	n := len(g.Layers)
	deps := make([][]int, n) // producing layers; the graph input needs none
	readers := make([][]int, n)
	for i, l := range g.Layers {
		from := l.From
		if from == nil && i > 0 {
			from = []int{i - 1}
		}
		for _, p := range from {
			if p >= 0 {
				deps[i] = append(deps[i], p)
				readers[p] = append(readers[p], i)
			}
		}
	}
	done := make([]bool, n)
	ready := func(i int) bool {
		if done[i] {
			return false
		}
		for _, p := range deps[i] {
			if !done[p] {
				return false
			}
		}
		return true
	}
	// held reports whether layer i, the successor of its producer p in g, must
	// wait for another reader of p that can run now: the branches first.
	held := func(i int) bool {
		if len(deps[i]) != 1 || deps[i][0] != i-1 {
			return false
		}
		for _, r := range readers[i-1] {
			if r != i && ready(r) {
				return true
			}
		}
		return false
	}
	perm := make([]int, 0, n)
	pos := make([]int, n)
	for len(perm) < n {
		next := -1
		for i := 0; i < n && next < 0; i++ {
			if ready(i) && !held(i) {
				next = i
			}
		}
		if next < 0 {
			return nil, nil, fmt.Errorf("compile: schedule: the graph has a cycle or a missing producer")
		}
		done[next], pos[next] = true, len(perm)
		perm = append(perm, next)
	}
	out := &qnet.Graph{Layers: make([]qnet.Layer, n)}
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
		out.Layers[k] = l
	}
	if g.Outputs == nil {
		if pos[n-1] != n-1 {
			out.Outputs = []int{pos[n-1]}
		}
	} else {
		out.Outputs = make([]int, len(g.Outputs))
		for k, o := range g.Outputs {
			out.Outputs[k] = pos[o]
		}
	}
	return out, perm, out.Validate()
}
