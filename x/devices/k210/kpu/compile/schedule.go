package compile

import "github.com/itohio/EasyRobot/x/math/nn/qnet"

// Schedule returns g with its layers reordered so that the branches of a
// tensor with several readers run right after its producer, and the
// permutation: layer k of the result is layer perm[k] of g. (Stub.)
func Schedule(g *qnet.Graph) (*qnet.Graph, []int, error) {
	perm := make([]int, len(g.Layers))
	for i := range perm {
		perm[i] = i
	}
	return g, perm, nil
}
