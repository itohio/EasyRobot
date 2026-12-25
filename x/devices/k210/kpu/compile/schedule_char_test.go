package compile

import (
	"slices"
	"testing"
)

// forkGraph(t, 3) has layers 0..4: a chain 0→1→2→3 whose layer 1 reads layer 0 by name and layers 2 and 3 by position
// (From nil), and a head, layer 4, that reads layer 0. Outputs are layers 3 and 4.
func TestScheduleRenumbersFromAndOutputs(t *testing.T) {
	g := forkGraph(t, 3)
	s, perm, err := Schedule(g)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{0, 4, 1, 2, 3}; !slices.Equal(perm, want) {
		t.Fatalf("perm %v, want %v", perm, want)
	}
	// result layer k is graph layer perm[k]: the head and the chain's first layer read result layer 0; the chain's
	// others still read the layer before them, so keep From nil.
	for k, want := range [][]int{nil, {0}, {0}, nil, nil} {
		if !slices.Equal(s.Layers[k].From, want) {
			t.Errorf("result layer %d (graph layer %d): From %v, want %v", k, perm[k], s.Layers[k].From, want)
		}
	}
	// graph layer 3 is result layer 4 and graph layer 4 is result layer 1
	if want := []int{4, 1}; !slices.Equal(s.Outputs, want) {
		t.Errorf("Outputs %v, want %v", s.Outputs, want)
	}
	for k, old := range perm {
		if s.Layers[k].Out != g.Layers[old].Out {
			t.Errorf("result layer %d is not graph layer %d", k, old)
		}
	}
}

// Without Outputs the graph returns its last layer; after scheduling that layer (here the head) has moved, so the
// result names it.
func TestScheduleNamesTheMovedLastLayerWhenOutputsIsNil(t *testing.T) {
	g := forkGraph(t, 3)
	g.Outputs = nil
	s, _, err := Schedule(g)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{1}; !slices.Equal(s.Outputs, want) {
		t.Errorf("Outputs %v, want %v", s.Outputs, want)
	}

	// a chain keeps its last layer last: Outputs stays nil
	c := strideChain(t, 3)
	cs, _, err := Schedule(c)
	if err != nil {
		t.Fatal(err)
	}
	if c.Outputs == nil && cs.Outputs != nil {
		t.Errorf("a chain without Outputs came back with %v", cs.Outputs)
	}
}

func TestScheduleRefusesACycle(t *testing.T) {
	g := forkGraph(t, 3)
	g.Layers[1].From = []int{2}
	g.Layers[2].From = []int{1}
	s, perm, err := Schedule(g)
	if err == nil || err.Error() != "compile: schedule: the graph has a cycle or a missing producer" {
		t.Fatalf("Schedule of a cycle: %v, want the cycle error", err)
	}
	if s != nil || perm != nil {
		t.Errorf("a refused graph returned %v and %v", s, perm)
	}
}

// A layer that read the layer before it by position (From nil) must name its producer once another layer has moved in
// between: here the head now sits between layer 0 and the chain's first layer.
func TestScheduleNamesAProducerThatIsNoLongerTheLayerBefore(t *testing.T) {
	g := forkGraph(t, 3)
	g.Layers[1].From = nil // reads layer 0 by position
	s, perm, err := Schedule(g)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{0, 4, 1, 2, 3}; !slices.Equal(perm, want) {
		t.Fatalf("perm %v, want %v", perm, want)
	}
	if want := []int{0}; !slices.Equal(s.Layers[2].From, want) {
		t.Errorf("the chain's first layer (result layer 2) reads %v, want %v", s.Layers[2].From, want)
	}
	if s.Layers[3].From != nil || s.Layers[4].From != nil {
		t.Errorf("result layers 3 and 4 still follow the layer before them, From %v and %v", s.Layers[3].From, s.Layers[4].From)
	}
}
