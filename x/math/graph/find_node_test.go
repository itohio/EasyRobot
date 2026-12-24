package graph

import "testing"

// FindNodeByData returns the index of the first node holding the data, searching depth first from the root, and -1 when
// there is none.
func TestGenericTreeFindNodeByData(t *testing.T) {
	tr := NewGenericTree[string, float32]("root")
	a := tr.AddChild(tr.rootIdx, "a")
	b := tr.AddChild(tr.rootIdx, "b")
	c := tr.AddChild(a, "c")
	for _, tc := range []struct {
		data string
		want int
	}{{"root", tr.rootIdx}, {"a", a}, {"b", b}, {"c", c}, {"missing", -1}} {
		if got := tr.FindNodeByData(tc.data); got != tc.want {
			t.Errorf("GenericTree.FindNodeByData(%q) = %d, want %d", tc.data, got, tc.want)
		}
	}
}

func TestGenericBinaryTreeFindNodeByData(t *testing.T) {
	tr := NewGenericBinaryTree[string, float32]("root")
	l := tr.SetLeft(tr.rootIdx, "l")
	r := tr.SetRight(tr.rootIdx, "r")
	ll := tr.SetLeft(l, "ll")
	for _, tc := range []struct {
		data string
		want int
	}{{"root", tr.rootIdx}, {"l", l}, {"r", r}, {"ll", ll}, {"missing", -1}} {
		if got := tr.FindNodeByData(tc.data); got != tc.want {
			t.Errorf("GenericBinaryTree.FindNodeByData(%q) = %d, want %d", tc.data, got, tc.want)
		}
	}
}
