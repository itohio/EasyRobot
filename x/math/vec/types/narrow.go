package types

// Viewer is the part of a Vector that a reader of samples needs: how many there are and a view of them to index.
// A function that only measures and reads a vector takes this and accepts any Vector.
type Viewer interface {
	// Len returns the number of elements.
	Len() int
	// View returns a view of the vector; see Accessors.View.
	View() Vector
}

var _ Viewer = Vector(nil)
