package mat

import (
	"errors"
	"testing"
)

// Each failure path matches one sentinel with errors.Is, so a caller can tell "not positive definite" from "size
// mismatch" without reading the text. One meaning, one sentinel: the empty-matrix, size-mismatch and rows < cols
// errors of Cholesky, QR and SVD share theirs, and the not-square and singular ones are the ones Inverse returns.
func TestFactorizationErrorKinds(t *testing.T) {
	want := map[string]error{
		"cholesky empty":                       ErrEmptyMatrix,
		"cholesky not square":                  ErrNotSquare,
		"cholesky destination size":            ErrSizeMismatch,
		"cholesky not positive definite":       ErrNotPositiveDefinite,
		"cholesky solve empty":                 ErrEmptyMatrix,
		"cholesky solve vector size":           ErrSizeMismatch,
		"cholesky solve not positive definite": ErrNotPositiveDefinite,
		"qr empty":                             ErrEmptyMatrix,
		"qr rows < cols":                       ErrTooFewRows,
		"qr before decompose":                  ErrNotDecomposed,
		"svd empty":                            ErrEmptyMatrix,
		"svd rows < cols":                      ErrTooFewRows,
	}
	paths := factorizationErrorPaths()
	if len(paths) != len(want) {
		t.Fatalf("%d error paths, %d expected kinds", len(paths), len(want))
	}
	for _, p := range paths {
		t.Run(p.name, func(t *testing.T) {
			kind, ok := want[p.name]
			if !ok {
				t.Fatalf("no expected kind for %q", p.name)
			}
			if err := p.run(); !errors.Is(err, kind) {
				t.Errorf("errors.Is(%q, %v) = false", err, kind)
			}
		})
	}
}

// The sentinels are distinct: a path matches its own kind and no other.
func TestFactorizationErrorKindsAreDistinct(t *testing.T) {
	kinds := []error{ErrEmptyMatrix, ErrNotSquare, ErrSizeMismatch, ErrNotPositiveDefinite, ErrTooFewRows, ErrNotDecomposed, ErrSingular, ErrDecompositionFailed}
	for i, a := range kinds {
		for j, b := range kinds {
			if i != j && errors.Is(a, b) {
				t.Errorf("sentinel %v matches %v", a, b)
			}
		}
	}
}
