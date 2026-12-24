package mat

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// errorPath is one way Cholesky, CholeskySolve, QRDecompose, QR or SVD fails, with the exact text of its error.
type errorPath struct {
	name string
	run  func() error
	text string
}

// factorizationErrorPaths lists the failure paths a caller can reach. Six more (the Cholesky pivot of zero, the
// singular pivots in CholeskySolve, and the Geqrf, Orgqr and Gesvd calls failing) cannot be reached through these
// methods: the primitives fail only for dimensions the methods never pass, and Cholesky fails before a zero pivot.
func factorizationErrorPaths() []errorPath {
	notPD := func() Matrix { return Matrix{{1, 2}, {2, 1}} }
	return []errorPath{
		{"cholesky empty", func() error { return Matrix{}.Cholesky(New(1, 1)) }, "cholesky: empty matrix"},
		{"cholesky not square", func() error { return New(2, 3).Cholesky(New(2, 3)) }, "cholesky: matrix must be square"},
		{"cholesky destination size", func() error { return New(2, 2).Cholesky(New(3, 3)) }, "cholesky: destination matrix size mismatch"},
		{"cholesky not positive definite", func() error { return notPD().Cholesky(New(2, 2)) }, "cholesky: matrix is not positive definite"},
		{"cholesky solve empty", func() error { return Matrix{}.CholeskySolve(vec.Vector{1}, vec.Vector{0}) }, "cholesky solve: empty matrix"},
		{"cholesky solve vector size", func() error { return New(2, 2).CholeskySolve(vec.Vector{1, 2, 3}, vec.Vector{0, 0}) }, "cholesky solve: vector size mismatch"},
		{"cholesky solve not positive definite", func() error { return notPD().CholeskySolve(vec.Vector{1, 2}, vec.Vector{0, 0}) }, "cholesky: matrix is not positive definite"},
		{"qr empty", func() error { return Matrix{}.QRDecompose(&QRResult{}) }, "qr: empty matrix"},
		{"qr rows < cols", func() error { return New(2, 3).QRDecompose(&QRResult{}) }, "qr: rows < cols, QR decomposition not possible"},
		{"qr before decompose", func() error { return New(2, 2).QR(&QRResult{C: vec.Vector{}, D: vec.Vector{}}) }, "qr: must call QRDecompose first"},
		{"svd empty", func() error { return Matrix{}.SVD(&SVDResult{}) }, "svd: empty matrix"},
		{"svd rows < cols", func() error { return New(2, 3).SVD(&SVDResult{}) }, "svd: requires M >= N (rows >= cols); transpose input matrix first"},
	}
}

// The text of every error stays as callers may match it: the sentinels added later only give them an identity.
func TestFactorizationErrorText(t *testing.T) {
	for _, p := range factorizationErrorPaths() {
		t.Run(p.name, func(t *testing.T) {
			err := p.run()
			if err == nil {
				t.Fatal("no error")
			}
			if err.Error() != p.text {
				t.Errorf("error text = %q, want %q", err.Error(), p.text)
			}
		})
	}
}
