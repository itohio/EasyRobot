package mat

import (
	"fmt"
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

// The text of the panic for an argument of another type is what formatting it with %T gives, nil included, which
// the helpers produce without making the argument escape.
func TestUnsupportedMatrixTextIsTheTypeAsFormattedByPercentT(t *testing.T) {
	for _, arg := range []matTypes.Matrix{nil, Matrix{{1}}, &Matrix2x2{}, Matrix2x2{}, (*Matrix4x4)(nil), foreignMatrix{}} {
		want := fmt.Sprintf("Matrix4x4.Add: unsupported matrix type %T", arg)
		if got := unsupportedMatrix("Matrix4x4.Add", arg); got != want {
			t.Errorf("%T: got %q, want %q", arg, got, want)
		}
	}
	var p any
	func() {
		defer func() { p = recover() }()
		Matrix3x3{}.Mul(nil, Matrix3x3{})
	}()
	if p != "Matrix3x3.Mul.left: unsupported matrix type <nil>" {
		t.Errorf("Matrix3x3{}.Mul(nil, ...) panicked with %v", p)
	}
}
