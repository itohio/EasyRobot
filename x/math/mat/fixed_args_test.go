package mat

import (
	"fmt"
	"math/rand"
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
	"github.com/stretchr/testify/require"
)

// userQuat is a Quaternion this package has never heard of: an array-backed one under another name.
type userQuat struct{ vec.Quaternion }

var _ vecTypes.Quaternion = userQuat{}

// panicOf runs f and returns what it panicked with, nil if it did not.
func panicOf(f func()) (p any) {
	defer func() { p = recover() }()
	f()
	return nil
}

func panicText(p any) string {
	if p == nil {
		return ""
	}
	if e, ok := p.(error); ok {
		return e.Error()
	}
	return fmt.Sprint(p)
}

var orientations = []struct {
	name string
	f    func(vecTypes.Quaternion) matTypes.Matrix
}{
	{"Matrix3x3", Matrix3x3{}.Orientation},
	{"Matrix4x4", Matrix4x4{}.Orientation},
	{"Matrix3x4", Matrix3x4{}.Orientation},
	{"Matrix4x3", Matrix4x3{}.Orientation},
}

// Orientation reads the quaternion through the interface it was given, so a *vec.Quaternion, a quaternion of
// another type and a slice-backed 4-vector give the matrix the vec.Quaternion value gives.
func TestOrientationTakesEveryFormOfAQuaternion(t *testing.T) {
	q := vec.Quaternion{0.1, 0.2, 0.3, 0.9}
	forms := []struct {
		name string
		q    vecTypes.Quaternion
	}{
		{"*vec.Quaternion", &q},
		{"a quaternion type of the caller's", userQuat{q}},
		{"vec.Vector of 4", vec.Vector{0.1, 0.2, 0.3, 0.9}},
	}
	for _, o := range orientations {
		want := o.f(q)
		for _, form := range forms {
			t.Run(o.name+"/"+form.name, func(t *testing.T) {
				var got matTypes.Matrix
				p := panicOf(func() { got = o.f(form.q) })
				require.Nil(t, p, "panicked: %v", p)
				require.Equal(t, want, got)
			})
		}
	}
}

// What is not a quaternion is refused with a panic that names the method and the type it was given.
func TestOrientationRefusesWhatIsNotAQuaternion(t *testing.T) {
	for _, o := range orientations {
		for _, bad := range []vecTypes.Quaternion{vec.Vector3D{1, 2, 3}, vec.Vector{1, 2, 3}, vec.Vector{1, 2, 3, 4, 5}, nil} {
			t.Run(fmt.Sprintf("%s/%T", o.name, bad), func(t *testing.T) {
				p := panicOf(func() { o.f(bad) })
				require.NotNil(t, p, "did not panic")
				require.Contains(t, panicText(p), o.name+".Orientation")
				if bad != nil {
					require.Contains(t, panicText(p), fmt.Sprintf("%T", bad))
				}
			})
		}
	}
}

func seq4x4(k float32) Matrix4x4 {
	var m Matrix4x4
	for i := range 4 {
		for j := range 4 {
			m[i][j] = k + float32(i*4+j)*0.5 + float32(i*j)
		}
	}
	return m
}

func seq3x4(k float32) Matrix3x4 {
	var m Matrix3x4
	for i := range 3 {
		for j := range 4 {
			m[i][j] = k + float32(i*4+j)*0.5 + float32(i*j)
		}
	}
	return m
}

func seq4x3(k float32) Matrix4x3 {
	var m Matrix4x3
	for i := range 4 {
		for j := range 3 {
			m[i][j] = k + float32(i*3+j)*0.5 + float32(i*j)
		}
	}
	return m
}

// argCase is one method of a fixed type called with matrices as values (want) and with pointers to them.
type argCase struct {
	name string
	call func(ptr [2]bool) matTypes.Matrix // which of the (up to two) matrix arguments are passed as pointers
	args int                               // how many matrix arguments the method takes
}

// arg returns v, or &v when ptr is set.
func arg[T any](v T, ptr bool) matTypes.Matrix {
	if ptr {
		return any(&v).(matTypes.Matrix)
	}
	return any(v).(matTypes.Matrix)
}

func fixedArgCases() []argCase {
	m4, a4, b4 := seq4x4(1), seq4x4(2), seq4x4(3)
	m34, a34 := seq3x4(1), seq3x4(2)
	m43, a43 := seq4x3(1), seq4x3(2)
	b3 := Matrix3x3{{2, 0, 1}, {1, 3, 0}, {0, 1, 4}}
	d4, d3 := vec.Vector4D{1, 2, 3, 4}, vec.Vector3D{2, 3, 4}
	return []argCase{
		{"Matrix4x4.SetSubmatrix", func(p [2]bool) matTypes.Matrix { return m4.SetSubmatrix(0, 0, arg(a4, p[0])) }, 1},
		{"Matrix4x4.Transpose", func(p [2]bool) matTypes.Matrix { return m4.Transpose(arg(a4, p[0])) }, 1},
		{"Matrix4x4.Add", func(p [2]bool) matTypes.Matrix { return m4.Add(arg(a4, p[0])) }, 1},
		{"Matrix4x4.Sub", func(p [2]bool) matTypes.Matrix { return m4.Sub(arg(a4, p[0])) }, 1},
		{"Matrix4x4.Mul", func(p [2]bool) matTypes.Matrix { return m4.Mul(arg(a4, p[0]), arg(b4, p[1])) }, 2},
		{"Matrix4x4.MulDiag", func(p [2]bool) matTypes.Matrix { return m4.MulDiag(arg(a4, p[0]), d4) }, 1},
		{"Matrix3x4.SetSubmatrix", func(p [2]bool) matTypes.Matrix { return m34.SetSubmatrix(0, 0, arg(a34, p[0])) }, 1},
		{"Matrix3x4.Transpose", func(p [2]bool) matTypes.Matrix { return m34.Transpose(arg(a34, p[0])) }, 1},
		{"Matrix3x4.Add", func(p [2]bool) matTypes.Matrix { return m34.Add(arg(a34, p[0])) }, 1},
		{"Matrix3x4.Sub", func(p [2]bool) matTypes.Matrix { return m34.Sub(arg(a34, p[0])) }, 1},
		{"Matrix3x4.Mul", func(p [2]bool) matTypes.Matrix { return m34.Mul(arg(a34, p[0]), arg(b4, p[1])) }, 2},
		{"Matrix3x4.MulDiag", func(p [2]bool) matTypes.Matrix { return m34.MulDiag(arg(a34, p[0]), d4) }, 1},
		{"Matrix4x3.SetSubmatrix", func(p [2]bool) matTypes.Matrix { return m43.SetSubmatrix(0, 0, arg(a43, p[0])) }, 1},
		{"Matrix4x3.Transpose", func(p [2]bool) matTypes.Matrix { return m43.Transpose(arg(a43, p[0])) }, 1},
		{"Matrix4x3.Add", func(p [2]bool) matTypes.Matrix { return m43.Add(arg(a43, p[0])) }, 1},
		{"Matrix4x3.Sub", func(p [2]bool) matTypes.Matrix { return m43.Sub(arg(a43, p[0])) }, 1},
		{"Matrix4x3.MulDiag", func(p [2]bool) matTypes.Matrix { return m43.MulDiag(arg(a43, p[0]), d3) }, 1},
		{"Matrix4x3.Mul", func(p [2]bool) matTypes.Matrix { return m43.Mul(arg(a43, p[0]), arg(b3, p[1])) }, 2},
		{"Matrix3x3.Mul (the helper that exists, for contrast)", func(p [2]bool) matTypes.Matrix {
			x, y := Matrix3x3{{1, 2, 3}, {4, 5, 6}, {7, 8, 10}}, Matrix3x3{{2, 0, 1}, {1, 3, 0}, {0, 1, 4}}
			return Matrix3x3{}.Mul(arg(x, p[0]), arg(y, p[1]))
		}, 2},
	}
}

// Every method that takes a matrix of the fixed types takes it as a value or as a pointer, in either position of
// Mul, and answers the same.
func TestFixedMatricesTakePointerArguments(t *testing.T) {
	for _, c := range fixedArgCases() {
		var want matTypes.Matrix
		if p := panicOf(func() { want = c.call([2]bool{}) }); p != nil {
			t.Errorf("%s with values panicked: %v", c.name, p)
			continue
		}
		var forms [][2]bool
		switch c.args {
		case 1:
			forms = [][2]bool{{true, false}}
		default:
			forms = [][2]bool{{true, false}, {false, true}, {true, true}}
		}
		for _, f := range forms {
			t.Run(fmt.Sprintf("%s/pointers %v", c.name, f), func(t *testing.T) {
				var got matTypes.Matrix
				p := panicOf(func() { got = c.call(f) })
				require.Nil(t, p, "panicked: %v", p)
				require.Equal(t, want, got)
			})
		}
	}
}

// A matrix of another type is refused with a panic that names the method, the type it got and says it is unsupported
// (as Matrix3x3's methods already do), not with a bare failed type assertion.
func TestFixedMatricesNameTheTypeTheyRefuse(t *testing.T) {
	var foreign matTypes.Matrix = Matrix{{1, 2}, {3, 4}}
	// Add, Sub and Transpose of every fixed type are small enough to be inlined into their callers only when their
	// refusal is a panic with a constant text, so theirs does not name the type that was refused.
	constantText := map[string]string{
		"Matrix2x2.Transpose": "mat: Matrix2x2.Transpose: operand must be Matrix2x2 or *Matrix2x2",
		"Matrix2x2.Add":       "mat: Matrix2x2.Add: operand must be Matrix2x2 or *Matrix2x2",
		"Matrix2x2.Sub":       "mat: Matrix2x2.Sub: operand must be Matrix2x2 or *Matrix2x2",
		"Matrix3x3.Transpose": "mat: Matrix3x3.Transpose: operand must be Matrix3x3 or *Matrix3x3",
		"Matrix3x3.Add":       "mat: Matrix3x3.Add: operand must be Matrix3x3 or *Matrix3x3",
		"Matrix3x3.Sub":       "mat: Matrix3x3.Sub: operand must be Matrix3x3 or *Matrix3x3",
		"Matrix4x4.Transpose": "mat: Matrix4x4.Transpose: operand must be Matrix4x4 or *Matrix4x4",
		"Matrix4x4.Add":       "mat: Matrix4x4.Add: operand must be Matrix4x4 or *Matrix4x4",
		"Matrix4x4.Sub":       "mat: Matrix4x4.Sub: operand must be Matrix4x4 or *Matrix4x4",
		"Matrix4x3.Transpose": "mat: Matrix4x3.Transpose: operand must be Matrix4x3 or *Matrix4x3",
		"Matrix4x3.Add":       "mat: Matrix4x3.Add: operand must be Matrix4x3 or *Matrix4x3",
		"Matrix4x3.Sub":       "mat: Matrix4x3.Sub: operand must be Matrix4x3 or *Matrix4x3",
		"Matrix3x4.Transpose": "mat: Matrix3x4.Transpose: operand must be Matrix3x4 or *Matrix3x4",
		"Matrix3x4.Add":       "mat: Matrix3x4.Add: operand must be Matrix3x4 or *Matrix3x4",
		"Matrix3x4.Sub":       "mat: Matrix3x4.Sub: operand must be Matrix3x4 or *Matrix3x4",
	}
	for _, c := range []struct {
		method string
		call   func()
	}{
		{"Matrix2x2.Transpose", func() { Matrix2x2{}.Transpose(foreign) }},
		{"Matrix2x2.Add", func() { Matrix2x2{}.Add(foreign) }},
		{"Matrix2x2.Sub", func() { Matrix2x2{}.Sub(foreign) }},
		{"Matrix2x2.Mul", func() { Matrix2x2{}.Mul(Matrix2x2{}, foreign) }},
		{"Matrix2x2.MulDiag", func() { Matrix2x2{}.MulDiag(foreign, vec.Vector2D{}) }},
		{"Matrix3x3.Transpose", func() { Matrix3x3{}.Transpose(foreign) }},
		{"Matrix3x3.Add", func() { Matrix3x3{}.Add(foreign) }},
		{"Matrix3x3.Sub", func() { Matrix3x3{}.Sub(foreign) }},
		{"Matrix3x3.Mul", func() { Matrix3x3{}.Mul(foreign, Matrix3x3{}) }},
		{"Matrix3x3.MulDiag", func() { Matrix3x3{}.MulDiag(foreign, vec.Vector3D{}) }},
		{"Matrix4x4.SetSubmatrix", func() { Matrix4x4{}.SetSubmatrix(0, 0, foreign) }},
		{"Matrix4x4.Transpose", func() { Matrix4x4{}.Transpose(foreign) }},
		{"Matrix4x4.Add", func() { Matrix4x4{}.Add(foreign) }},
		{"Matrix4x4.Sub", func() { Matrix4x4{}.Sub(foreign) }},
		{"Matrix4x4.Mul", func() { Matrix4x4{}.Mul(Matrix4x4{}, foreign) }},
		{"Matrix4x4.MulDiag", func() { Matrix4x4{}.MulDiag(foreign, vec.Vector4D{}) }},
		{"Matrix3x4.SetSubmatrix", func() { Matrix3x4{}.SetSubmatrix(0, 0, foreign) }},
		{"Matrix3x4.Transpose", func() { Matrix3x4{}.Transpose(foreign) }},
		{"Matrix3x4.Add", func() { Matrix3x4{}.Add(foreign) }},
		{"Matrix3x4.Sub", func() { Matrix3x4{}.Sub(foreign) }},
		{"Matrix3x4.Mul", func() { Matrix3x4{}.Mul(foreign, Matrix4x4{}) }},
		{"Matrix3x4.MulDiag", func() { Matrix3x4{}.MulDiag(foreign, vec.Vector4D{}) }},
		{"Matrix4x3.SetSubmatrix", func() { Matrix4x3{}.SetSubmatrix(0, 0, foreign) }},
		{"Matrix4x3.Transpose", func() { Matrix4x3{}.Transpose(foreign) }},
		{"Matrix4x3.Add", func() { Matrix4x3{}.Add(foreign) }},
		{"Matrix4x3.Sub", func() { Matrix4x3{}.Sub(foreign) }},
		{"Matrix4x3.MulDiag", func() { Matrix4x3{}.MulDiag(foreign, vec.Vector3D{}) }},
		{"Matrix4x3.Mul", func() { Matrix4x3{}.Mul(foreign, Matrix3x3{}) }},
		{"Matrix4x3.Mul", func() { Matrix4x3{}.Mul(Matrix4x3{}, foreign) }},
	} {
		t.Run(c.method, func(t *testing.T) {
			p := panicOf(c.call)
			require.NotNil(t, p, "did not panic")
			s := panicText(p)
			if want, ok := constantText[c.method]; ok {
				require.Equal(t, want, s)
				return
			}
			require.Contains(t, s, c.method)
			require.Contains(t, s, "unsupported matrix type")
			require.Contains(t, s, "mat.Matrix")
		})
	}
}

// Matrix4x3.Mul(a, b) is a*b for a 4x3 a and a 3x3 b: a Matrix4x3, as Matrix3x4.Mul's 3x4 times 4x4 is a Matrix3x4.
// It used to read a Matrix3x4's fourth row, which a Matrix3x4 does not have, and so panicked with index out of range
// for every argument it accepted; this was the test that pinned that panic.
func TestMatrix4x3MulIsTheProductOfItsOperands(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	for n := 0; n < 200; n++ {
		av, bv := smallInts(rng, 4, 3), smallInts(rng, 3, 3)
		var a Matrix4x3
		var b Matrix3x3
		for i := range av {
			copy(a[i][:], av[i])
		}
		for i := range bv {
			copy(b[i][:], bv[i])
		}
		want := mulRef(av, bv)
		for name, args := range map[string][2]matTypes.Matrix{"values": {a, b}, "pointers": {&a, &b}} {
			var res matTypes.Matrix
			p := panicOf(func() { res = Matrix4x3{}.Mul(args[0], args[1]) })
			require.Nil(t, p, "%s panicked: %v", name, p)
			got, ok := res.(Matrix4x3)
			require.True(t, ok, name)
			for i := range want {
				require.Equal(t, want[i], got[i][:], "%s: row %d of %v * %v", name, i, av, bv)
			}
		}
	}
}

// The same for Matrix3x4.Mul, whose shapes Matrix4x3.Mul now follows: a 3x4 times a 4x4.
func TestMatrix3x4MulIsTheProductOfItsOperands(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	for n := 0; n < 200; n++ {
		av, bv := smallInts(rng, 3, 4), smallInts(rng, 4, 4)
		var a Matrix3x4
		var b Matrix4x4
		for i := range av {
			copy(a[i][:], av[i])
		}
		for i := range bv {
			copy(b[i][:], bv[i])
		}
		want := mulRef(av, bv)
		var res matTypes.Matrix
		p := panicOf(func() { res = Matrix3x4{}.Mul(a, b) })
		require.Nil(t, p, "panicked: %v", p)
		got := res.(Matrix3x4)
		for i := range want {
			require.Equal(t, want[i], got[i][:], "row %d of %v * %v", i, av, bv)
		}
	}
}
