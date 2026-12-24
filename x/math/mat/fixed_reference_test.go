package mat

import (
	"fmt"
	"math"
	"testing"

	"github.com/stretchr/testify/require"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

func vecValues(t *testing.T, v vecTypes.Vector) []float32 {
	t.Helper()
	switch x := v.(type) {
	case vec.Vector2D:
		return x[:]
	case vec.Vector3D:
		return x[:]
	case vec.Vector4D:
		return x[:]
	}
	t.Fatalf("unexpected vector type %T", v)
	return nil
}

// fixedRows is the rows of a fixed-size matrix, read through Flat.
func fixedRows(m matTypes.Matrix) [][]float32 {
	flat := m.Flat()
	rows := make([][]float32, m.Rows())
	for i := range rows {
		rows[i] = flat[i*m.Cols() : (i+1)*m.Cols()]
	}
	return rows
}

func refTranspose(a [][]float32) [][]float32 {
	out := make([][]float32, len(a[0]))
	for j := range out {
		out[j] = make([]float32, len(a))
		for i := range a {
			out[j][i] = a[i][j]
		}
	}
	return out
}

func refMulVec(a [][]float32, v []float32) []float32 {
	out := make([]float32, len(a))
	for i := range a {
		for k := range v {
			out[i] += a[i][k] * v[k]
		}
	}
	return out
}

// The methods of every fixed-size type that are written as loops over fixed bounds, so as to be small enough to
// be inlined, answer what the definition says: the values are small integers, for which float32 is exact.
func TestFixedMethodsMatchTheDefinition(t *testing.T) {
	for _, c := range []struct {
		name      string
		m, o      matTypes.Matrix
		vIn, vtIn vecTypes.Vector // MulVec's operand (columns long) and MulVecT's (rows long)
	}{
		{"2x2", invFill2x2(1), invFill2x2(3), vec.Vector2D{1, -2}, vec.Vector2D{3, 5}},
		{"3x3", invFill3x3(1), invFill3x3(3), vec.Vector3D{1, -2, 3}, vec.Vector3D{3, 5, -1}},
		{"4x4", invFill4x4(1), invFill4x4(3), vec.Vector4D{1, -2, 3, 4}, vec.Vector4D{3, 5, -1, 2}},
		{"3x4", invFill3x4(1), invFill3x4(3), vec.Vector4D{1, -2, 3, 4}, vec.Vector3D{3, 5, -1}},
		{"4x3", invFill4x3(1), invFill4x3(3), vec.Vector3D{1, -2, 3}, vec.Vector4D{3, 5, -1, 2}},
	} {
		t.Run(c.name, func(t *testing.T) {
			a, b := fixedRows(c.m), fixedRows(c.o)
			add, sub := make([][]float32, len(a)), make([][]float32, len(a))
			for i := range a {
				add[i], sub[i] = make([]float32, len(a[i])), make([]float32, len(a[i]))
				for j := range a[i] {
					add[i][j], sub[i][j] = a[i][j]+b[i][j], a[i][j]-b[i][j]
				}
			}
			for form, arg := range map[string]matTypes.Matrix{"value": c.o, "pointer": pointerTo(c.o)} {
				require.Equal(t, add, fixedRows(c.m.Add(arg)), "Add (%s)", form)
				require.Equal(t, sub, fixedRows(c.m.Sub(arg)), "Sub (%s)", form)
				require.Equal(t, refTranspose(b), fixedRows(c.m.Transpose(arg)), "Transpose (%s)", form)
			}
			require.Equal(t, refMulVec(a, vecValues(t, c.vIn)), vecValues(t, c.m.MulVec(c.vIn, nil)), "MulVec")
			require.Equal(t, refMulVec(refTranspose(a), vecValues(t, c.vtIn)), vecValues(t, c.m.MulVecT(c.vtIn, nil)), "MulVecT")
			for i := 0; i < c.m.Rows(); i++ {
				require.Equal(t, a[i], vecValues(t, c.m.Row(i)), "Row %d", i)
			}
			for j := 0; j < c.m.Cols(); j++ {
				require.Equal(t, refTranspose(a)[j], vecValues(t, c.m.Col(j, nil)), "Col %d", j)
			}
			half := fixedRows(c.m.DivC(2))
			for i := range a {
				for j := range a[i] {
					require.Equal(t, a[i][j]/2, half[i][j], "DivC [%d][%d]", i, j)
				}
			}
		})
	}
}

func pointerTo(m matTypes.Matrix) matTypes.Matrix {
	switch v := m.(type) {
	case Matrix2x2:
		return &v
	case Matrix3x3:
		return &v
	case Matrix4x4:
		return &v
	case Matrix3x4:
		return &v
	case Matrix4x3:
		return &v
	}
	panic(fmt.Sprintf("pointerTo: %T", m))
}

// A row or column index out of range panics with the method, the index and what is wrong with it, for every fixed
// type, negative or too large; Row and Col are inlined into their callers, so the panic value is not text.
func TestFixedRowAndColRefuseAnIndexOutOfRange(t *testing.T) {
	for _, c := range []struct {
		name       string
		m          matTypes.Matrix
		rows, cols int
	}{
		{"Matrix2x2", Matrix2x2{}, 2, 2}, {"Matrix3x3", Matrix3x3{}, 3, 3}, {"Matrix4x4", Matrix4x4{}, 4, 4},
		{"Matrix3x4", Matrix3x4{}, 3, 4}, {"Matrix4x3", Matrix4x3{}, 4, 3},
	} {
		for _, i := range []int{-1, c.rows} {
			p := panicOf(func() { c.m.Row(i) })
			require.Equal(t, fmt.Sprintf("%s.Row: index %d out of range", c.name, i), panicText(p))
		}
		for _, j := range []int{-1, c.cols} {
			p := panicOf(func() { c.m.Col(j, nil) })
			require.Equal(t, fmt.Sprintf("%s.Col: index %d out of range", c.name, j), panicText(p))
		}
		last := c.cols - 1
		require.NotPanics(t, func() { c.m.Col(last, nil); c.m.Row(c.rows - 1) })
	}
}

func refMul(a, b [][]float32) [][]float32 {
	out := make([][]float32, len(a))
	for i := range a {
		out[i] = make([]float32, len(b[0]))
		for j := range out[i] {
			for k := range b {
				out[i][j] += a[i][k] * b[k][j]
			}
		}
	}
	return out
}

// Mul and MulDiag of every fixed type are the product by the definition, element by element, for values and pointers.
func TestFixedMulAndMulDiagMatchTheDefinition(t *testing.T) {
	for _, c := range []struct {
		name    string
		m, l, r matTypes.Matrix // l and r are the operands of Mul
		diag    vecTypes.Vector // MulDiag's, as long as l has columns
	}{
		{"2x2", invFill2x2(1), invFill2x2(2), invFill2x2(3), vec.Vector2D{2, -3}},
		{"3x3", invFill3x3(1), invFill3x3(2), invFill3x3(3), vec.Vector3D{2, -3, 5}},
		{"4x4", invFill4x4(1), invFill4x4(2), invFill4x4(3), vec.Vector4D{2, -3, 5, 7}},
		{"3x4", invFill3x4(1), invFill3x4(2), invFill4x4(3), vec.Vector4D{2, -3, 5, 7}},
		{"4x3", invFill4x3(1), invFill4x3(2), invFill3x3(3), vec.Vector3D{2, -3, 5}},
	} {
		t.Run(c.name, func(t *testing.T) {
			l, r := fixedRows(c.l), fixedRows(c.r)
			want := refMul(l, r)
			d := vecValues(t, c.diag)
			wantDiag := make([][]float32, len(l))
			for i := range l {
				wantDiag[i] = make([]float32, len(l[i]))
				for j := range l[i] {
					wantDiag[i][j] = l[i][j] * d[j]
				}
			}
			for form, args := range map[string][2]matTypes.Matrix{"value": {c.l, c.r}, "pointer": {pointerTo(c.l), pointerTo(c.r)}} {
				require.Equal(t, want, fixedRows(c.m.Mul(args[0], args[1])), "Mul (%s)", form)
				require.Equal(t, wantDiag, fixedRows(c.m.MulDiag(args[0], c.diag)), "MulDiag (%s)", form)
			}
		})
	}
}

// The text of an index panic is built without fmt, so that it is the same for every index, the extremes included.
func TestIndexErrorTextForAnyIndex(t *testing.T) {
	for _, i := range []int{0, 7, -1, -10, 1234567, math.MaxInt, math.MinInt} {
		require.Equal(t, fmt.Sprintf("Matrix4x4.Row: index %d out of range", i), indexError{"Matrix4x4.Row", i}.Error())
	}
}
