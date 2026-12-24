package mat

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/require"
)

// mulRef is the product of the r x k matrix a and the k x c matrix b by the definition, in float64.
func mulRef(a, b [][]float32) [][]float32 {
	r, k, c := len(a), len(b), len(b[0])
	out := make([][]float32, r)
	for i := range out {
		out[i] = make([]float32, c)
		for j := 0; j < c; j++ {
			var s float64
			for x := 0; x < k; x++ {
				s += float64(a[i][x]) * float64(b[x][j])
			}
			out[i][j] = float32(s)
		}
	}
	return out
}

// smallInts fills r x c values from -4..4: products and sums of them are exact in float32, so the comparisons below
// are by equality whatever order the library adds in.
func smallInts(rng *rand.Rand, r, c int) [][]float32 {
	out := make([][]float32, r)
	for i := range out {
		out[i] = make([]float32, c)
		for j := range out[i] {
			out[i][j] = float32(rng.Intn(9) - 4)
		}
	}
	return out
}

// layout is a way for a Matrix to sit in memory.
type layout struct {
	name string
	// new makes a rows x cols Matrix holding v (nil: zeros).
	new func(rows, cols int, v [][]float32) Matrix
}

func fillFrom(m Matrix, v [][]float32) Matrix {
	for i := range v {
		copy(m[i], v[i])
	}
	return m
}

var layouts = []layout{
	{"contiguous", func(r, c int, v [][]float32) Matrix { return fillFrom(New(r, c), v) }},
	{"rows of separate arrays", func(r, c int, v [][]float32) Matrix {
		// every row is made one element longer than it is used, so that the rows never touch
		m := make(Matrix, r)
		for i := range m {
			m[i] = make([]float32, c+1)[:c]
		}
		return fillFrom(m, v)
	}},
	{"strided view of one array", func(r, c int, v [][]float32) Matrix {
		back := make([]float32, r*(c+3))
		m := make(Matrix, r)
		for i := range m {
			m[i] = back[i*(c+3) : i*(c+3)+c]
		}
		return fillFrom(m, v)
	}},
}

func TestLayoutsAreWhatTheyAreCalled(t *testing.T) {
	for _, l := range layouts {
		require.Equal(t, l.name == "contiguous", l.new(3, 2, nil).IsContiguous(), l.name)
	}
}

type mulShape struct{ r, k, c int }

var mulShapes = []mulShape{{2, 2, 2}, {2, 3, 2}, {3, 2, 3}, {1, 4, 3}, {4, 3, 1}, {3, 3, 3}}

func rowsOf(m Matrix) [][]float32 { return m }

// Mul puts a*b in the receiver and returns it, whether the receiver's rows follow each other in memory or not, and
// whether the operands do.
func TestMatrixMulWritesTheProductIntoAnyReceiver(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for _, recv := range layouts {
		for _, op := range layouts {
			for _, s := range mulShapes {
				t.Run(fmt.Sprintf("receiver %s/operands %s/%dx%d*%dx%d", recv.name, op.name, s.r, s.k, s.k, s.c), func(t *testing.T) {
					av, bv := smallInts(rng, s.r, s.k), smallInts(rng, s.k, s.c)
					want := mulRef(av, bv)
					m := recv.new(s.r, s.c, nil)
					got := m.Mul(op.new(s.r, s.k, av), op.new(s.k, s.c, bv))
					require.Equal(t, want, rowsOf(got.(Matrix)), "returned")
					require.Equal(t, want, rowsOf(m), "receiver")
				})
			}
		}
	}
}

// The receiver may be one of the operands, or both: the product is of what they held before.
func TestMatrixMulReceiverThatIsAnOperand(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	for _, l := range layouts {
		for _, which := range []string{"a", "b", "a and b"} {
			t.Run(l.name+"/receiver is "+which, func(t *testing.T) {
				av, bv := smallInts(rng, 3, 3), smallInts(rng, 3, 3)
				m := l.new(3, 3, nil)
				var a, b Matrix
				switch which {
				case "a":
					fillFrom(m, av)
					a, b = m, l.new(3, 3, bv)
					av = rowsCopy(m)
				case "b":
					fillFrom(m, bv)
					a, b = l.new(3, 3, av), m
					bv = rowsCopy(m)
				default:
					fillFrom(m, av)
					a, b = m, m
					bv = rowsCopy(m)
				}
				want := mulRef(av, bv)
				got := m.Mul(a, b)
				require.Equal(t, want, rowsOf(got.(Matrix)), "returned")
				require.Equal(t, want, rowsOf(m), "receiver")
			})
		}
	}
}

func rowsCopy(m Matrix) [][]float32 {
	out := make([][]float32, len(m))
	for i := range m {
		out[i] = append([]float32(nil), m[i]...)
	}
	return out
}

// A receiver larger than the product takes it in its top-left corner and keeps the rest as it was: more rows, more
// columns, or both.
func TestMatrixMulIntoALargerReceiverWritesTheTopLeftBlock(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	for _, l := range layouts {
		for _, size := range [][2]int{{3, 4}, {2, 4}, {3, 2}} {
			t.Run(fmt.Sprintf("%s/%dx%d", l.name, size[0], size[1]), func(t *testing.T) {
				av, bv := smallInts(rng, 2, 3), smallInts(rng, 3, 2)
				want := mulRef(av, bv)
				fill := make([][]float32, size[0])
				for i := range fill {
					fill[i] = make([]float32, size[1])
					for j := range fill[i] {
						fill[i][j] = 9
					}
				}
				m := l.new(size[0], size[1], fill)
				m.Mul(layouts[0].new(2, 3, av), layouts[0].new(3, 2, bv))
				for i := range fill {
					for j := range fill[i] {
						w := float32(9)
						if i < 2 && j < 2 {
							w = want[i][j]
						}
						require.Equal(t, w, m[i][j], "m[%d][%d]", i, j)
					}
				}
			})
		}
	}
}

// An operand that shares only one element with the receiver (its first element is the receiver's last) is still read
// before the receiver is written.
func TestMatrixMulOperandSharingOneElementWithTheReceiver(t *testing.T) {
	rng := rand.New(rand.NewSource(6))
	av, bv := smallInts(rng, 2, 2), smallInts(rng, 2, 2)
	back := make([]float32, 7)
	m := Matrix{back[0:2], back[2:4]}
	a := Matrix{back[3:5], back[5:7]} // a[0][0] is m[1][1]
	fillFrom(a, av)
	b := layouts[0].new(2, 2, bv)
	want := mulRef(rowsCopy(a), bv)
	require.Equal(t, want, rowsOf(m.Mul(a, b).(Matrix)))
	require.Equal(t, want, rowsOf(m))
}
