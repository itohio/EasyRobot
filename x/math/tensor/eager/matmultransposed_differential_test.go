package eager

import (
	"fmt"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
)

// TestMatMulTransposedAgainstTheOriginal runs the method and originalMatMulTransposed on the same random
// operands, with the same dst variants and the same wrong inputs (a rank, a batch dimension, K or a data type
// that does not fit, empty matrices) and requires the same outcome in every detail the golden test describes:
// the type returned, its shape, strides and bits, where dst was written, and the text of a panic.
func TestMatMulTransposedAgainstTheOriginal(t *testing.T) {
	x := xs(20261224)
	n := func(k int) int { return int(x.next() % uint32(k)) }
	dim := func(max int) int {
		if n(40) == 0 {
			return 0
		}
		return 1 + n(max)
	}
	bad := 0
	for i := 0; i < 6000; i++ {
		batch := make([]int, n(3)) // rank 2 to 4
		for j := range batch {
			batch[j] = dim(3)
		}
		M, K, N := dim(9), dim(9), dim(9)
		ta, tb := n(2) == 1, n(2) == 1
		a, b := operands(uint32(i)+1, batch, M, K, N, ta, tb)
		other := types.Tensor(b)
		what := fmt.Sprintf("batch %v M=%d K=%d N=%d ta=%v tb=%v", batch, M, K, N, ta, tb)
		switch n(14) {
		case 0: // a batch dimension that does not fit
			if len(batch) > 0 {
				sh := append([]int(nil), b.shape...)
				sh[0]++
				other = fill(uint32(i)+7, sh...)
				what += " +batch"
			}
		case 1: // K that does not fit
			sh := append([]int(nil), b.shape...)
			sh[len(sh)-2]++
			other = fill(uint32(i)+7, sh...)
			what += " +K"
		case 2: // a rank that does not fit
			sh := append([]int(nil), b.shape...)
			if n(2) == 0 {
				sh = append([]int{2}, sh...)
			} else if len(sh) > 2 {
				sh = sh[1:]
			}
			other = fill(uint32(i)+7, sh...)
			what += " rank"
		case 3: // a data type that does not fit
			other = New(types.FP64, b.shape)
			what += " other FP64"
		case 4:
			a = New(types.FP64, a.shape)
			what += " t FP64"
		}
		rs := resultShape(batch, M, N)
		var dst func() types.Tensor
		switch v := n(10); v {
		case 0, 1, 2:
			dst = func() types.Tensor { return garbage(rs...) }
			what += " dst eager"
		case 3:
			dst = func() types.Tensor { g := garbage(rs...); return &g }
			what += " dst *Tensor"
		case 4:
			dst = func() types.Tensor { return wrapped{garbage(rs...)} }
			what += " dst foreign"
		case 5:
			wrong := append(append([]int(nil), rs...), 1)
			dst = func() types.Tensor { return garbage(wrong...) }
			what += " dst rank+1"
		case 6:
			wrong := append([]int(nil), rs...)
			wrong[len(wrong)-1]++
			dst = func() types.Tensor { return garbage(wrong...) }
			what += " dst N+1"
		case 7:
			dst = func() types.Tensor { return Tensor{} }
			what += " dst empty"
		default:
			dst = func() types.Tensor { return nil }
		}
		got := runWith(Tensor.MatMulTransposed, a, other, dst(), ta, tb)
		want := runWith(originalMatMulTransposed, a, other, dst(), ta, tb)
		if got != want {
			if bad++; bad <= 5 {
				t.Errorf("case %d (%s):\n got %s\nwant %s", i, what, got, want)
			}
		}
	}
	if bad > 5 {
		t.Errorf("... %d cases differ", bad)
	}
}
