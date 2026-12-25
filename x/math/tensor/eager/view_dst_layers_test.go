package eager

import (
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// layerViewOps are the rows of TestOpsOnSliceViews for the convolutions, pooling, normalisations and reductions. The
// receiver is the input, the operand the kernel or the gradient; parameters (bias, gamma, beta) are contiguous constants.
func layerViewOps() []viewOp {
	sh := shape.NewShape
	k2, s2, p0 := []int{2, 2}, []int{1, 1}, []int{0, 0}
	bias3, gamma3, beta3 := filled(sh(3), 3), filled(sh(3), 4), filled(sh(3), 5)
	gamma4, beta4 := filled(sh(4), 6), filled(sh(4), 7)
	signedOps["Conv2D"], signedOps["BatchNormForward"] = true, true

	// copying the result of an operation that returns a new tensor into the dst it is given
	into := func(dst, result types.Tensor) types.Tensor { return dst.Copy(result) }
	// indices of the max pool of x (a contiguous copy of the receiver), as the operand of the backward pass
	indicesOf := func(x types.Tensor) types.Tensor {
		c := New(types.FP32, x.Shape())
		c.Copy(x)
		_, idx := c.MaxPool2DWithIndices(nil, nil, k2, k2, p0)
		return idx
	}
	ops := []viewOp{
		{"Conv2D", sh(1, 2, 5, 5), sh(3, 2, 2, 2), sh(1, 3, 4, 4), func(a, b, dst types.Tensor) types.Tensor { return a.Conv2D(dst, b, bias3, s2, p0) }},
		{"Conv1D", sh(2, 2, 6), sh(3, 2, 3), sh(2, 3, 4), func(a, b, dst types.Tensor) types.Tensor { return a.Conv1D(dst, b, bias3, 1, 0) }},
		{"Conv2DKernelGrad", sh(1, 2, 5, 5), sh(1, 3, 4, 4), sh(3, 2, 2, 2), func(a, b, dst types.Tensor) types.Tensor {
			return a.Conv2DKernelGrad(dst, b, New(types.FP32, sh(3, 2, 2, 2)), s2, p0)
		}},
		{"Conv1DKernelGrad", sh(2, 2, 6), sh(2, 3, 4), sh(3, 2, 3), func(a, b, dst types.Tensor) types.Tensor {
			return a.Conv1DKernelGrad(dst, b, New(types.FP32, sh(3, 2, 3)), 1, 0)
		}},
		{"Conv2DTransposed", sh(1, 2, 3, 3), sh(2, 3, 2, 2), sh(1, 3, 4, 4), func(a, b, dst types.Tensor) types.Tensor {
			return a.Conv2DTransposed(dst, b, bias3, s2, p0)
		}},
		{"Conv1DTransposed", sh(2, 2, 4), sh(2, 3, 3), sh(2, 3, 6), func(a, b, dst types.Tensor) types.Tensor {
			return into(dst, a.(Tensor).Conv1DTransposed(b, bias3, 1, 0))
		}},
		{"DepthwiseConv2D", sh(1, 2, 5, 5), sh(2, 1, 2, 2), sh(1, 2, 4, 4), func(a, b, dst types.Tensor) types.Tensor {
			return into(dst, a.(Tensor).DepthwiseConv2D(b, nil, s2, p0))
		}},
		{"GroupConv2D", sh(1, 4, 5, 5), sh(2, 2, 2, 2), sh(1, 2, 4, 4), func(a, b, dst types.Tensor) types.Tensor {
			return into(dst, a.(Tensor).GroupConv2D(b, nil, s2, p0, 2))
		}},
		{"DilatedConv2D", sh(1, 2, 5, 5), sh(3, 2, 2, 2), sh(1, 3, 3, 3), func(a, b, dst types.Tensor) types.Tensor {
			return into(dst, a.(Tensor).DilatedConv2D(b, nil, s2, p0, []int{2, 2}))
		}},
		{"Conv3D", sh(1, 2, 4, 4, 4), sh(3, 2, 2, 2, 2), sh(1, 3, 3, 3, 3), func(a, b, dst types.Tensor) types.Tensor {
			return into(dst, a.(Tensor).Conv3D(b, nil, []int{1, 1, 1}, []int{0, 0, 0}))
		}},
		{"Im2Col", sh(1, 2, 4, 4), sh(1), sh(9, 8), func(a, b, dst types.Tensor) types.Tensor { return a.Im2Col(dst, k2, s2, p0) }},
		{"Col2Im", sh(9, 8), sh(1), sh(1, 2, 4, 4), func(a, b, dst types.Tensor) types.Tensor {
			return a.Col2Im(dst, []int{1, 2, 4, 4}, k2, s2, p0)
		}},
		{"Pad", sh(2, 3), sh(1), sh(4, 5), func(a, b, dst types.Tensor) types.Tensor { return a.Pad(dst, []int{1, 1, 1, 1}, 0.5) }},
		{"PadTo", sh(2, 3), sh(1), sh(4, 5), func(a, b, dst types.Tensor) types.Tensor { return a.(Tensor).PadTo(dst, []int{1, 1, 1, 1}, 0.5) }},
		{"Unpad", sh(4, 5), sh(1), sh(2, 3), func(a, b, dst types.Tensor) types.Tensor { return a.Unpad(dst, []int{1, 1, 1, 1}) }},

		{"AvgPool2D", sh(1, 2, 4, 4), sh(1), sh(1, 2, 2, 2), func(a, b, dst types.Tensor) types.Tensor { return a.AvgPool2D(dst, k2, k2, p0) }},
		{"AvgPool2DBackward", sh(1, 2, 4, 4), sh(1, 2, 2, 2), sh(1, 2, 4, 4), func(a, b, dst types.Tensor) types.Tensor {
			return a.AvgPool2DBackward(dst, b, k2, k2, p0)
		}},
		{"GlobalAvgPool2D", sh(2, 3, 4, 4), sh(1), sh(2, 3), func(a, b, dst types.Tensor) types.Tensor { return a.GlobalAvgPool2D(dst) }},
		{"AdaptiveAvgPool2D", sh(1, 2, 5, 5), sh(1), sh(1, 2, 2, 2), func(a, b, dst types.Tensor) types.Tensor {
			return a.AdaptiveAvgPool2D(dst, []int{2, 2})
		}},
		{"MaxPool2D", sh(1, 2, 4, 4), sh(1), sh(1, 2, 2, 2), func(a, b, dst types.Tensor) types.Tensor { return a.MaxPool2D(dst, k2, k2, p0) }},
		{"MaxPool2DWithIndices values", sh(1, 2, 4, 4), sh(1), sh(1, 2, 2, 2), func(a, b, dst types.Tensor) types.Tensor {
			r, _ := a.MaxPool2DWithIndices(dst, nil, k2, k2, p0)
			return r
		}},
		{"MaxPool2DWithIndices indices", sh(1, 2, 4, 4), sh(1), sh(1, 2, 2, 2), func(a, b, dst types.Tensor) types.Tensor {
			_, idx := a.MaxPool2DWithIndices(nil, nil, k2, k2, p0)
			for i := 0; i < idx.Size(); i++ {
				dst.SetAt(idx.At(i), i)
			}
			return dst
		}},
		{"MaxPool2DBackward", sh(1, 2, 4, 4), sh(1, 2, 2, 2), sh(1, 2, 4, 4), func(a, b, dst types.Tensor) types.Tensor {
			return a.MaxPool2DBackward(dst, b, indicesOf(a), k2, k2, p0)
		}},

		{"BatchNormForward", sh(4, 3), sh(1), sh(4, 3), func(a, b, dst types.Tensor) types.Tensor { return a.BatchNormForward(dst, gamma3, beta3, 1e-5) }},
		{"BatchNormGrad", sh(4, 3), sh(4, 3), sh(4, 3), func(a, b, dst types.Tensor) types.Tensor {
			gi, _, _ := a.BatchNormGrad(dst, nil, nil, b, a, gamma3, 1e-5)
			return gi
		}},
		{"LayerNormForward", sh(4, 3), sh(1), sh(4, 3), func(a, b, dst types.Tensor) types.Tensor { return a.LayerNormForward(dst, gamma3, beta3, 1e-5) }},
		{"LayerNormGrad", sh(4, 3), sh(4, 3), sh(4, 3), func(a, b, dst types.Tensor) types.Tensor {
			gi, _, _ := a.LayerNormGrad(dst, nil, nil, b, a, gamma3, 1e-5)
			return gi
		}},
		{"RMSNormForward", sh(4, 3), sh(1), sh(4, 3), func(a, b, dst types.Tensor) types.Tensor { return a.RMSNormForward(dst, gamma3, 1e-5) }},
		{"RMSNormGrad", sh(4, 3), sh(4, 3), sh(4, 3), func(a, b, dst types.Tensor) types.Tensor {
			gi, _ := a.RMSNormGrad(dst, nil, b, a, gamma3, 1e-5)
			return gi
		}},
		{"InstanceNorm2D", sh(2, 3, 4, 4), sh(1), sh(2, 3, 4, 4), func(a, b, dst types.Tensor) types.Tensor { return a.InstanceNorm2D(dst, gamma3, beta3, 1e-5) }},
		{"InstanceNorm2DGrad", sh(2, 3, 4, 4), sh(2, 3, 4, 4), sh(2, 3, 4, 4), func(a, b, dst types.Tensor) types.Tensor {
			gi, _, _ := a.InstanceNorm2DGrad(dst, nil, nil, b, a, gamma3, 1e-5)
			return gi
		}},
		{"GroupNormForward", sh(2, 4, 3, 3), sh(1), sh(2, 4, 3, 3), func(a, b, dst types.Tensor) types.Tensor { return a.GroupNormForward(dst, gamma4, beta4, 2, 1e-5) }},
		{"GroupNormGrad", sh(2, 4, 3, 3), sh(2, 4, 3, 3), sh(2, 4, 3, 3), func(a, b, dst types.Tensor) types.Tensor {
			gi, _, _ := a.GroupNormGrad(dst, nil, nil, b, a, gamma4, 2, 1e-5)
			return gi
		}},
	}
	// reductions along each dimension of a matrix and of a rank 3 tensor
	m, c3 := sh(3, 4), sh(2, 3, 4)
	for _, r := range []struct {
		name string
		f    func(a, dst types.Tensor, dims []int) types.Tensor
	}{
		{"Sum", func(a, dst types.Tensor, dims []int) types.Tensor { return a.Sum(dst, dims) }},
		{"Mean", func(a, dst types.Tensor, dims []int) types.Tensor { return a.Mean(dst, dims) }},
		{"Max", func(a, dst types.Tensor, dims []int) types.Tensor { return a.Max(dst, dims) }},
		{"Min", func(a, dst types.Tensor, dims []int) types.Tensor { return a.Min(dst, dims) }},
	} {
		r := r
		for dim := 0; dim < 2; dim++ {
			dim := dim
			out := sh(4)
			if dim == 1 {
				out = sh(3)
			}
			ops = append(ops, viewOp{r.name + " dim " + string(rune('0'+dim)) + " of a matrix", m, sh(1), out, func(a, b, dst types.Tensor) types.Tensor { return r.f(a, dst, []int{dim}) }})
		}
		for dim, out := range []shape.Shape{sh(3, 4), sh(2, 4), sh(2, 3)} {
			dim := dim
			ops = append(ops, viewOp{r.name + " dim " + string(rune('0'+dim)) + " of rank 3", c3, sh(1), out, func(a, b, dst types.Tensor) types.Tensor { return r.f(a, dst, []int{dim}) }})
		}
	}
	for _, r := range []struct {
		name string
		f    func(a, dst types.Tensor, dim int) types.Tensor
	}{
		{"ArgMax", func(a, dst types.Tensor, dim int) types.Tensor { return a.ArgMax(dst, dim) }},
		{"ArgMin", func(a, dst types.Tensor, dim int) types.Tensor { return a.ArgMin(dst, dim) }},
	} {
		r := r
		for dim, out := range []shape.Shape{sh(4), sh(3)} {
			dim := dim
			ops = append(ops, viewOp{r.name + " dim " + string(rune('0'+dim)), m, sh(1), out, func(a, b, dst types.Tensor) types.Tensor { return r.f(a, dst, dim) }})
		}
	}
	for _, name := range []string{"Conv1DTransposed", "DepthwiseConv2D", "GroupConv2D", "DilatedConv2D", "Conv3D", "MaxPool2DWithIndices indices"} {
		noDstOps[name] = true
	}
	return ops
}
