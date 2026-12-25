package layers

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
	"testing"

	"github.com/itohio/EasyRobot/x/math/nn/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	tensorTypes "github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// gradCheck describes one layer for checkLayerGradients.
//
// The check is the standard one. With a fixed random "upstream" gradient g, the loss is L = sum_i out_i * g_i, so every
// output element matters and dL/d(out) = g. The layer's analytic gradients (Backward(g): the input gradient and every
// parameter gradient) are compared, element by element, with central differences of L:
//
//	(L(w+h) - L(w-h)) / (wp - wm)       (wp, wm: the values actually stored for w+h and w-h)
//
// Why this form:
//   - central difference: the truncation error is O(h^2), not O(h) as for the one-sided quotient;
//   - the loss is summed in float64 from the layer's outputs, so the sum adds no rounding of its own;
//   - the divisor is the step that was really stored. w+h is rounded to the tensor's precision, and dividing by the
//     nominal 2h would put that rounding straight into the gradient;
//   - h = cbrt(eps) * max(1, |w|), the textbook optimum between truncation error (~h^2) and rounding error (~eps/h):
//     eps = 2^-23 (float32) gives h ~ 4.9e-3, eps = 2^-52 (float64) gives h ~ 6.1e-6.
type gradCheck struct {
	name  string
	layer types.Layer
	in    shape.Shape
	dtype tensorTypes.DataType // dtype of the input (and of the upstream gradient); FP32 or FP64
	// input returns the n input values; nil means uniform random values of magnitude 0.2-1.0 and random sign, which
	// keeps them away from the kinks of ReLU and the like (the step is far smaller than 0.2).
	input func(r *rand.Rand, n int) []float64
	// noInputGrad is set for layers whose input is not differentiable (token ids): only the parameters are checked.
	noInputGrad bool
	// tol overrides the default tolerance (see tolerance).
	tol float64
}

// tolerance is the bound on |num - ana| / max(floor, |num| + |ana|).
//   - FP64 forward: 1e-6. The truncation error of the central difference with h ~ 6e-6 is ~1e-11 relative, the rounding
//     error ~1e-10, so 1e-6 leaves four orders for layers that use float32 internally.
//   - FP32 forward: 1e-2. With h ~ 5e-3 the truncation error is ~1e-5 relative (smooth layers) and the rounding error of a
//     float32 forward pass is eps/h ~ 2.4e-5 times the size of L, so 1e-2 leaves two orders over both. The relative form
//     divides by |num| + |ana| (so the largest possible value of the error ratio is 1: totally different), with the floor
//     1e-6 for gradients that are zero.
func (c gradCheck) tolerance() float64 {
	if c.tol != 0 {
		return c.tol
	}
	if c.dtype == tensor.DTFP64 {
		return 1e-6
	}
	return 1e-2
}

const gradCheckFloor = 1e-6

// stepFor is the central-difference step for a value w in precision dtype.
func stepFor(dtype tensorTypes.DataType, w float64) float64 {
	cbrtEps := math.Cbrt(math.Pow(2, -23)) // float32
	if dtype == tensor.DTFP64 {
		cbrtEps = math.Cbrt(math.Pow(2, -52))
	}
	return cbrtEps * math.Max(1, math.Abs(w))
}

func relErr(num, ana float64) float64 {
	return math.Abs(num-ana) / math.Max(gradCheckFloor, math.Abs(num)+math.Abs(ana))
}

// gradCheckResult is what checkLayerGradients measured, for the logs and for tests of the check itself.
type gradCheckResult struct {
	worst   float64            // the largest relative error over everything checked
	byGroup map[string]float64 // largest relative error per group: "input", "param0", ...
	count   int                // number of gradient entries checked
}

// checkLayerGradients runs the check and fails the test for every entry whose relative error exceeds the tolerance
// (the first few per group are reported).
func checkLayerGradients(t *testing.T, c gradCheck) gradCheckResult {
	t.Helper()
	res := checkLayerGradientsRaw(t, c)
	tol := c.tolerance()
	for g, e := range res.byGroup {
		if e > tol {
			t.Errorf("%s: %s gradient: worst relative error %.3g exceeds %.3g", c.name, g, e, tol)
		}
	}
	t.Logf("%s (%s): %d gradient entries, worst relative error %.3g (tolerance %.3g)", c.name, dtypeName(c.dtype), res.count, res.worst, tol)
	return res
}

func dtypeName(d tensorTypes.DataType) string {
	if d == tensor.DTFP64 {
		return "FP64"
	}
	return "FP32"
}

func checkLayerGradientsRaw(t *testing.T, c gradCheck) gradCheckResult {
	t.Helper()
	r := rand.New(rand.NewSource(20261225))
	if err := c.layer.Init(c.in); err != nil {
		t.Fatalf("%s: Init: %v", c.name, err)
	}

	n := 1
	for _, d := range c.in {
		n *= d
	}
	vals := make([]float64, n)
	if c.input != nil {
		vals = c.input(r, n)
	} else {
		for i := range vals {
			vals[i] = (0.2 + 0.8*r.Float64()) * float64(1-2*r.Intn(2))
		}
	}
	x := tensor.New(c.dtype, c.in)
	for i, v := range vals {
		x.SetAt(v, i)
	}

	out, err := c.layer.Forward(x)
	if err != nil {
		t.Fatalf("%s: Forward: %v", c.name, err)
	}
	if out.DataType() != c.dtype {
		// The layer computes in another precision than the input (its buffers follow its own data type option, which a
		// layer without that option cannot be given): an FP64 check of it would only measure float32.
		panic(fmt.Sprintf("output is %s for a %s input", dtypeName(out.DataType()), dtypeName(c.dtype)))
	}
	g := tensor.New(c.dtype, out.Shape())
	gv := make([]float64, out.Size())
	for i := range gv {
		gv[i] = 2*r.Float64() - 1
		g.SetAt(gv[i], i)
	}
	loss := func() float64 {
		o, err := c.layer.Forward(x)
		if err != nil {
			t.Fatalf("%s: Forward: %v", c.name, err)
		}
		var s float64
		for i := range gv {
			s += o.At(i) * gv[i]
		}
		return s
	}

	// Analytic gradients, copied out before any other pass overwrites them.
	c.layer.ZeroGrad()
	gradIn, err := c.layer.Backward(g)
	if err != nil {
		t.Fatalf("%s: Backward: %v", c.name, err)
	}
	type paramCheck struct {
		idx  types.ParamIndex
		data tensorTypes.Tensor
		ana  []float64
	}
	var params []paramCheck
	for idx, p := range c.layer.Parameters() {
		if tensor.IsNil(p.Data) || tensor.IsNil(p.Grad) {
			continue
		}
		ana := make([]float64, p.Grad.Size())
		for i := range ana {
			ana[i] = p.Grad.At(i)
		}
		params = append(params, paramCheck{idx, p.Data, ana})
	}
	sort.Slice(params, func(i, j int) bool { return params[i].idx < params[j].idx })
	var inAna []float64
	if !c.noInputGrad {
		if tensor.IsNil(gradIn) || gradIn.Size() != n {
			t.Fatalf("%s: Backward returned an input gradient of the wrong size", c.name)
		}
		inAna = make([]float64, n)
		for i := range inAna {
			inAna[i] = gradIn.At(i)
		}
	}

	res := gradCheckResult{byGroup: map[string]float64{}}
	record := func(group string, i int, num, ana float64) {
		e := relErr(num, ana)
		res.count++
		if e > res.worst {
			res.worst = e
		}
		if e > res.byGroup[group] {
			res.byGroup[group] = e
		}
		if e > c.tolerance() && res.byGroup[group] == e {
			t.Logf("%s: %s[%d]: analytic %.8g numeric %.8g (relative error %.3g)", c.name, group, i, ana, num, e)
		}
	}
	numeric := func(target tensorTypes.Tensor, i int) float64 {
		w := target.At(i)
		h := stepFor(c.dtype, w)
		target.SetAt(w+h, i)
		wp := target.At(i)
		lp := loss()
		target.SetAt(w-h, i)
		wm := target.At(i)
		lm := loss()
		target.SetAt(w, i)
		return (lp - lm) / (wp - wm)
	}
	for pi, p := range params {
		group := "param" + string(rune('0'+pi))
		res.byGroup[group] = 0
		for i, ana := range p.ana {
			record(group, i, numeric(p.data, i), ana)
		}
	}
	if !c.noInputGrad {
		res.byGroup["input"] = 0
		for i, ana := range inAna {
			record("input", i, numeric(x, i), ana)
		}
	}
	return res
}

// checkBothPrecisions runs the check in FP32 and in FP64 (tighter tolerance) for the layer made by build. FP64 is an
// extra: a layer without FP64 kernels panics (an "unsupported data type" panic, or a failed []float32 assertion). That is
// logged as "no FP64" with the panic value, and the FP32 check, which has already run, stays the check. It reports
// whether the FP64 check ran.
func checkBothPrecisions(t *testing.T, build func(dt tensorTypes.DataType) gradCheck) (fp64 bool) {
	t.Helper()
	checkLayerGradients(t, build(tensor.DTFP32))
	defer func() {
		if r := recover(); r != nil {
			t.Logf("%s: no FP64 (the layer panics with %v); the FP32 check ran", build(tensor.DTFP32).name, r)
			fp64 = false
		}
	}()
	checkLayerGradients(t, build(tensor.DTFP64))
	return true
}
