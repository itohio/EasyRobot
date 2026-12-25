package compile

import (
	"crypto/sha256"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

// lparams gives l deterministic weights, requantisation, bias and a full clamp, sized for its kind and shapes.
func lparams(l *qnet.Layer) *qnet.Layer {
	oc, ic := l.Out.C, l.In.C
	nw := l.KH * l.KW * ic * oc
	if l.Kind == qnet.DepthwiseConv2D {
		nw = l.KH * l.KW * ic
	}
	l.Weights = make([]int8, nw)
	for i := range l.Weights {
		l.Weights[i] = int8(i*7%251 - 125)
	}
	l.Requant = make([]qi8.Requant, oc)
	l.Bias = make([]int32, oc)
	for c := range oc {
		l.Requant[c], _ = qi8.QuantizeMultiplier(0.004 * float64(c+1))
		l.Bias[c] = int32(c*911 - 2000)
	}
	l.ActMin, l.ActMax = -128, 127
	return l
}

func lact(kind qnet.Kind, in qi8.Shape, q qnet.Quant) *qnet.Layer {
	return &qnet.Layer{Kind: kind, In: in, Out: in, InQ: q, OutQ: q}
}

// lowerCases lists Lower's branches in a fixed order, each with its input layer (with parameters) and Fuse.
func lowerCases() (names []string, run func(i int) (Conv, error)) {
	sh := func(h, w, c int) qi8.Shape { return qi8.Shape{H: h, W: w, C: c} }
	q := qnet.Quant{Scale: 0.5, ZP: -3}
	type tc struct {
		name string
		l    *qnet.Layer
		f    Fuse
	}
	var cs []tc
	add := func(name string, l *qnet.Layer, f Fuse) { cs = append(cs, tc{name, lparams(l), f}) }
	s8 := sh(8, 8, 4)
	dw := func(k, s int, pad qi8.Padding, in, out qi8.Shape) *qnet.Layer {
		return gconv(qnet.DepthwiseConv2D, k, s, pad, in, out)
	}
	conv := func(k, s int, pad qi8.Padding, in, out qi8.Shape) *qnet.Layer {
		return gconv(qnet.Conv2D, k, s, pad, in, out)
	}

	add("1x1", conv(1, 1, qi8.PaddingValid, s8, s8), Fuse{})
	add("3x3 same", conv(3, 1, qi8.PaddingSame, s8, sh(8, 8, 6)), Fuse{})
	add("dw 3x3 same", dw(3, 1, qi8.PaddingSame, s8, s8), Fuse{})
	add("3x3 + max pool 2", conv(3, 1, qi8.PaddingSame, s8, s8), Fuse{Pool: gpool(qnet.MaxPool2D, 2, s8, sh(4, 4, 4), q)})
	add("3x3 + avg pool 4", conv(3, 1, qi8.PaddingSame, s8, s8), Fuse{Pool: gpool(qnet.AvgPool2D, 4, s8, sh(2, 2, 4), q)})
	add("3x3 + ReLU", conv(3, 1, qi8.PaddingSame, s8, s8), Fuse{Act: lact(qnet.ReLU, s8, q)})
	add("3x3 + ReLU6", conv(3, 1, qi8.PaddingSame, s8, s8), Fuse{Act: lact(qnet.ReLU6, s8, q)})
	add("3x3 + logistic refused", conv(3, 1, qi8.PaddingSame, s8, s8), Fuse{Act: lact(qnet.Logistic, s8, q)})
	add("3x3 + act not chaining", conv(3, 1, qi8.PaddingSame, s8, s8), Fuse{Act: lact(qnet.ReLU, s8, qnet.Quant{Scale: 2, ZP: 0})})
	pin, pout := sh(8, 8, 4), sh(10, 10, 4)
	add("s2 3x3 valid + Pad", conv(3, 2, qi8.PaddingValid, pout, sh(4, 4, 4)), Fuse{Pad: gpad(pin, pout, 5, q)})
	add("s2 dw full + Pad", dw(3, 2, qi8.PaddingValid, pout, sh(4, 4, 4)), Fuse{Full: true, Pad: gpad(pin, pout, -7, q)})
	add("s2 3x3 same full", conv(3, 2, qi8.PaddingSame, s8, sh(4, 4, 4)), Fuse{Full: true})
	add("1x1 subsample", conv(1, 1, qi8.PaddingValid, sh(4, 4, 4), sh(4, 4, 4)), Fuse{Subsample: true})
	add("1x1 subsample odd", conv(1, 1, qi8.PaddingValid, sh(4, 4, 4), sh(4, 4, 4)), Fuse{Subsample: true, OddSample: true})
	small := sh(2, 2, 4)
	add("widen 3x3 same on 2x2", conv(3, 1, qi8.PaddingSame, small, small), Fuse{Widen: true})
	add("widen pool refused", conv(3, 1, qi8.PaddingSame, small, small), Fuse{Widen: true, Pool: gpool(qnet.MaxPool2D, 2, small, sh(1, 1, 4), q)})
	add("widen on a wide map", conv(3, 1, qi8.PaddingSame, s8, s8), Fuse{Widen: true})
	wz := conv(3, 1, qi8.PaddingSame, s8, s8)
	wz.WZP = 3
	add("weight zero point", wz, Fuse{})
	rt := conv(3, 1, qi8.PaddingSame, s8, s8)
	rt.Round = qi8.RoundTFLite
	add("RoundTFLite", rt, Fuse{})

	// refusals of Lower itself
	add("kind", gconv(qnet.FullyConnected, 1, 1, qi8.PaddingValid, s8, s8), Fuse{})
	add("5x5", conv(5, 1, qi8.PaddingSame, s8, s8), Fuse{})
	rect := conv(3, 1, qi8.PaddingSame, s8, s8)
	rect.KW = 1
	add("3x1", rect, Fuse{})
	add("dw 1x1", dw(1, 1, qi8.PaddingValid, s8, s8), Fuse{})
	add("max rows", conv(1, 1, qi8.PaddingValid, sh(maxRows, 8, 1), sh(maxRows, 8, 1)), Fuse{})
	add("one row too many", conv(1, 1, qi8.PaddingValid, sh(maxRows+1, 8, 1), sh(maxRows+1, 8, 1)), Fuse{})
	add("tall input", conv(1, 1, qi8.PaddingValid, sh(maxRows+2, 8, 1), sh(maxRows+2, 8, 1)), Fuse{})
	add("dw multiplier 2", dw(3, 1, qi8.PaddingSame, s8, sh(8, 8, 8)), Fuse{})
	for _, r := range []struct {
		name string
		mod  func(l *qnet.Layer)
	}{
		{"short weights", func(l *qnet.Layer) { l.Weights = l.Weights[1:] }},
		{"short requant", func(l *qnet.Layer) { l.Requant = l.Requant[1:] }},
		{"short bias", func(l *qnet.Layer) { l.Bias = l.Bias[1:] }},
		{"clamp reversed", func(l *qnet.Layer) { l.ActMin, l.ActMax = 5, -5 }},
	} {
		l := lparams(conv(3, 1, qi8.PaddingSame, s8, s8))
		r.mod(l)
		cs = append(cs, tc{r.name, l, Fuse{}})
	}
	nilBias := lparams(conv(3, 1, qi8.PaddingSame, s8, s8))
	nilBias.Bias = nil
	cs = append(cs, tc{"nil bias", nilBias, Fuse{}})

	for _, c := range cs {
		names = append(names, c.name)
	}
	return names, func(i int) (Conv, error) { return Lower(cs[i].l, cs[i].f, 0, 16384) }
}

// TestLowerCharacterisation pins Lower: for each case, the error text, or a digest of the whole Conv (the layer args,
// weights, BN and activation tables) with the table sizes, against testdata/lower.golden. Set LOWER_GOLDEN_UPDATE=1 to
// rewrite the golden after an intended change.
func TestLowerCharacterisation(t *testing.T) {
	names, run := lowerCases()
	var b strings.Builder
	for i, name := range names {
		c, err := run(i)
		if err != nil {
			fmt.Fprintf(&b, "%s: error: %v\n", name, err)
			continue
		}
		h := sha256.Sum256([]byte(fmt.Sprintf("%+v|%x|%x|%x", c.Args, c.Weights, c.BN, c.Act)))
		fmt.Fprintf(&b, "%s: %x weights %d bn %d act %d\n", name, h[:8], len(c.Weights), len(c.BN), len(c.Act))
	}
	if os.Getenv("LOWER_GOLDEN_UPDATE") != "" {
		if err := os.WriteFile("testdata/lower.golden", []byte(b.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile("testdata/lower.golden")
	if err != nil {
		t.Fatal(err)
	}
	got, w := strings.Split(b.String(), "\n"), strings.Split(string(want), "\n")
	if !slices.Equal(got, w) {
		t.Errorf("Lower results differ from testdata/lower.golden:\n--- got ---\n%s--- want ---\n%s", b.String(), want)
	}
}
