package compile

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

func gconv(kind qnet.Kind, k, s int, pad qi8.Padding, in, out qi8.Shape) *qnet.Layer {
	q := qnet.Quant{Scale: 0.5, ZP: -3}
	return &qnet.Layer{Kind: kind, KH: k, KW: k, StrideH: s, StrideW: s, Padding: pad, In: in, Out: out, InQ: q, OutQ: q}
}

func gpool(kind qnet.Kind, k int, in, out qi8.Shape, q qnet.Quant) *qnet.Layer {
	return &qnet.Layer{Kind: kind, KH: k, KW: k, StrideH: k, StrideW: k, Padding: qi8.PaddingValid, In: in, Out: out, InQ: q, OutQ: q}
}

func gpad(in, out qi8.Shape, v int8, q qnet.Quant) *qnet.Layer {
	return &qnet.Layer{Kind: qnet.Pad, Pads: [6]int{1, 1, 1, 1, 0, 0}, PadValue: v, In: in, Out: out, InQ: q, OutQ: q}
}

// geometryCases returns every branch of geometry, in a fixed order.
func geometryCases() (names []string, run func(i int) (lowered, error)) {
	sh := func(h, w, c int) qi8.Shape { return qi8.Shape{H: h, W: w, C: c} }
	q := qnet.Quant{Scale: 0.5, ZP: -3}
	type tc struct {
		name string
		l    *qnet.Layer
		f    Fuse
	}
	var cs []tc
	add := func(name string, l *qnet.Layer, f Fuse) { cs = append(cs, tc{name, l, f}) }
	s8 := sh(8, 8, 4)
	dw := func(k, s int, pad qi8.Padding, in, out qi8.Shape) *qnet.Layer {
		return gconv(qnet.DepthwiseConv2D, k, s, pad, in, out)
	}

	add("s1 1x1", gconv(qnet.Conv2D, 1, 1, qi8.PaddingValid, s8, s8), Fuse{})
	add("s1 3x3 same", gconv(qnet.Conv2D, 3, 1, qi8.PaddingSame, s8, s8), Fuse{})
	add("s1 3x3 valid refused", gconv(qnet.Conv2D, 3, 1, qi8.PaddingValid, s8, sh(6, 6, 4)), Fuse{})
	add("s1 output differs", gconv(qnet.Conv2D, 1, 1, qi8.PaddingValid, s8, sh(4, 4, 4)), Fuse{})
	add("s1 max pool 2", gconv(qnet.Conv2D, 3, 1, qi8.PaddingSame, s8, s8), Fuse{Pool: gpool(qnet.MaxPool2D, 2, s8, sh(4, 4, 4), q)})
	add("s1 avg pool 2", gconv(qnet.Conv2D, 3, 1, qi8.PaddingSame, s8, s8), Fuse{Pool: gpool(qnet.AvgPool2D, 2, s8, sh(4, 4, 4), q)})
	add("s1 max pool 4", gconv(qnet.Conv2D, 3, 1, qi8.PaddingSame, s8, s8), Fuse{Pool: gpool(qnet.MaxPool2D, 4, s8, sh(2, 2, 4), q)})
	add("s1 avg pool 4", gconv(qnet.Conv2D, 3, 1, qi8.PaddingSame, s8, s8), Fuse{Pool: gpool(qnet.AvgPool2D, 4, s8, sh(2, 2, 4), q)})
	add("s1 pool 3 refused", gconv(qnet.Conv2D, 3, 1, qi8.PaddingSame, s8, s8), Fuse{Pool: gpool(qnet.MaxPool2D, 3, s8, sh(2, 2, 4), q)})
	add("s1 pool kind refused", gconv(qnet.Conv2D, 3, 1, qi8.PaddingSame, s8, s8), Fuse{Pool: gpool(qnet.ReLU, 2, s8, sh(4, 4, 4), q)})
	add("s1 pool not chaining", gconv(qnet.Conv2D, 3, 1, qi8.PaddingSame, s8, s8), Fuse{Pool: gpool(qnet.MaxPool2D, 2, s8, sh(4, 4, 5), q)})
	add("s1 pool quant", gconv(qnet.Conv2D, 3, 1, qi8.PaddingSame, s8, s8), Fuse{Pool: gpool(qnet.MaxPool2D, 2, s8, sh(4, 4, 4), qnet.Quant{Scale: 1, ZP: 0})})
	add("s1 pool on odd size", gconv(qnet.Conv2D, 3, 1, qi8.PaddingSame, sh(9, 8, 4), sh(9, 8, 4)), Fuse{Pool: gpool(qnet.MaxPool2D, 2, sh(9, 8, 4), sh(4, 4, 4), q)})
	add("s1 pool on depthwise", dw(3, 1, qi8.PaddingSame, s8, s8), Fuse{Pool: gpool(qnet.MaxPool2D, 2, s8, sh(4, 4, 4), q)})
	add("s1 with Pad", gconv(qnet.Conv2D, 1, 1, qi8.PaddingValid, s8, s8), Fuse{Pad: gpad(s8, s8, 0, q)})
	add("bad stride 3", gconv(qnet.Conv2D, 1, 3, qi8.PaddingValid, s8, s8), Fuse{})
	l := gconv(qnet.Conv2D, 1, 1, qi8.PaddingValid, s8, s8)
	l.StrideW = 2
	add("stride 1x2", l, Fuse{})
	add("Full on s1", gconv(qnet.Conv2D, 3, 1, qi8.PaddingSame, s8, s8), Fuse{Full: true})
	add("OddSample alone", gconv(qnet.Conv2D, 1, 1, qi8.PaddingValid, s8, s8), Fuse{OddSample: true})
	add("subsample", gconv(qnet.Conv2D, 1, 1, qi8.PaddingValid, sh(4, 4, 4), sh(4, 4, 4)), Fuse{Subsample: true})
	add("subsample odd", gconv(qnet.Conv2D, 1, 1, qi8.PaddingValid, sh(4, 4, 4), sh(4, 4, 4)), Fuse{Subsample: true, OddSample: true})
	add("subsample 3x3 refused", gconv(qnet.Conv2D, 3, 1, qi8.PaddingSame, sh(4, 4, 4), sh(4, 4, 4)), Fuse{Subsample: true})
	add("subsample output differs", gconv(qnet.Conv2D, 1, 1, qi8.PaddingValid, sh(4, 4, 4), sh(2, 2, 4)), Fuse{Subsample: true})
	add("subsample with pool", gconv(qnet.Conv2D, 1, 1, qi8.PaddingValid, sh(4, 4, 4), sh(4, 4, 4)), Fuse{Subsample: true, Pool: gpool(qnet.MaxPool2D, 2, sh(4, 4, 4), sh(2, 2, 4), q)})
	pin, pout := sh(8, 8, 4), sh(10, 10, 4)
	add("s2 3x3 valid with Pad", gconv(qnet.Conv2D, 3, 2, qi8.PaddingValid, pout, sh(4, 4, 4)), Fuse{Pad: gpad(pin, pout, 5, q)})
	add("s2 3x3 valid no Pad", gconv(qnet.Conv2D, 3, 2, qi8.PaddingValid, pout, sh(4, 4, 4)), Fuse{})
	bad := gpad(pin, pout, 5, q)
	bad.Pads = [6]int{0, 2, 0, 2, 0, 0}
	add("s2 3x3 wrong Pad", gconv(qnet.Conv2D, 3, 2, qi8.PaddingValid, pout, sh(4, 4, 4)), Fuse{Pad: bad})
	add("s2 3x3 Pad not chaining", gconv(qnet.Conv2D, 3, 2, qi8.PaddingValid, pout, sh(4, 4, 4)), Fuse{Pad: gpad(sh(8, 8, 3), pout, 5, q)})
	add("s2 3x3 Pad quant", gconv(qnet.Conv2D, 3, 2, qi8.PaddingValid, pout, sh(4, 4, 4)), Fuse{Pad: gpad(pin, pout, 5, qnet.Quant{Scale: 9, ZP: 1})})
	add("s2 odd size", gconv(qnet.Conv2D, 3, 2, qi8.PaddingValid, sh(10, 9, 4), sh(4, 4, 4)), Fuse{Pad: gpad(sh(8, 7, 4), sh(10, 9, 4), 0, q)})
	add("s2 output differs", gconv(qnet.Conv2D, 3, 2, qi8.PaddingValid, pout, sh(5, 5, 4)), Fuse{Pad: gpad(pin, pout, 5, q)})
	add("s2 1x1", gconv(qnet.Conv2D, 1, 2, qi8.PaddingValid, s8, sh(4, 4, 4)), Fuse{})
	add("s2 1x1 with Pad", gconv(qnet.Conv2D, 1, 2, qi8.PaddingValid, s8, sh(4, 4, 4)), Fuse{Pad: gpad(s8, s8, 0, q)})
	add("s2 pool refused", gconv(qnet.Conv2D, 1, 2, qi8.PaddingValid, s8, sh(4, 4, 4)), Fuse{Pool: gpool(qnet.MaxPool2D, 2, sh(4, 4, 4), sh(2, 2, 4), q)})
	add("s2 3x3 same full", gconv(qnet.Conv2D, 3, 2, qi8.PaddingSame, s8, sh(4, 4, 4)), Fuse{Full: true})
	add("s2 3x3 same not full", gconv(qnet.Conv2D, 3, 2, qi8.PaddingSame, s8, sh(4, 4, 4)), Fuse{})
	add("s2 3x3 same odd", gconv(qnet.Conv2D, 3, 2, qi8.PaddingSame, sh(7, 8, 4), sh(4, 4, 4)), Fuse{Full: true})
	add("s2 dw 1x1 full", dw(1, 2, qi8.PaddingValid, s8, sh(4, 4, 4)), Fuse{Full: true})
	add("s2 3x3 same with Pad", gconv(qnet.Conv2D, 3, 2, qi8.PaddingSame, s8, sh(4, 4, 4)), Fuse{Full: true, Pad: gpad(s8, s8, 0, q)})
	add("s2 dw full", dw(3, 2, qi8.PaddingValid, pout, sh(4, 4, 4)), Fuse{Full: true, Pad: gpad(pin, pout, -7, q)})
	add("s2 dw not full", dw(3, 2, qi8.PaddingValid, pout, sh(4, 4, 4)), Fuse{Pad: gpad(pin, pout, -7, q)})
	add("s2 dw pool", dw(3, 2, qi8.PaddingValid, pout, sh(4, 4, 4)), Fuse{Full: true, Pool: gpool(qnet.MaxPool2D, 2, sh(4, 4, 4), sh(2, 2, 4), q)})
	add("Full on s2 valid regular", gconv(qnet.Conv2D, 3, 2, qi8.PaddingValid, pout, sh(4, 4, 4)), Fuse{Full: true, Pad: gpad(pin, pout, 5, q)})
	add("s2 3x3 padding other", gconv(qnet.Conv2D, 3, 2, qi8.Padding(9), s8, sh(4, 4, 4)), Fuse{})

	for _, c := range cs {
		names = append(names, c.name)
	}
	return names, func(i int) (lowered, error) { return geometry(cs[i].l, cs[i].f) }
}

func TestGeometryCharacterisation(t *testing.T) {
	names, run := geometryCases()
	var b strings.Builder
	for i, name := range names {
		g, err := run(i)
		if err != nil {
			fmt.Fprintf(&b, "%s: error: %v\n", name, err)
			continue
		}
		fmt.Fprintf(&b, "%s: %+v\n", name, g)
	}
	want, err := os.ReadFile("testdata/geometry.golden")
	if err != nil {
		t.Fatal(err)
	}
	got, w := strings.Split(b.String(), "\n"), strings.Split(string(want), "\n")
	if !slices.Equal(got, w) {
		t.Errorf("geometry results differ from testdata/geometry.golden:\n--- got ---\n%s--- want ---\n%s", b.String(), want)
	}
}
