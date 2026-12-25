package kmodel

import (
	"crypto/sha256"
	"fmt"
	"math/bits"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
)

// emulateCase builds a seeded ConvParams for a w×h×ic input and an ow×oh×oc output: random weights, batch norm and a
// rising 16-segment activation, so the result is neither all zero nor all saturated.
func emulateCase(seed uint64, w, h, ic, ow, oh, oc, kernel, pool int, depthwise bool, pad int64) (ConvParams, []byte) {
	r := rand.New(rand.NewPCG(seed, 11))
	var a Args
	_ = a.SetInShape(w, h, ic)
	_ = a.SetOutShape(ow, oh, oc)
	p := ConvParams{
		Args: a, Depthwise: depthwise, Kernel: kernel, Pool: pool, PadValue: pad,
		ArgX: int64(r.IntN(7)), ShrX: uint(r.IntN(3)), ArgW: int64(r.IntN(7)), ShrW: uint(r.IntN(3)), ArgAdd: int64(1 + r.IntN(4)),
	}
	nw := oc * ic * kernel * kernel
	if depthwise {
		nw = oc * kernel * kernel
	}
	p.Weights = make([]byte, nw)
	for i := range p.Weights {
		p.Weights[i] = byte(r.IntN(256))
	}
	p.BN = make([]BN, oc)
	taps := ic * kernel * kernel // a window's products are about 2^14 each; scale the sum to a few hundred
	if depthwise {
		taps = kernel * kernel
	}
	for i := range p.BN {
		p.BN[i] = BN{Mul: int64(1 + r.IntN(3)), Shift: uint(6 + bits.Len(uint(taps)) + r.IntN(2)), Add: int64(r.IntN(101) - 50)}
	}
	for i := range p.Act {
		p.Act[i] = ActSegment{StartX: int64(i*40 - 200), Mul: int64(1 + r.IntN(4)), Shift: uint(r.IntN(3)), Add: int64(r.IntN(9))}
	}
	in := make([]byte, w*h*ic)
	for i := range in {
		in[i] = byte(r.IntN(256))
	}
	return p, in
}

func emulateReport() string {
	var b strings.Builder
	run := func(name string, p ConvParams, in []byte, outLen int, scratch []byte) {
		out := make([]byte, outLen)
		err := p.EmulateInto(in, out, scratch)
		distinct := map[byte]bool{}
		for _, v := range out {
			distinct[v] = true
		}
		fmt.Fprintf(&b, "%s: err=%v out=%x distinct=%d\n", name, err, sha256.Sum256(out), len(distinct))
	}
	type c struct {
		name                         string
		w, h, ic, ow, oh, oc, kernel int
		pool                         int
		depthwise                    bool
		pad                          int64
	}
	for i, k := range []c{
		{"1x1 conv", 5, 4, 3, 5, 4, 2, 1, 0, false, 0},
		{"3x3 conv, pad 0", 6, 6, 2, 6, 6, 3, 3, 0, false, 0},
		{"3x3 conv, pad 9", 6, 6, 2, 6, 6, 3, 3, 0, false, 9},
		{"3x3 depthwise", 6, 6, 3, 6, 6, 3, 3, 0, true, 5},
		{"1x1 depthwise", 4, 4, 2, 4, 4, 2, 1, 0, true, 0},
		{"pool 1 (max 2x2)", 6, 6, 2, 3, 3, 3, 3, 1, false, 4},
		{"pool 2 (mean 2x2)", 6, 6, 2, 3, 3, 3, 3, 2, false, 4},
		{"pool 3 (max 4x4)", 8, 8, 2, 2, 2, 2, 3, 3, false, 4},
		{"pool 4 (mean 4x4)", 8, 8, 2, 2, 2, 2, 3, 4, false, 4},
		{"pool 5 (top-left)", 6, 6, 2, 3, 3, 2, 3, 5, false, 4},
		{"pool 6 (right-top)", 6, 6, 2, 3, 3, 2, 3, 6, false, 4},
		{"depthwise with pool 1", 6, 6, 3, 3, 3, 3, 3, 1, true, 3},
		{"odd size, partial windows", 5, 5, 2, 3, 3, 2, 3, 2, false, 4},
	} {
		p, in := emulateCase(uint64(100+i), k.w, k.h, k.ic, k.ow, k.oh, k.oc, k.kernel, k.pool, k.depthwise, k.pad)
		run(k.name, p, in, k.ow*k.oh*k.oc, nil)
	}
	// scratch: a short one allocates, an exact or longer one is used; the result is the same, and a long one holds the
	// pixels before pooling
	p, in := emulateCase(200, 6, 6, 2, 3, 3, 3, 3, 1, false, 4)
	run("scratch nil", p, in, 27, nil)
	run("scratch short", p, in, 27, make([]byte, 10))
	run("scratch exact", p, in, 27, make([]byte, 6*6*3))
	big := make([]byte, 6*6*3+5)
	run("scratch long", p, in, 27, big)
	fmt.Fprintf(&b, "scratch after the long run: %x tail zero=%v\n", sha256.Sum256(big[:6*6*3]), slices.Equal(big[6*6*3:], make([]byte, 5)))
	// refusals
	run("input too short", p, in[:len(in)-1], 27, nil)
	run("output too short", p, in, 26, nil)
	dw, dwIn := emulateCase(201, 4, 4, 3, 4, 4, 2, 3, 0, true, 0)
	run("depthwise with ic != oc", dw, dwIn, 4*4*2, nil)
	nopool, npIn := emulateCase(202, 4, 4, 1, 2, 2, 1, 3, 0, false, 0)
	run("no pooling but a smaller output", nopool, npIn, 4, nil)
	badPool, bpIn := emulateCase(203, 4, 4, 1, 2, 2, 1, 3, 7, false, 0)
	run("unknown pool type", badPool, bpIn, 4, nil)
	tooBig, tbIn := emulateCase(204, 2, 2, 1, 2, 2, 1, 3, 1, false, 0)
	run("pool output larger than the pooled input", tooBig, tbIn, 4, nil)
	return b.String()
}

// TestEmulateIntoCharacterisation pins ConvParams.EmulateInto against testdata/emulate_into.golden (set
// EMULATE_GOLDEN_UPDATE=1 to rewrite it after an intended change): a digest of the output of seeded layers (1×1 and 3×3,
// dense and depthwise, a pad value, every pool type, a partial pooling window), the scratch variants, and every refusal.
// It runs under a 20 s deadline.
func TestEmulateIntoCharacterisation(t *testing.T) {
	got := make(chan string, 1)
	go func() { got <- emulateReport() }()
	var report string
	select {
	case report = <-got:
	case <-time.After(20 * time.Second):
		t.Fatal("did not finish within 20s")
	}
	if os.Getenv("EMULATE_GOLDEN_UPDATE") != "" {
		if err := os.WriteFile("testdata/emulate_into.golden", []byte(report), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile("testdata/emulate_into.golden")
	if err != nil {
		t.Fatal(err)
	}
	if g, w := strings.Split(report, "\n"), strings.Split(string(want), "\n"); !slices.Equal(g, w) {
		t.Errorf("EmulateInto differs from testdata/emulate_into.golden:\n--- got ---\n%s--- want ---\n%s", report, want)
	}
}
