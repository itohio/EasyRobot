// Scratch (ER-070 S3): compare the UnitV's tensors (the ssd example built
// with -X main.mode=dump, captured from the serial port) with the host
// emulation of the same model file on the same input. Per plan segment:
// the host segment is run on the BOARD's input tensors, so each segment's
// own error shows, not the error it inherits; then the board's final
// tensors against the host's own chain, and the detections decoded from
// the board's tensors.
//
//	go run ./s3cmp MODEL.kgraph INPUT.i8 CAPTURE.raw
package main

import (
	"bufio"
	"bytes"
	"encoding/hex"
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices/k210/kpu"
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kgraph"
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/vision/detect/nms"
	"github.com/itohio/EasyRobot/x/vision/detect/ssd"
)

func fnvT(b []int8) uint32 {
	h := uint32(2166136261)
	for _, v := range b {
		h = (h ^ uint32(uint8(v))) * 16777619
	}
	return h
}

func i8(b []byte) []int8 { return unsafe.Slice((*int8)(unsafe.Pointer(unsafe.SliceData(b))), len(b)) }

// boardTensors parses the first complete dump in the capture.
func boardTensors(path string) map[int][]int8 {
	raw, err := os.ReadFile(path)
	check(err)
	out := map[int][]int8{}
	sc := bufio.NewScanner(bytes.NewReader(raw))
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	cur, want := -1, 0
	var buf []byte
	bad := 0
	for sc.Scan() {
		line := strings.TrimRight(sc.Text(), "\r")
		if f := strings.Fields(line); len(f) == 5 && f[0] == "ssd:" && f[1] == "tensor" {
			k, _ := strconv.Atoi(f[2])
			switch f[3] {
			case "bytes":
				cur, buf = k, buf[:0]
				want, _ = strconv.Atoi(f[4])
			case "fnv":
				h, _ := strconv.ParseUint(f[4], 16, 32)
				if k == cur && len(buf) == want && fnvT(i8(buf)) == uint32(h) {
					if _, dup := out[k]; !dup {
						out[k] = append([]int8(nil), i8(buf)...)
					}
				} else {
					bad++
					fmt.Printf("tensor %d: damaged in the capture (%d of %d bytes)\n", k, len(buf), want)
				}
				cur = -1
			}
			continue
		}
		if cur >= 0 {
			b, err := hex.DecodeString(line)
			if err == nil {
				buf = append(buf, b...)
			}
		}
	}
	fmt.Printf("capture: %d tensors read, %d damaged\n", len(out), bad)
	return out
}

func s3cmp(args []string) {
	raw, err := os.ReadFile(args[1])
	check(err)
	f, err := kgraph.Parse(kpu.AlignedCopy(raw))
	check(err)
	be, err := kgraph.NewBackend(f, kpu.NewEmulated)
	check(err)
	g := &f.Graph
	p, err := qnet.PlanMemory(g, be)
	check(err)
	r, err := qnet.NewRunner(g, make([]int8, p.Size()), be)
	check(err)
	img, err := os.ReadFile(args[2])
	check(err)
	in := i8(img)
	board := boardTensors(args[3])

	segs := r.Plan().Segments
	segOf := make([]int, len(g.Layers))
	for k, s := range segs {
		for i := s.First; i < s.First+s.Count; i++ {
			segOf[i] = k
		}
	}
	// source resolves layer p's output to the plan segment whose tensor
	// holds its bytes (through reshapes, which alias their input).
	var source func(p int) int
	source = func(p int) int {
		if p < 0 {
			return -1
		}
		k := segOf[p]
		if l := &g.Layers[segs[k].First]; l.Kind == qnet.Reshape {
			if len(l.From) > 0 {
				return source(l.From[0])
			}
			return source(segs[k].First - 1)
		}
		return k
	}
	// The host's own chain.
	host := make([][]int8, len(segs))
	for k := range segs {
		check(r.RunSegment(in, k))
		host[k] = append([]int8(nil), r.SegmentOutput(in, k)...)
	}

	fmt.Println("\nper segment, host emulation on the board's inputs (|board − host|: 0, 1, 2, ≥3; max):")
	var kpuTot, cpuTot [4]int
	for k, s := range segs {
		first := &g.Layers[s.First]
		if first.Kind == qnet.Reshape {
			continue
		}
		bt, ok := board[k]
		if !ok {
			fmt.Printf("  seg %2d: not in the capture\n", k)
			continue
		}
		prods := first.From
		if len(prods) == 0 {
			prods = []int{s.First - 1}
		}
		missing := false
		for _, pr := range prods {
			if src := source(pr); src >= 0 {
				t, ok := board[src]
				if !ok {
					missing = true
					break
				}
				copy(r.SegmentOutput(in, src), t)
			}
		}
		if missing {
			fmt.Printf("  seg %2d: an input is not in the capture\n", k)
			continue
		}
		check(r.RunSegment(in, k))
		ho := r.SegmentOutput(in, k)
		var h [4]int
		mx := 0
		for i := range ho {
			d := int(bt[i]) - int(ho[i])
			if d < 0 {
				d = -d
			}
			h[min(d, 3)]++
			mx = max(mx, d)
		}
		on := "cpu"
		tot := &cpuTot
		if s.Backend != nil {
			on, tot = "kpu", &kpuTot
		}
		for i := range h {
			tot[i] += h[i]
		}
		fmt.Printf("  seg %2d layers %2d+%-2d %s %-9v %7d B: %v max %d  board fnv %08x, host-chain fnv %08x\n", k, s.First, s.Count, on, first.Kind, len(ho), h, mx, fnvT(bt), fnvT(host[k]))
	}
	fmt.Printf("KPU segments total %v; CPU segments total %v\n", kpuTot, cpuTot)

	fmt.Println("\nfinal tensors, board against the host's own chain:")
	for j := range 2 {
		k := source(g.Outputs[j])
		bt := board[k]
		var h [4]int
		for i := range bt {
			d := int(bt[i]) - int(host[k][i])
			if d < 0 {
				d = -d
			}
			h[min(d, 3)]++
		}
		fmt.Printf("  output %d (seg %d, %d values): %v\n", j, k, len(bt), h)
	}
	anchors, _ := kgraph.ReadFloat32s(f.Extra("anchors"))
	c, _ := kgraph.ReadFloat32s(f.Extra("ssd"))
	bl, sl := &g.Layers[g.Outputs[0]], &g.Layers[g.Outputs[1]]
	dec, err := ssd.New(ssd.Config{Anchors: anchors, Classes: sl.Out.C - 1,
		Boxes: ssd.Quant{Scale: bl.OutQ.Scale, ZP: int32(bl.OutQ.ZP)}, Scores: ssd.Quant{Scale: sl.OutQ.Scale, ZP: int32(sl.OutQ.ZP)},
		YScale: c[0], XScale: c[1], HScale: c[2], WScale: c[3]})
	check(err)
	for _, v := range []struct {
		name string
		t    [][]int8
	}{{"host", host}, {"board tensors decoded on the host", func() [][]int8 {
		t := make([][]int8, len(segs))
		for k, b := range board {
			t[k] = b
		}
		return t
	}()}} {
		for _, th := range []float32{0.5, 0.3} {
			dets, err := dec.Decode(v.t[source(g.Outputs[0])], v.t[source(g.Outputs[1])], th, c[4], make([]nms.Box, 0, 10))
			check(err)
			fmt.Printf("%s, score ≥ %.1f:", v.name, th)
			for _, b := range dets {
				fmt.Printf(" [anchor %d class %d %.4f %.4f %.4f %.4f %.4f]", b.Index, b.Class, b.Score, b.X0, b.Y0, b.X1, b.Y1)
			}
			fmt.Println()
		}
	}
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func TestS3Cmp(t *testing.T) {
	if os.Getenv("S3CMP") == "" {
		t.Skip()
	}
	s3cmp(append([]string{"x"}, strings.Fields(os.Getenv("S3CMP"))...))
}
