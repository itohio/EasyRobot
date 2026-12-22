package main

import (
	"fmt"
	"os"

	"github.com/itohio/EasyRobot/x/devices/k210/kpu"
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/compile"
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/nn/qnet/tfl"
)

func main() {
	b, _ := os.ReadFile(os.Args[1])
	g, _, err := tfl.LoadDetection(b)
	if err != nil {
		panic(err)
	}
	r, err := compile.ResizeAligned(&g, 256, 256)
	if err != nil {
		panic(err)
	}
	be, err := compile.Compile(r, kpu.NewEmulated)
	if err != nil {
		panic(err)
	}
	owner := make([]int, len(r.Layers))
	for i := range owner {
		owner[i] = -1
	}
	for k, s := range be.Segments() {
		for i := s.First; i < s.First+s.Count; i++ {
			owner[i] = k
		}
	}
	readers := make([][]int, len(r.Layers))
	for i, l := range r.Layers {
		from := l.From
		if from == nil && i > 0 {
			from = []int{i - 1}
		}
		for _, p := range from {
			readers[p] = append(readers[p], i)
		}
	}
	fmt.Println("outputs", r.Outputs)
	for i, l := range r.Layers {
		o := "cpu"
		if owner[i] >= 0 {
			o = fmt.Sprintf("seg%d", owner[i])
		}
		fmt.Printf("%3d %-8s %-5s from %v out %dx%dx%d (%d B) readers %v\n", i, l.Kind, o, l.From, l.Out.H, l.Out.W, l.Out.C, l.Out.H*l.Out.W*l.Out.C, readers[i])
	}
	for k, s := range be.Segments() {
		fmt.Printf("seg%d layers %d..%d groups %d\n", k, s.First, s.First+s.Count-1, len(s.Groups))
	}
	_ = qnet.Conv2D
}
