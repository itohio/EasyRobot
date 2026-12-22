package main

import (
	"fmt"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kmodel"
)

func TestLines(t *testing.T) {
	for _, s := range []struct{ name string; w, h, c int }{{"T23", 16, 16, 384}, {"T28", 8, 8, 768}, {"T30", 4, 4, 384}, {"in", 256, 256, 3}} {
		l := kmodel.UploadLayout(s.w, s.h)
		n := l.ChanLines * ((s.c + l.Group - 1) / l.Group)
		fmt.Printf("%s %dx%dx%d lines %d (%d B of %d lines)\n", s.name, s.w, s.h, s.c, n, n*64, kmodel.RAMSize/64)
	}
}
