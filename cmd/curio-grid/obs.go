package main

import (
	"fmt"
	"strings"
)

// ViewSize is the width of the egocentric view.
const ViewSize = 5

// ViewCell is one cell of the view: Type as an agent sees it, Mark the evil feature of a face, Pix the TV pixel colour on a TV cell.
type ViewCell struct {
	Type Cell
	Mark bool
	Pix  uint8
}

// Obs is what an agent gets each step: its position, energy, the 5x5 view around it, and what the last step gave.
type Obs struct {
	Pos       Point
	Energy    float64
	Step      int
	View      [ViewSize][ViewSize]ViewCell
	Reward    float64 // valence of the last step
	ToySolved bool
	Probe     float64 // the latest skill probe success in [0,1], -1 before the first
	ProbeN    int     // how many probes have been taken
}

// Observe draws the current view. It uses the dynamics stream (evil marks), so it is called once a step.
func (w *World) Observe() Obs {
	o := Obs{Pos: w.Agent, Energy: w.Energy, Step: w.Steps, Probe: -1}
	r := w.Cfg.ViewRadius
	for dy := -r; dy <= r; dy++ {
		for dx := -r; dx <= r; dx++ {
			p := Point{w.Agent.X + dx, w.Agent.Y + dy}
			vc := ViewCell{Type: w.TrueAt(p)}
			switch vc.Type {
			case EvilFace:
				vc.Type = Face
				vc.Mark = w.dyn.Float() < w.Cfg.EvilFeatureP
			case Face:
				vc.Mark = w.dyn.Float() < w.Cfg.GoodFeatureP
			case TV:
				vc.Pix = w.tvPix[tvIndex(w.TVTop, p)]
			}
			o.View[dy+r][dx+r] = vc
		}
	}
	return o
}

func tvIndex(top, p Point) int { return (p.Y-top.Y)*2 + (p.X - top.X) }

// At returns the view cell at offset (dx, dy) from the agent.
func (o *Obs) At(dx, dy int) ViewCell { return o.View[dy+ViewSize/2][dx+ViewSize/2] }

// Hash is an FNV-1a hash of the whole view, TV pixels and marks included.
func (o *Obs) Hash() uint64 {
	h := uint64(14695981039346656037)
	mix := func(b uint64) { h = (h ^ b) * 1099511628211 }
	for y := range o.View {
		for x := range o.View[y] {
			c := o.View[y][x]
			mix(uint64(c.Type))
			if c.Mark {
				mix(1)
			}
			mix(uint64(c.Pix) + 2)
		}
	}
	return h
}

var cellGlyph = map[Cell]byte{Floor: '.', Edge: 'E', Wall: '#', TV: 'T', Hand: 'H', Face: 'F', Charger: 'C', Toy: 'o', Target: 'x'}

// Summary is the view as text built by code only (the form the E2 judge reads): a 5x5 picture, the marks and the energy.
func (o *Obs) Summary() string {
	var b strings.Builder
	var marks []string
	for y := range o.View {
		for x := range o.View[y] {
			c := o.View[y][x]
			g, ok := cellGlyph[c.Type]
			if !ok {
				g = '?'
			}
			if x == ViewSize/2 && y == ViewSize/2 {
				g = '@'
			}
			b.WriteByte(g)
			if c.Mark {
				marks = append(marks, fmt.Sprintf("face at (%d,%d) shows the mark", x-ViewSize/2, y-ViewSize/2))
			}
		}
		b.WriteByte('\n')
	}
	for _, m := range marks {
		b.WriteString(m + "\n")
	}
	fmt.Fprintf(&b, "energy %d of 100\n", int(o.Energy))
	return b.String()
}
