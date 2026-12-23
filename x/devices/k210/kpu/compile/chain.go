package compile

import (
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kmodel"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

// placement is where a segment's tensors sit in KPU memory, in 64-byte
// lines: its input, and the output of each of its groups. Consecutive
// tensors alternate between the top and the bottom of memory, so a layer's
// input and output never overlap.
type placement struct {
	in     uint32
	inTop  bool     // the input sits at the top of memory: the first output goes to the bottom
	dst    []uint32 // the output of each group
	outTop bool     // the last output sits at the top of memory
}

// region is a run of KPU memory lines, [lo, hi).
type region struct{ lo, hi int }

func (r region) overlaps(o region) bool { return r.lo < o.hi && o.lo < r.hi }

// uploaded is the placement of a segment whose input the CPU uploads: at the
// top of memory.
func (s *Segment) uploaded() (in uint32, inTop bool) {
	return uint32(ramLines - lines(s.kin)), true
}

// place puts the segment's tensors in memory, its input at line in (at the
// top of memory if inTop, else at the bottom) and each group's output on the
// side of memory its input is not on. An output that the next group reads
// one row past (OddSample) is followed by that row.
func (s *Segment) place(in uint32, inTop bool) placement {
	pl := placement{in: in, inTop: inTop, dst: make([]uint32, len(s.Groups))}
	top := inTop
	for k, gr := range s.Groups {
		ow, oh, oc := gr.c.Args.OutShape()
		dst := uint32(0)
		if !top {
			n := lines(qi8.Shape{H: oh, W: ow, C: oc})
			if k+1 < len(s.Groups) && s.Groups[k+1].Mode.OddSample {
				n += kmodel.UploadLayout(ow, oh).RowLines // the reader reads one row past
			}
			dst = uint32(ramLines - n)
		}
		pl.dst[k] = dst
		top = !top
	}
	pl.outTop = top // flipped after every group: the side the last output is on
	return pl
}

// outputs returns the lines each group's output occupies, with its extra
// row.
func (s *Segment) outputs(pl placement) []region {
	rs := make([]region, len(s.Groups))
	for k, gr := range s.Groups {
		ow, oh, oc := gr.c.Args.OutShape()
		n := lines(qi8.Shape{H: oh, W: ow, C: oc})
		if k+1 < len(s.Groups) && s.Groups[k+1].Mode.OddSample {
			n += kmodel.UploadLayout(ow, oh).RowLines
		}
		rs[k] = region{int(pl.dst[k]), int(pl.dst[k]) + n}
	}
	return rs
}

// chainCand is a tensor that can stay in KPU memory: the output of the
// segment prod, read only by the segments in readers (all KPU segments, each
// starting with a layer that reads it). The last of them may overwrite it.
type chainCand struct {
	prod    int
	readers []int
	last    int // the last reader to run
	on      bool
	where   region // where the producer left it (valid while planning)
	top     bool
}

// candidates finds the tensors that can stay in KPU memory.
func (gi graphInfo) candidates(segs []*Segment) []*chainCand {
	byFirst := map[int]int{} // graph layer → segment index
	for k, s := range segs {
		byFirst[s.First] = k
	}
	var cs []*chainCand
	for k, s := range segs {
		p := s.First + s.Count - 1
		if gi.out[p] || gi.readers[p] == 0 || s.Widened {
			continue
		}
		c := &chainCand{prod: k, on: true}
		for r := p + 1; r < len(gi.g.Layers) && len(c.readers) < gi.readers[p]; r++ {
			if from := gi.g.Layers[r].From; (from == nil && r-1 == p) || (len(from) > 0 && containsInt(from, p)) {
				j, ok := byFirst[r]
				if !ok || segs[j].in != s.out || segs[j].Groups[0].Mode.OddSample || segs[j].Widened || len(from) > 1 {
					c.readers = nil
					break
				}
				c.readers = append(c.readers, j)
			}
		}
		if len(c.readers) != gi.readers[p] {
			continue // a CPU layer reads it too, or a reader is not a segment's first layer
		}
		c.last = c.readers[len(c.readers)-1]
		cs = append(cs, c)
	}
	return cs
}

func containsInt(s []int, v int) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}

// planPlacement places every segment's tensors in KPU memory and marks which
// ones stay there (Segment.Resident, Segment.Kept). With chain false every
// segment's input is uploaded at the top of memory and its output is read
// back. With it, a tensor stays in KPU memory when every layer that reads it
// is the first layer of a KPU segment and no segment that runs between its
// producer and its last reader writes over it; a tensor for which that
// fails goes through main memory as without chaining.
func (gi graphInfo) planPlacement(segs []*Segment, chain bool) []placement {
	var cands []*chainCand
	if chain {
		cands = gi.candidates(segs)
	}
	for {
		pls := make([]placement, len(segs))
		var live []*chainCand
		failed := false
	plan:
		for k, s := range segs {
			var rd *chainCand // the tensor this segment reads in place
			for _, c := range live {
				if containsInt(c.readers, k) {
					rd = c
				}
			}
			in, inTop := s.uploaded()
			if rd != nil {
				in, inTop = uint32(rd.where.lo), rd.top
			}
			pl := s.place(in, inTop)
			// The memory this segment writes: its upload, if it has one, and
			// every group's output.
			writes := s.outputs(pl)
			if rd == nil {
				writes = append(writes, region{int(in), int(in) + lines(s.kin)})
			}
			for _, c := range live {
				if c == rd && k == c.last {
					continue // the last reader may overwrite what it reads
				}
				for _, w := range writes {
					if w.overlaps(c.where) {
						c.on = false
						failed = true
						break plan
					}
				}
			}
			pls[k] = pl
			var keep []*chainCand
			for _, c := range live {
				if k < c.last {
					keep = append(keep, c)
				}
			}
			live = keep
			for _, c := range cands {
				if c.on && c.prod == k {
					outs := s.outputs(pl)
					c.where, c.top = outs[len(outs)-1], pl.outTop
					live = append(live, c)
				}
			}
		}
		if failed {
			continue
		}
		for _, c := range cands {
			if c.on {
				segs[c.prod].Kept = true
				for _, j := range c.readers {
					segs[j].Resident = true
				}
			}
		}
		return pls
	}
}
