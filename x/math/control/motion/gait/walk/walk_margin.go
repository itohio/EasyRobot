// Stability margins over a gait cycle and a swing.

package walk

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/ease"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// Plans below are expressed in the body frame now (N) for a body that keeps
// moving at constant twist tw; marginAt is leg i's reach margin of the
// world-fixed point p (frame N) seen from the body at time t.
func (w *Walker) marginAt(i int, p vec.Vector3D, tw Twist, t float32) float32 {
	b := afterMotion(p, tw, t)
	h := &w.hips[i]
	x, y := b[0]-h.x, b[1]-h.y
	return w.reach[i].margin(vec.Vector3D{h.cos*x + h.sin*y, -h.sin*x + h.cos*y, b[2] - h.z})
}

// segment is one piece of a leg's plan in frame N, parametrised by u ∈ [0, 1].
// A stance segment is the planted point x seen from time t0 to t0 + dur. A
// swing segment runs as updateFoot does: from progress tau0 (foot at x at time
// t0, lift-off point lift) to touchdown at td; dur is the swing time.
type segment struct {
	swing       bool
	tw          Twist
	x, lift, td vec.Vector3D
	t0, dur     float32
	tau0, h0    float32
	samples     int
}

// at is leg i's reach margin at parameter u of segment s.
func (w *Walker) at(i int, s *segment, u float32) float32 {
	if !s.swing {
		return w.marginAt(i, s.x, s.tw, s.t0+u*s.dur)
	}
	tau := s.tau0 + u*(1-s.tau0)
	f := s.td
	if s.h0 < 1 {
		r := (w.horizontal(tau) - s.h0) / (1 - s.h0)
		f[0], f[1] = s.x[0]+r*(s.td[0]-s.x[0]), s.x[1]+r*(s.td[1]-s.x[1])
	}
	f[2] = s.lift[2] + (s.td[2]-s.lift[2])*ease.MinimumJerk(tau) + w.cfg.SwingHeight*bump(tau)
	return w.marginAt(i, f, s.tw, s.t0+(tau-s.tau0)*s.dur)
}

// segMin is the smallest margin along segment s: samples at u = k/n, then a
// golden-section refinement between the neighbours of every sampled local
// minimum within refineBand of the smallest sample. The margin is a minimum
// of smooth terms, so a swing can have two dips and a dip can sit at a kink
// between samples. If the smallest sample exceeds floor + refineBand the
// refinement is skipped: the result then only certifies "≥ floor".
func (w *Walker) segMin(i int, s *segment, floor float32) float32 {
	n := s.samples
	var v [swingSamples + 1]float32
	best := math32.Inf(1)
	for k := 0; k <= n; k++ {
		v[k] = w.at(i, s, float32(k)/float32(n))
		best = math32.Min(best, v[k])
	}
	if best > floor+refineBand {
		return best
	}
	m := best
	for k := 0; k <= n; k++ {
		if v[k] > best+refineBand || (k > 0 && v[k-1] < v[k]) || (k < n && v[k+1] < v[k]) {
			continue
		}
		m = math32.Min(m, w.refine(i, s, float32(max(k-1, 0))/float32(n), float32(min(k+1, n))/float32(n)))
	}
	return m
}

// refine is a golden-section search for the smallest margin of s on [a, b].
func (w *Walker) refine(i int, s *segment, a, b float32) float32 {
	const g = 0.618034
	c, d := b-g*(b-a), a+g*(b-a)
	fc, fd := w.at(i, s, c), w.at(i, s, d)
	for range refineIters {
		if fc < fd {
			b, d, fd = d, c, fc
			c = b - g*(b-a)
			fc = w.at(i, s, c)
		} else {
			a, c, fc = c, d, fd
			d = a + g*(b-a)
			fd = w.at(i, s, d)
		}
	}
	return math32.Min(fc, fd)
}

// cycleMargin covers a stance of duration tst on the planted point x from time
// t0, then the swing from that lift-off point to the next foothold.
func (w *Walker) cycleMargin(i int, tw Twist, x vec.Vector3D, t0, tst, floor float32, early bool) float32 {
	s := segment{tw: tw, x: x, t0: t0, dur: tst, samples: stanceSamples}
	m := w.segMin(i, &s, floor)
	if early && m < floor {
		return m
	}
	tl := t0 + tst
	td := beforeMotion(Foothold(w.body.Neutral[i], tw, w.sched.StanceTime(i)), tw, tl+w.sched.SwingTime(i))
	return math32.Min(m, w.swingMargin(i, tw, x, x, td, 0, tl, floor))
}

// swingMargin covers a swing as updateFoot runs it: the foot at x with swing
// progress tau0 at time t0, lift-off point lift, touchdown point td.
func (w *Walker) swingMargin(i int, tw Twist, lift, x, td vec.Vector3D, tau0, t0, floor float32) float32 {
	s := segment{swing: true, tw: tw, x: x, lift: lift, td: td, t0: t0, dur: w.sched.SwingTime(i),
		tau0: tau0, h0: w.horizontal(tau0), samples: swingSamples}
	return w.segMin(i, &s, floor)
}

// planMargin is leg i's smallest reach margin over the steady cycle at
// constant twist tw: stance from the foothold to lift-off, then the swing to
// the next foothold. During the vertical lift and landing the body keeps
// moving, so the swing reaches beyond the stance ends.
func (w *Walker) planMargin(i int, tw Twist) float32 {
	return w.steadyMargin(i, tw, math32.Inf(1), false)
}

func (w *Walker) steadyMargin(i int, tw Twist, floor float32, early bool) float32 {
	tst := w.sched.StanceTime(i)
	return w.cycleMargin(i, tw, Foothold(w.body.Neutral[i], tw, tst), 0, tst, floor, early)
}

// legMargin is leg i's smallest reach margin if the body continues at twist
// tw from the current state: a planted foot from where it is through the rest
// of its stance and the swing from there; a swinging foot through the rest of
// its swing and, if its foothold is frozen, the stance on it; then the steady
// cycle.
func (w *Walker) legMargin(i int, tw Twist) float32 {
	return w.legMarginAbove(i, tw, math32.Inf(1), false)
}

// legMarginAbove is legMargin with a floor; early stops at the first part of
// the plan below floor (feasibility checks).
func (w *Walker) legMarginAbove(i int, tw Twist, floor float32, early bool) float32 {
	ls, st := w.sched.Leg(i), &w.legs[i]
	x := w.pose.ToBody(w.feet[i])
	if ls.Stance {
		m := w.cycleMargin(i, tw, x, 0, (1-ls.Progress)*w.sched.StanceTime(i), floor, early)
		if early && m < floor {
			return m
		}
		return math32.Min(m, w.steadyMargin(i, tw, floor, early))
	}
	lift := x // lift-off at the next sub-step (only right after New)
	if !st.stance {
		lift = w.pose.ToBody(st.lift)
	}
	remaining := (1 - ls.Progress) * w.sched.SwingTime(i)
	p := Foothold(w.body.Neutral[i], tw, w.sched.StanceTime(i))
	if st.frozen {
		p = st.foothold
	}
	td := beforeMotion(p, tw, remaining)
	m := w.swingMargin(i, tw, lift, x, td, ls.Progress, 0, floor)
	if early && m < floor {
		return m
	}
	if st.frozen {
		if m = math32.Min(m, w.cycleMargin(i, tw, td, remaining, w.sched.StanceTime(i), floor, early)); early && m < floor {
			return m
		}
	}
	return math32.Min(m, w.steadyMargin(i, tw, floor, early))
}
