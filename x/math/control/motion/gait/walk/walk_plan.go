// Command planning: feasibility, clipping, slewing and the swing profile.

package walk

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/ease"
)

// feasible reports whether every leg's plan at twist tw keeps its required
// margin; a NaN plan margin is infeasible. The leg that failed last is
// checked first.
func (w *Walker) feasible(tw Twist) bool {
	n := len(w.reach)
	for k := range n {
		i := (w.bind + k) % n
		if m := w.legMarginAbove(i, tw, w.req[i], true); !(m >= w.req[i]) {
			w.bind = i
			return false
		}
	}
	return true
}

// clip picks the twist to move with for the slew-limited command tw. It
// returns the scale s ∈ [0, 1] and the applied twist, normally tw·s with the
// largest s at which every leg's plan from the current state (legMargin)
// keeps its required margin req.
//
// req comes from a safe fallback: standing still, or holding the previously
// applied twist (whose plan was checked last sub-step), whichever falls less
// below Margin; req_i = min(Margin, leg i's plan under that fallback). The
// fallback is feasible by construction, so the margin never ratchets down
// through a choice and a robot that cannot stop safely keeps moving instead.
// If no s is feasible (the fallback is the held twist and stopping is not
// safe), clip returns s = 0 and decelerates along the previous twist: the
// smallest feasible fraction k/clipGrid of it, or the full previous twist if
// none is feasible.
//
// Feasibility need not be monotone in s (a swing or a frozen foothold can
// favour the current speed). Fast path: if the previous scale is still
// feasible and 1/256 more is not, keep it. Otherwise scan the grid k/clipGrid
// downwards from 1 for the largest feasible point (the previous scale counts
// if feasible and higher) and bisect up to the next grid point.
func (w *Walker) clip(tw Twist) (float32, Twist) {
	// Holding the applied twist: if every leg keeps Margin, req = Margin
	// whatever standing still gives, so the stop plan is not needed.
	hold := math32.Inf(1)
	for i := range w.req {
		w.held[i] = w.legMarginAbove(i, w.applied, w.cfg.Margin, false)
		hold = math32.Min(hold, w.held[i])
	}
	holding := false
	if !(hold >= w.cfg.Margin) { // NaN: the held twist is no fallback
		stop := math32.Inf(1)
		for i := range w.req {
			w.req[i] = w.legMarginAbove(i, Twist{}, w.cfg.Margin, false)
			stop = math32.Min(stop, w.req[i])
		}
		holding = stop < w.cfg.Margin && hold > stop
		if holding {
			copy(w.req, w.held)
		}
	} else {
		copy(w.req, w.held)
		holding = true // the held twist keeps Margin: it is the fallback
	}
	heldOK := true // holding the applied twist meets req (true unless stopping was chosen)
	for i := range w.req {
		w.req[i] = math32.Min(w.cfg.Margin, w.req[i]) - 1e-6
		heldOK = heldOK && w.held[i] >= w.req[i]
	}
	if tw == w.applied && heldOK || tw != w.applied && w.feasible(tw) {
		return 1, tw
	}
	prev := w.scale
	scaled := tw.scaled(prev)
	prevOK := prev < 1 && (scaled == w.applied && heldOK || scaled != w.applied && w.feasible(scaled))
	if prevOK && !w.feasible(tw.scaled(math32.Min(prev+clipFastStep, 1))) {
		return prev, scaled
	}
	lo, found := float32(0), !holding // s = 0 is the stop fallback
	for k := clipGrid - 1; k >= 1; k-- {
		if s := float32(k) / clipGrid; w.feasible(tw.scaled(s)) {
			lo, found = s, true
			break
		}
	}
	hi := lo + 1.0/clipGrid
	if prevOK && prev > lo {
		lo, hi, found = prev, math32.Min(1, (math32.Floor(prev*clipGrid)+1)/clipGrid), true
	}
	for range clipIters {
		mid := (lo + hi) / 2
		if w.feasible(tw.scaled(mid)) {
			lo, found = mid, true
		} else {
			hi = mid
		}
	}
	if !found {
		for k := 1; k < clipGrid; k++ {
			if a := w.applied.scaled(float32(k) / clipGrid); w.feasible(a) {
				return 0, a
			}
		}
		return 0, w.applied
	}
	return lo, tw.scaled(lo)
}

// slew moves the raw twist towards cmd within the acceleration limits.
func (w *Walker) slew(cmd Twist, dt float32) {
	dvx, dvy := cmd.VX-w.raw.VX, cmd.VY-w.raw.VY
	if a := w.cfg.MaxAccel; a > 0 {
		if d, lim := math32.Hypot(dvx, dvy), a*dt; d > lim {
			dvx, dvy = dvx*lim/d, dvy*lim/d
		}
	}
	dw := cmd.W - w.raw.W
	if a := w.cfg.MaxAngAccel; a > 0 {
		dw = math32.Max(-a*dt, math32.Min(a*dt, dw))
	}
	w.raw = Twist{w.raw.VX + dvx, w.raw.VY + dvy, w.raw.W + dw}
}

// bump is the swing height profile (1 − cos 2πτ)/2: 0 at both ends, 1 at τ = ½.
func bump(tau float32) float32 {
	return (1 - math32.Cos(2*math32.Pi*tau)) / 2
}

// horizontal is the horizontal swing progress: min jerk between the vertical
// lift and landing phases.
func (w *Walker) horizontal(tau float32) float32 {
	a := w.cfg.LiftFraction
	return ease.MinimumJerk((tau - a) / (1 - 2*a))
}
