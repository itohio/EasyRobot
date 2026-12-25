// Classifying why an inverse solve failed: stalled, blocked and stationary cases.

package dh

import (
	"github.com/chewxy/math32"
	kintypes "github.com/itohio/EasyRobot/x/math/control/kinematics/types"
)

// failureReason classifies a failed solve; p.params/H0i hold the best
// in-limit iterate p.best:
//   - target beyond the bounding sphere → ErrUnreachable;
//   - a joint blocked by its limit → classifyBlocked (ErrJointLimit or
//     ErrNoConvergence, or a solution found with the limits lifted);
//   - stalled at a residual minimum with free joints (the target is off the
//     reachable surface, e.g. out of a planar arm's plane) → ErrUnreachable;
//   - iteration budget spent while still improving → ErrNoConvergence.
func (p *DenavitHartenberg) failureReason(tx, ty, tz, ex, ey, ez, eps2 float32, stalled bool) error {
	if math32.Sqrt(tx*tx+ty*ty+tz*tz) > p.scale*(1+1e-5) {
		return kintypes.ErrUnreachable
	}
	p.jacobian()
	for i := range p.c {
		if p.blocked(i, ex, ey, ez) {
			return p.classifyBlocked(tx, ty, tz, eps2, ex*ex+ey*ey+ez*ez)
		}
	}
	if stalled {
		return kintypes.ErrUnreachable
	}
	return kintypes.ErrNoConvergence
}

// classifyBlocked tells a target that needs a joint beyond its limits from a
// blocked local minimum. From p.best (nudged off it: a blocked best pose is
// often symmetric about the target) it descends with the limits lifted for up
// to liftIterations extra iterations, nudging off stationary points:
//   - converged inside the limits (mod 2π) → that solution is taken (nil);
//   - converged, or ≥ 4× closer than p.best (liftGain), only past a limit →
//     ErrJointLimit;
//   - lifted solve stationary at a nonzero residual (no pose, even past the
//     limits, gets closer nearby: e.g. inside the inner workspace hole) →
//     ErrUnreachable;
//   - otherwise → ErrNoConvergence (a blocked local minimum the lifted solve
//     is still descending from).
//
// This is a local test: an in-limit solution on a branch the restarts did not
// reach may still exist. Unless a solution is taken, p.params/H0i are
// restored to p.best.
func (p *DenavitHartenberg) classifyBlocked(tx, ty, tz, eps2, bestErr2 float32) error {
	p.lifted = true
	copy(p.q, p.best)
	p.perturb()
	err := p.computeFrames()
	err2 := math32.Inf(1)
	for budget := liftIterations; err == nil && budget > 0; {
		var used int
		var stalled bool
		used, _, _, _, err2, stalled, err = p.descend(tx, ty, tz, eps2, budget)
		budget -= used
		if err != nil || err2 < eps2 || !stalled {
			break
		}
		p.perturb()
		err = p.computeFrames()
	}
	stationary := false
	if err == nil && err2 >= eps2 {
		copy(p.params, p.q)
		if err = p.computeFrames(); err == nil {
			stationary = p.stationary(tx, ty, tz)
		}
	}
	p.lifted = false
	if err != nil {
		return err
	}

	inLimits := true
	for i := range p.c {
		v := p.c[i].wrapLimit(p.q[i])
		d := v - p.q[i]
		if p.c[i].angular() {
			d -= twoPi * math32.Round(d/twoPi)
		}
		if math32.Abs(d) > 1e-5*math32.Max(1, p.colScale(i)) {
			inLimits = false
		}
		p.params[i] = v
	}
	if err2 < eps2 && inLimits {
		if err := p.computeFrames(); err != nil {
			return err
		}
		if _, _, _, e2 := p.residual2(tx, ty, tz); e2 < eps2 {
			return nil
		}
	}
	result := kintypes.ErrNoConvergence
	switch {
	case err2 < eps2 || err2 < liftGain*bestErr2:
		result = kintypes.ErrJointLimit
	case stationary:
		result = kintypes.ErrUnreachable
	}
	copy(p.params, p.best)
	if err := p.computeFrames(); err != nil {
		return err
	}
	return result
}

// stationary reports the frames' pose as a stationary point of the residual:
// the gradient Jᵀe is negligible, |Jᵀe| ≤ stationaryTol·‖J‖_F·|e|. It
// ignores limits (blocked joints are not removed).
func (p *DenavitHartenberg) stationary(tx, ty, tz float32) bool {
	ex, ey, ez, e2 := p.residual2(tx, ty, tz)
	p.jacobian()
	n := len(p.c)
	var g2, j2 float32
	for i := range n {
		a, b, c := p.jac[i], p.jac[n+i], p.jac[2*n+i]
		g := a*ex + b*ey + c*ez
		g2 += g * g
		j2 += a*a + b*b + c*c
	}
	return g2 <= stationaryTol*stationaryTol*j2*e2
}

// blocked reports joint i sitting on a limit while the steepest-descent
// direction Jᵢ·e pushes it further out. Continuous joints wrap and never block.
func (p *DenavitHartenberg) blocked(i int, ex, ey, ez float32) bool {
	c := &p.c[i]
	if p.lifted || c.continuous() {
		return false
	}
	n := len(p.c)
	g := p.jac[i]*ex + p.jac[n+i]*ey + p.jac[2*n+i]*ez
	return (p.params[i] >= c.Max && g > 0) || (p.params[i] <= c.Min && g < 0)
}
