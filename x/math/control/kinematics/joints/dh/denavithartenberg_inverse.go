// Inverse kinematics search: residual, descent, perturbation, elbow flips, aiming and moves.

package dh

import (
	"github.com/chewxy/math32"
)

func (p *DenavitHartenberg) residual2(tx, ty, tz float32) (ex, ey, ez, e2 float32) {
	ex, ey, ez = tx-p.pos[0], ty-p.pos[1], tz-p.pos[2]
	return ex, ey, ez, ex*ex + ey*ey + ez*ez
}

func (p *DenavitHartenberg) inverseInternal() error {
	tx, ty, tz := p.pos[0], p.pos[1], p.pos[2]
	eps2 := p.eps * p.eps

	for i := range p.params {
		p.params[i] = p.c[i].wrapLimit(p.params[i])
	}
	budget := p.maxIterations
	// Best effort starts at this call's seed: a residual that overflows to
	// +Inf never beats bestErr2, and p.best must not keep the last call's q.
	copy(p.best, p.params)
	bestErr2 := math32.Inf(1)
	bestStalled := false
	for attempt := 0; ; attempt++ {
		if err := p.computeFrames(); err != nil {
			return err
		}
		used, ex, ey, ez, err2, stalled, err := p.descend(tx, ty, tz, eps2, budget)
		if err != nil {
			return err
		}
		budget -= used
		if err2 < bestErr2 {
			copy(p.best, p.q)
			bestErr2, bestStalled = err2, stalled
		}
		if err2 < eps2 || budget <= 0 || attempt == maxRestarts {
			break
		}
		if !p.reshape(tx, ty, tz, ex, ey, ez) && !(stalled && p.perturb()) {
			break
		}
	}

	copy(p.params, p.best)
	if err := p.computeFrames(); err != nil {
		return err
	}
	ex, ey, ez, err2 := p.residual2(tx, ty, tz)
	if err2 < eps2 {
		return nil
	}
	return p.failureReason(tx, ty, tz, ex, ey, ez, eps2, bestStalled)
}

// descend runs at most `budget` damped least-squares iterations from p.params
// (frames already computed). On return p.params == p.q is the lowest-residual
// iterate and H0i is evaluated there; e and err2 are its residual.
func (p *DenavitHartenberg) descend(tx, ty, tz, eps2 float32, budget int) (used int, ex, ey, ez, err2 float32, stalled bool, err error) {
	n := len(p.c)
	ex, ey, ez, err2 = p.residual2(tx, ty, tz)
	copy(p.q, p.params)

	lambda := lambdaInit * p.scale
	window2 := err2
	for ; used < budget && err2 >= eps2; used++ {
		p.jacobian()
		// Clamp-and-zero-column: a joint on a limit whose gradient points
		// outward takes no part in the step.
		anyBlocked := false
		for i := range n {
			if p.blocked(i, ex, ey, ez) {
				p.jac[i], p.jac[n+i], p.jac[2*n+i] = 0, 0, 0
				anyBlocked = true
			}
		}
		// Crawling along a limit: end the attempt so a restart can try another
		// branch instead of spending the budget here.
		if used > 0 && used%crawlWindow == 0 {
			if anyBlocked && err2 > crawlRatio*window2 {
				stalled = true
				return
			}
			window2 = err2
		}
		// Aim at most maxTargetStep·scale towards the target per iteration:
		// the linearisation only holds near the current pose (Buss' clamp).
		sx, sy, sz := ex, ey, ez
		if lim := maxTargetStep * p.scale; err2 > lim*lim {
			s := lim / math32.Sqrt(err2)
			sx, sy, sz = ex*s, ey*s, ez*s
		}
		if p.limitAwareStep(sx, sy, sz, lambda) {
			p.capStep()
			for i := range p.params {
				p.params[i] = p.move(i, p.q[i]+p.dq[i])
			}
			if err = p.computeFrames(); err != nil {
				return
			}
			nex, ney, nez, ne2 := p.residual2(tx, ty, tz)
			if ne2 < err2 {
				copy(p.q, p.params)
				ex, ey, ez, err2 = nex, ney, nez, ne2
				lambda = math32.Max(lambda*lambdaDown, lambdaMin*p.scale)
				continue
			}
			copy(p.params, p.q)
			if err = p.computeFrames(); err != nil {
				return
			}
		}
		lambda *= lambdaUp
		if lambda > lambdaMax*p.scale {
			stalled = true // no damping level improves the residual: local minimum
			used++
			return
		}
	}
	return
}

// perturb prepares a restart from p.q nudged off a stationary point (e.g. a
// stretched, singular pose whose Jacobian is orthogonal to the error): joints
// alternately move by ±perturbAngle / ±perturbLinear·scale (wrapped/clamped;
// the other sign when a limit swallows the nudge).
func (p *DenavitHartenberg) perturb() bool {
	for i := range p.c {
		c := &p.c[i]
		d := float32(perturbAngle)
		if !c.angular() {
			d = perturbLinear * p.scale
		}
		if i%2 == 1 {
			d = -d
		}
		v := p.move(i, p.q[i]+d)
		if math32.Abs(v-p.q[i]) < 0.5*math32.Abs(d) {
			v = p.move(i, p.q[i]-d)
		}
		p.params[i] = v
	}
	return true
}

// reshape prepares a restart from p.q for the most proximal limit-blocked
// angular joint i, taking the first option that changes the pose:
//   - if the next angular joint j turns about a parallel axis (a planar
//     elbow), flip the elbow (q_j → −q_j) and re-aim joint i at the target
//     (a femur pinned while the knee bends the wrong way);
//   - re-aim joint i at the target (a yaw pinned while the folded foot is
//     already behind its axis);
//   - aim joint i directly away from the target (a yaw pinned while aiming at
//     a target behind its axis: the folded leg then reaches it in-limit).
//
// Angles are wrapped/clamped into the limits. Frames must be at p.q.
func (p *DenavitHartenberg) reshape(tx, ty, tz, ex, ey, ez float32) bool {
	p.jacobian()
	for i := range p.c {
		if !p.c[i].angular() || !p.blocked(i, ex, ey, ez) {
			continue
		}
		if j := p.nextAngular(i); j >= 0 && p.parallelAxes(i, j) && p.flipElbow(i, j, tx, ty, tz) {
			return true
		}
		aim := p.aimAngle(i, tx, ty, tz)
		for _, off := range [2]float32{0, math32.Pi} {
			if v := p.c[i].wrapLimit(p.q[i] + aim + off); math32.Abs(v-p.q[i]) > 1e-3 {
				p.params[i] = v
				return true
			}
		}
	}
	return false
}

func (p *DenavitHartenberg) nextAngular(i int) int {
	for j := i + 1; j < len(p.c); j++ {
		if p.c[j].angular() {
			return j
		}
	}
	return -1
}

// axis returns the rotation axis and a point on it for angular joint i from
// the current frames (θ: z and origin of H0i[i]; α: x and origin of H0i[i+1]).
func (p *DenavitHartenberg) axis(i int) (ax, ay, az, ox, oy, oz float32) {
	if p.c[i].Index == 1 {
		H := &p.H0i[i+1]
		return H[0][0], H[1][0], H[2][0], H[0][3], H[1][3], H[2][3]
	}
	H := &p.H0i[i]
	return H[0][2], H[1][2], H[2][2], H[0][3], H[1][3], H[2][3]
}

func (p *DenavitHartenberg) parallelAxes(i, j int) bool {
	ax, ay, az, _, _, _ := p.axis(i)
	bx, by, bz, _, _, _ := p.axis(j)
	cx, cy, cz := ay*bz-az*by, az*bx-ax*bz, ax*by-ay*bx
	return cx*cx+cy*cy+cz*cz < 1e-6
}

// flipElbow sets params to p.q with q_j negated and q_i re-aimed at the
// target. Frames must be at p.q on entry; they are left at the new pose.
func (p *DenavitHartenberg) flipElbow(i, j int, tx, ty, tz float32) bool {
	v := p.c[j].wrapLimit(-p.q[j])
	if math32.Abs(v-p.q[j]) < 1e-3 {
		return false // straight elbow: nothing to flip
	}
	p.params[j] = v
	if p.computeFrames() != nil {
		copy(p.params, p.q)
		return false
	}
	p.params[i] = p.c[i].wrapLimit(p.q[i] + p.aimAngle(i, tx, ty, tz))
	return true
}

// aimAngle is the rotation of angular joint i (about its axis, current
// frames) that turns the effector direction, seen from the axis, towards the
// target.
func (p *DenavitHartenberg) aimAngle(i int, tx, ty, tz float32) float32 {
	ax, ay, az, ox, oy, oz := p.axis(i)
	ux, uy, uz := p.pos[0]-ox, p.pos[1]-oy, p.pos[2]-oz
	wx, wy, wz := tx-ox, ty-oy, tz-oz
	du, dw := ax*ux+ay*uy+az*uz, ax*wx+ay*wy+az*wz
	ux, uy, uz = ux-du*ax, uy-du*ay, uz-du*az
	wx, wy, wz = wx-dw*ax, wy-dw*ay, wz-dw*az
	sin := ax*(uy*wz-uz*wy) + ay*(uz*wx-ux*wz) + az*(ux*wy-uy*wx)
	cos := ux*wx + uy*wy + uz*wz
	return math32.Atan2(sin, cos)
}

// move maps a joint value after a step: wrapped/clamped into the limits, or
// unchanged while the limits are lifted.
func (p *DenavitHartenberg) move(i int, v float32) float32 {
	if p.lifted {
		return v
	}
	return p.c[i].wrapLimit(v)
}
