// Descent steps: Jacobian, column scale, limit-aware and damped-least-squares steps, step cap.

package dh

import (
	"github.com/chewxy/math32"
)

// jacobian fills p.jac with the position Jacobian from H0i (standard DH):
// θ: zᵢ × (pₙ − oᵢ); α: xᵢ₊₁ × (pₙ − oᵢ₊₁); r: xᵢ₊₁; d: zᵢ, where zᵢ, oᵢ are
// the z axis and origin of H0i[i] and xᵢ₊₁, oᵢ₊₁ the x axis and origin of
// H0i[i+1]. Columns are scaled by colScale (J·S) so every column is a length.
func (p *DenavitHartenberg) jacobian() {
	n := len(p.c)
	Hn := &p.H0i[n]
	pnx, pny, pnz := Hn[0][3], Hn[1][3], Hn[2][3]
	for i := range p.c {
		var cx, cy, cz float32
		switch p.c[i].Index {
		case 0, 1:
			ax, ay, az, ox, oy, oz := p.axis(i)
			dx, dy, dz := pnx-ox, pny-oy, pnz-oz
			cx, cy, cz = ay*dz-az*dy, az*dx-ax*dz, ax*dy-ay*dx
		case 2:
			H := &p.H0i[i+1]
			cx, cy, cz = H[0][0], H[1][0], H[2][0]
		case 3:
			H := &p.H0i[i]
			cx, cy, cz = H[0][2], H[1][2], H[2][2]
		}
		s := p.colScale(i)
		p.jac[i], p.jac[n+i], p.jac[2*n+i] = cx*s, cy*s, cz*s
	}
}

// colScale is S in J·S: 1 for angular joints (columns already lengths), the
// chain scale for r/d joints (unitless columns), so the damping λ — a length —
// weighs all joints alike in any length unit. Steps solved in scaled
// coordinates are mapped back by the same factor.
func (p *DenavitHartenberg) colScale(i int) float32 {
	if p.c[i].angular() {
		return 1
	}
	return p.scale
}

// limitAwareStep computes a damped least-squares step in which joints sitting
// on a limit never step outward: such a joint's Jacobian column is zeroed and
// the step recomputed (active set, at most one pass per joint).
func (p *DenavitHartenberg) limitAwareStep(ex, ey, ez, lambda float32) bool {
	if p.lifted {
		return p.dlsStep(ex, ey, ez, lambda)
	}
	n := len(p.c)
	for range n + 1 {
		if !p.dlsStep(ex, ey, ez, lambda) {
			return false
		}
		changed := false
		for i := range n {
			c := &p.c[i]
			if c.continuous() || p.dq[i] == 0 {
				continue
			}
			if (p.params[i] >= c.Max && p.dq[i] > 0) || (p.params[i] <= c.Min && p.dq[i] < 0) {
				p.jac[i], p.jac[n+i], p.jac[2*n+i] = 0, 0, 0
				changed = true
			}
		}
		if !changed {
			return true
		}
	}
	return true
}

// dlsStep solves (J'J'ᵀ + λ²I)y = e by 3×3 Cholesky for the scaled Jacobian
// J' = J·S and sets p.dq = S·J'ᵀy.
// It reports false if the system is numerically not positive definite.
func (p *DenavitHartenberg) dlsStep(ex, ey, ez, lambda float32) bool {
	n := len(p.c)
	j0, j1, j2 := p.jac[:n], p.jac[n:2*n], p.jac[2*n:3*n]
	var a00, a01, a02, a11, a12, a22 float32
	for i := range n {
		a00 += j0[i] * j0[i]
		a01 += j0[i] * j1[i]
		a02 += j0[i] * j2[i]
		a11 += j1[i] * j1[i]
		a12 += j1[i] * j2[i]
		a22 += j2[i] * j2[i]
	}
	l2 := lambda * lambda
	a00 += l2
	a11 += l2
	a22 += l2

	if !(a00 > 0) {
		return false
	}
	l00 := math32.Sqrt(a00)
	l10 := a01 / l00
	l20 := a02 / l00
	d1 := a11 - l10*l10
	if !(d1 > 0) {
		return false
	}
	l11 := math32.Sqrt(d1)
	l21 := (a12 - l20*l10) / l11
	d2 := a22 - l20*l20 - l21*l21
	if !(d2 > 0) {
		return false
	}
	l22 := math32.Sqrt(d2)

	y0 := ex / l00
	y1 := (ey - l10*y0) / l11
	y2 := (ez - l20*y0 - l21*y1) / l22
	x2 := y2 / l22
	x1 := (y1 - l21*x2) / l11
	x0 := (y0 - l10*x1 - l20*x2) / l00

	for i := range n {
		p.dq[i] = (j0[i]*x0 + j1[i]*x1 + j2[i]*x2) * p.colScale(i)
	}
	return true
}

// capStep clamps each joint step to its cap (per joint: one poorly
// conditioned joint must not freeze the others, as uniform scaling would).
func (p *DenavitHartenberg) capStep() {
	for i := range p.dq {
		limit := float32(maxAngleStep)
		if !p.c[i].angular() {
			limit = maxLinearStep * p.scale
		}
		p.dq[i] = math32.Max(-limit, math32.Min(limit, p.dq[i]))
	}
}
