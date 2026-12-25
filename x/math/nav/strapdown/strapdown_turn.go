// Turn and zero-velocity handling: integration, quiet and calm tracking, ZUPT, turn errors and axis learning.

package strapdown

import (
	"github.com/chewxy/math32"
)

// integrate takes one sample of acceleration into the velocity and the
// position, with damping if configured. A rotation in place goes into the
// shadow instead, and the body holds still.
func (n *Nav) integrate(s *reading) {
	c := &n.cfg
	dt := s.dt
	keep := float32(1)
	if c.Damping > 0 {
		keep = max(1-c.Damping*dt, 0)
	}
	for i := range 3 {
		// trapezoid on both integrals: the samples are of a smooth motion,
		// and taking each acceleration for the whole step before it would
		// add half a step of it to the velocity (1 cm/s for a 2 m/s² stroke
		// at 100 Hz, a centimetre a second of drift)
		a := s.r[i] - n.Bias[i]
		if n.rot { // the shadow takes it; the body holds still
			sh := &n.sRot
			v := sh.V[i] + (sh.A[i]+a)*dt/2
			sh.P[i] += (sh.V[i] + v) * dt / 2
			sh.V[i], sh.A[i] = v, a
			a = 0
		}
		v := (n.V[i] + (n.aInt[i]+a)*dt/2) * keep
		n.P[i] += (n.V[i] + v) * dt / 2
		n.V[i], n.aInt[i] = v, a
	}
}

// accumulateTurn adds the sample to the turn's error terms: an error δb in
// the sensor-frame offsets adds (R − R0)·δb to the world acceleration from
// the motion's start, so m1·δb to the velocity and m2·δb to P (see
// turnErr).
func (n *Nav) accumulateTurn(dt float32) {
	R := matrix(n.att)
	for k := range 9 {
		n.m1[k] += (R[k] - n.r0[k]) * dt
		n.m2[k] += n.m1[k] * dt
	}
}

// trackQuiet keeps the quiet stretch: how long the motion has looked still
// at once (quiet gyro, no acceleration, and a speed under StillSpeed), with
// what its samples add up to. It returns whether the motion turned and how
// long its quiet stretch must last to be a rest.
//
// Rest: everything quiet at once for StillTime, the speed included; or
// looking still for MaxGlide whatever the speed (bounds the drift).
// Vertical speed always counts. Horizontal speed counts over the first
// MaxGlide of a motion: a slow stroke (30 cm in 2 s) stays under
// StillAccel for 0.36 s around its peak speed, and a gentle one
// throughout; past that, over a long motion, the horizontal velocity
// drifts by as much as a gentle stroke's speed (4 cm/s after an 8 s
// Pong rally) and would keep the body from ever resting. A rotation in
// place integrates nothing, so its speed is zero; what is left in its
// acceleration over its rest is the bias's error at the new attitude
// (0.07 m/s² for a 0.05 m/s² sensor bias over 60°), and the rest starts
// from the biases corrected by it (see learnTurn), or its first moments
// would read the error as a gentle start.
//
// A turned motion (a rotation in place, or one that turned by more
// than chordTurn) rests on a steady force: what the turn left is the
// sensor's bias turned with it (0.3 m/s² for an MPU6050's 0.5 m/s²
// offset over 40°), past StillAccel, and only a rest at the new
// attitude can learn it (see learnTurn). Its speed is not asked: that
// leftover built it (a stroke right after a 45° turn with 0.09 m/s² of
// offsets kept 0.07 m/s² of it, never rested and drifted 1.3 m in
// 30 s); the rest takes it back with the leftover's own error (see
// turnErr). A hand pushing steadily and constantly just after a turn
// would be taken for bias, and a glide after a turn rests at once
// (its distance is lost). The force average restarts with each turn.
// The rest needs StillTime + AvgTime/2, and what it learns must be the
// turn's leftover, constant, not a gentle stroke right after the turn
// (its acceleration lies within a fifth of its peak for 0.3 of the
// stroke, under the 0.55 s window for strokes up to 1.8 s; a 0.3 s
// rest on the plateau of a 5 cm stroke over 1.5 s put 0.22 m/s² into
// the offsets). Longer, the rest after a turn with uncalibrated
// offsets no longer fitted a 1 s hold.
func (n *Nav) trackQuiet(s *reading) (turned bool, need float32) {
	c := &n.cfg
	dt := s.dt
	n.movingFor += dt
	h2 := float32(0)
	if n.movingFor < c.MaxGlide {
		h2 = n.V[0]*n.V[0] + n.V[1]*n.V[1]
	}
	turned = n.rot || n.chordMax >= chordTurn
	need = c.StillTime
	if turned {
		need += c.AvgTime / 2
	}
	if !(s.quiet && (s.calm || turned && s.steady) && (turned || h2+n.V[2]*n.V[2] < c.StillSpeed*c.StillSpeed)) {
		n.clearQuiet()
		return turned, need
	}
	if n.quietFor == 0 && turned {
		// the motion ends here, if this stretch becomes its rest
		n.endP, n.endM2, n.endT = n.sRot.P, n.m2, n.rotFor
		n.endV, n.endM1 = n.V, n.m1
		if n.rot {
			n.endV = n.sRot.V
		}
	}
	n.quietFor += dt
	late := n.quietFor > need/2
	if late {
		n.lateFor += dt
	}
	for i := range 3 {
		e := (s.r[i] - n.Bias[i]) * dt
		n.quietSum[i] += e
		n.quietSq += e * e / dt
		if late {
			n.quietLate[i] += e
		}
	}
	return turned, need
}

// clearQuiet starts the quiet stretch again.
func (n *Nav) clearQuiet() {
	n.quietFor, n.quietSum, n.quietLate, n.quietSq, n.lateFor = 0, [3]float32{}, [3]float32{}, 0, 0
}

// trackCalm keeps how long the body has looked still whatever its speed
// (calmFor: quiet gyro, no acceleration) and, with a steady force too, what
// its acceleration adds up to (glideFor, glideSum), for a glide's rest.
func (n *Nav) trackCalm(s *reading) {
	if s.quiet && s.calm {
		n.calmFor += s.dt
	} else {
		n.calmFor = 0
	}
	if s.quiet && s.calm && s.steady {
		n.glideFor += s.dt
		for i := range 3 {
			n.glideSum[i] += (s.r[i] - n.Bias[i]) * s.dt
		}
	} else {
		n.glideFor, n.glideSum = 0, [3]float32{}
	}
}

// checkTurnedQuiet drops the quiet stretch of a turned motion if it is not
// yet the rest: the stretch must be constant, and explain the motion's end.
func (n *Nav) checkTurnedQuiet(dt float32) {
	if !n.quietIsConstant(dt) || !n.quietExplainsEnd(dt) {
		n.clearQuiet()
	}
}

// quietIsConstant reports whether the turned motion's quiet stretch holds
// only noise about a constant. If the stretch's two halves differ by
// more than its noise (and by StillAccel/16: a sensor that shows
// none would otherwise never rest after a turn), or its samples
// spread about their mean by more than the noise (four standard
// deviations of a variance of N samples, and the same floor), a
// stroke is under way, so no rest yet. The halves catch a slope;
// the spread catches a stroke's hump, whose halves agree (the
// first 0.55 s of 3 cm in 1 s right after a turn peaks at 0.17 m/s²
// and was learned as 0.13 m/s² of offsets)
// (each half by its own time: a sample off between them biased the
// means 3.6 % of the leftover apart, and after a 90° turn with an
// uncalibrated MPU6050's offsets the rest missed a 1 s hold).
func (n *Nav) quietIsConstant(dt float32) bool {
	c := &n.cfg
	tA, tB := n.quietFor-n.lateFor, n.lateFor
	var d2, m2 float32
	for i := range 3 {
		d := n.quietLate[i]/tB - (n.quietSum[i]-n.quietLate[i])/tA
		d2 += d * d
		m := n.quietSum[i] / n.quietFor
		m2 += m * m
	}
	floor := c.StillAccel * c.StillAccel / quietFloorDiv
	spread := n.quietSq/n.quietFor - m2
	bad := d2 > max(floor, halvesVar*n.noise2*dt*(1/tA+1/tB)) || spread > max(floor, spreadVar*n.noise2*(1+spreadTail*math32.Sqrt(2*dt/(3*n.quietFor))))
	return !bad
}

// quietExplainsEnd reports whether the quiet stretch explains the motion's
// end: an offsets' error δb built m1·δb of velocity by the time the stretch
// began, and no stroke's speed may be left there (2·StillSpeed, or four
// standard deviations of the noise integrated over the motion: 0.03 m/s² of
// noise leaves up to 2 cm/s after a 1 s stroke), beyond what offsets the
// rest cannot read could build (offsetMax through m1 along the turn's axis,
// or all of m1 for a turn that came back to where it began: a tilt there and
// back otherwise never rested). A stroke still slowing down looks like an
// offset over 0.55 s (3 cm in 1.5 s, 0.83 s in: −0.05 to −0.02 m/s²) but
// still moves at 3.7 cm/s; so does a glide.
func (n *Nav) quietExplainsEnd(dt float32) bool {
	c := &n.cfg
	e := [3]float32{n.quietSum[0] / n.quietFor, n.quietSum[1] / n.quietFor, n.quietSum[2] / n.quietFor}
	db, s := n.turnErr(e)
	v := mul(n.endM1, db)
	var v2, u2 float32
	for i := range 3 {
		x := n.endV[i] - v[i]
		v2 += x * x
	}
	if s > sMin {
		m := mul(n.endM1, n.turnAxis())
		u2 = m[0]*m[0] + m[1]*m[1] + m[2]*m[2]
	} else {
		for k := range 9 {
			u2 += n.endM1[k] * n.endM1[k]
		}
	}
	lim := max(endSpeeds*c.StillSpeed, endSigmas*math32.Sqrt(n.noise2*dt*n.endT)) + offsetMax*math32.Sqrt(u2)
	return !(v2 > lim*lim)
}

// zupt ends the motion at a rest. The acceleration was nil over the whole
// quiet stretch, so the velocity left now was there all along and is error (a
// real stroke's tail has slowed to nothing): take back its distance.
// Horizontally, once its speed no longer holds rest off, the velocity is
// drift that was there for as long as the body has looked still: take back
// that stretch's distance.
func (n *Nav) zupt(turned bool, need, dt float32) {
	c := &n.cfg
	win := n.glideFor
	if n.quietFor >= need {
		win = n.quietFor
	}
	winH := win
	if n.movingFor >= c.MaxGlide {
		winH = max(win, n.calmFor)
	}
	v := n.V
	if turned && n.quietFor >= need {
		n.takeBackTurn(&v, dt)
	}
	// a glide's rest: what is left in its acceleration (a bias gone
	// wrong, 0.006 m/s² of slow noise after a stroke, or a stroke's
	// start learned as a turn's leftover) built the velocity up over
	// the glide, so not all of it was there throughout: take back
	// V·T − ē·T²/2 (the plain V·T sent a 3 cm stroke 11 cm on)
	var eg [3]float32
	if n.quietFor < need {
		for i := range 3 {
			eg[i] = n.glideSum[i] / n.glideFor
		}
	}
	n.P[0] -= v[0]*winH - eg[0]*winH*winH/2
	n.P[1] -= v[1]*winH - eg[1]*winH*winH/2
	n.P[2] -= v[2]*win - eg[2]*win*win/2
	n.Still = true
	n.V, n.aInt = [3]float32{}, [3]float32{}
	n.rest()
}

// takeBackTurn corrects a turned motion at its rest. What is left is the
// offsets' error δb; it was in the motion from its start: out of P, PB and
// the velocity v with it. A rotation in place built nothing: what its shadow
// holds, less that error, is a translation if it stands out of what the
// noise and unlearned offsets can make (see register). The error is then
// learned into the biases.
func (n *Nav) takeBackTurn(v *[3]float32, dt float32) {
	e := [3]float32{n.quietSum[0] / n.quietFor, n.quietSum[1] / n.quietFor, n.quietSum[2] / n.quietFor}
	db, s := n.turnErr(e)
	if n.rot {
		n.register(db, s, dt)
	} else {
		p, vc := mul(n.m2, db), mul(n.m1, db)
		for i := range 3 {
			n.P[i] -= p[i]
			v[i] -= vc[i]
		}
	}
	n.learnTurn(e, db, s)
}

// register decides at the rest after a rotation in place whether it
// carried a translation that never showed (a gentle stroke while the wrist
// turns): what the shadow integrated up to the motion's end (where the
// quiet stretch began), less the offsets' error over it (m2·δb), is taken
// up into P if it stands out of what the noise can give it (four standard
// deviations per axis of the noise integrated twice over the motion,
// σ²·dt·T³/3) and of what offsets the rest cannot read can give it (all
// of m2 through offsetMax after a turn under sMin; along a larger turn's
// axis m2 holds nothing), and never under 1 cm. A tilt in place then moves
// nothing; a gentle stroke while the wrist wobbles shows at its rest.
// (Weighing δb's own noise as well, through m2·(R1 − R0)ᵀ/s, lost more
// strokes and kept no tilt any better.)
func (n *Nav) register(db [3]float32, s float32, dt float32) {
	p := mul(n.endM2, db)
	d := [3]float32{n.endP[0] - p[0], n.endP[1] - p[1], n.endP[2] - p[2]}
	T := n.endT
	var2 := n.noise2 * dt * T * T * T / 3
	var u2 float32
	if s <= sMin {
		for k := range 9 {
			u2 += n.endM2[k] * n.endM2[k]
		}
	}
	thr := max(minRegister, registerSigmas*math32.Sqrt(var2)) + offsetMax*math32.Sqrt(u2)
	if d[0]*d[0]+d[1]*d[1]+d[2]*d[2] <= thr*thr {
		return
	}
	for i := range 3 {
		n.P[i] += d[i]
	}
}

// sMin is the smallest 2 − 2·cos φ (a turn of 0.6°) from which turnErr
// reads the offsets' error for the motion itself.
const sMin = 1e-4

// turnErr reads e, the acceleration left at the first rest after a turn,
// as an error in the offsets. The attitude's error is fixed in the world
// (the gyro carries it so) and at the rest before the turn was cancelled
// with the part of the accelerometer's bias it could not tell from tilt;
// but that bias turns with the sensor. So e = (R1 − R0)·δb, R0 and R1 the
// attitudes before and after, δb the error in the sensor-frame bias sb;
// and (R1 − R0)ᵀ(R1 − R0) = (2 − 2·cos φ)(I − uuᵀ) for a turn by φ about
// u, so δb = (R1 − R0)ᵀ·e / (2 − 2·cos φ) across the axis (along it
// nothing shows). It returns δb (zero under sMin) and s = 2 − 2·cos φ.
func (n *Nav) turnErr(e [3]float32) (db [3]float32, s float32) {
	q0, q1 := n.attRest, n.att
	d := q0[0]*q1[0] + q0[1]*q1[1] + q0[2]*q1[2] + q0[3]*q1[3]
	s = 4 * (1 - d*d) // 2 − 2·cos φ
	if !n.calibrated || s <= sMin {
		return db, s
	}
	a := rotate([4]float32{q1[0], -q1[1], -q1[2], -q1[3]}, e)
	b := rotate([4]float32{q0[0], -q0[1], -q0[2], -q0[3]}, e)
	return [3]float32{(a[0] - b[0]) / s, (a[1] - b[1]) / s, (a[2] - b[2]) / s}, s
}

// turnAxis is the axis of the turn since the motion began, in the sensor
// frame: the vector part of attRest⁻¹·att, along which turnErr reads
// nothing.
func (n *Nav) turnAxis() [3]float32 {
	a, b := n.attRest, n.att
	x := a[0]*b[1] - a[1]*b[0] - a[2]*b[3] + a[3]*b[2]
	y := a[0]*b[2] + a[1]*b[3] - a[2]*b[0] - a[3]*b[1]
	z := a[0]*b[3] - a[1]*b[2] + a[2]*b[1] - a[3]*b[0]
	l := math32.Sqrt(x*x + y*y + z*z)
	if !(l > 0) {
		return [3]float32{}
	}
	return [3]float32{x / l, y / l, z / l}
}

// learnTurn takes e and its reading db (turnErr) into the biases: sb takes
// δb and Bias the rest of e, which cancels e now; Bias's horizontal part,
// the tilt mistaken for bias before, levels back into the attitude (see
// tilt). A turn under 20° (s under 0.12) gives Bias e whole: the division
// mostly amplifies the noise, and sb would keep it (a 0.1 rad turn the
// gyro saw and the body did not make put its leak into sb as 3 m/s²);
// even a small turn's change matters: left to the rest's average, a 15°
// tilt held still woke the body.
func (n *Nav) learnTurn(e, db [3]float32, s float32) {
	if s < 0.12 {
		db = [3]float32{}
	}
	w := rotate(n.att, db)
	for i := range 3 {
		n.sb[i] += db[i]
		n.Bias[i] += e[i] - w[i]
	}
}
