// Rest detection: measuring a reading, first rest, stale bias, leaving rest, rotation watch and tilt.

package strapdown

import (
	"github.com/chewxy/math32"
)

// measure judges the sample: a quiet gyro; a specific force steady at its
// running average (needs no bias); no linear acceleration left after the
// bias; and a settled attitude: the world acceleration not drifting. An
// attitude filter still turning towards the true tilt after power-on
// moves it while the force stays steady; two averages of it then part
// by about half the error left, which would otherwise be learned as
// bias. They restart together after motion, so only an ongoing drift
// parts them. The first rest judges the force steady with a hand's
// tremor averaged out (held: the force over AvgTime/8 against its
// average): the tremor's 8 Hz part took a single sample out of
// StillAccel on about 30 % of samples in a shaky hand, and with it the
// unbroken StillTime+AvgTime the first rest needs; a stroke's
// acceleration passes the short average.
func (n *Nav) measure(s *reading, f, w [3]float32) {
	c := &n.cfg
	dt, r := s.dt, s.r
	spin2 := w[0]*w[0] + w[1]*w[1] + w[2]*w[2]
	if !n.primed {
		n.avg, n.fHeld, n.rFast, n.rSlow, n.primed = f, f, r, r, true
	}
	if spin2 >= c.StillGyro*c.StillGyro {
		// turning: the force follows the attitude, and steadiness counts
		// from when the gyro goes quiet (a 40° turn moves it 6.7 m/s²,
		// which the average would take 1.75 s to forget)
		n.avg, n.fHeld = f, f
	}
	k := min(dt/c.AvgTime, 1)
	k2 := min(fastDiv*dt/c.AvgTime, 1)
	kh := min(heldDiv*dt/c.AvgTime, 1)
	var steady2, held2, left2 float32
	for i := range 3 {
		d := f[i] - n.avg[i]
		n.avg[i] += k * d
		steady2 += d * d
		n.fHeld[i] += kh * (f[i] - n.fHeld[i])
		h := n.fHeld[i] - n.avg[i]
		held2 += h * h
		e := r[i] - n.Bias[i]
		left2 += e * e
	}
	lim2 := c.StillAccel * c.StillAccel
	s.quiet = spin2 < c.StillGyro*c.StillGyro
	s.steady, s.calm = steady2 < lim2, left2 < lim2
	s.held = held2 < lim2
	var trend2 float32
	if !s.quiet || !s.held {
		n.rFast, n.rSlow = r, r
	} else {
		for i := range 3 {
			n.rFast[i] += k2 * (r[i] - n.rFast[i])
			n.rSlow[i] += k * (r[i] - n.rSlow[i])
			t := n.rFast[i] - n.rSlow[i]
			trend2 += t * t
		}
	}
	s.settled = trend2 < lim2*settledTrend
}

// firstRest is one sample before the first rest has been learned. There is no
// bias to judge acceleration by, so the rest is a steady force and a
// settled attitude; the bias is the plain mean of the rest's samples. Nothing
// is integrated: the Nav holds the origin.
func (n *Nav) firstRest(s *reading, w [3]float32) {
	c := &n.cfg
	r, dt := s.r, s.dt
	if s.quiet && s.held && s.settled {
		n.stillFor += dt
	} else {
		n.stillFor = 0
	}
	n.Still = n.stillFor >= c.StillTime
	if !n.Still {
		return // no bias yet: hold the origin
	}
	n.learned++
	n.bN = n.learned
	var e2 float32
	for i := range 3 {
		e := r[i] - n.Bias[i]
		n.Bias[i] += (r[i] - n.Bias[i]) / n.learned
		n.A[i] = r[i] - n.Bias[i]
		if !n.seeded {
			n.gBias[i] += (w[i] - n.gBias[i]) / n.learned
		}
		e2 += e * e
	}
	// the noise too, so the first rest after it judges a gentle start
	// by it (left to warm up from zero, it read 0.6 of the noise 0.6 s
	// later and let the noise wake a still badge)
	n.noise2 += (e2/3 - n.noise2) / n.learned
	if n.stillFor >= c.StillTime+c.AvgTime {
		n.calibrated = true
		if !c.ExternalAttitude { // the filter levels its own
			n.tilt(n.Bias)
		}
		n.rest()
		if n.seeded {
			// the seed is as good as a long rest: the running averages
			// start at their longest (a 0.5 s one soon replaced a 3 s
			// calibration's gyro bias with its own noise)
			n.restFor = seedAvgs * c.AvgTime
		}
	}
}

// staleBias reports whether the bias has gone stale, and if so starts the
// calibration again. A strong acceleration held steady is no hand: the
// bias is stale, the stretch was a rest, and what was integrated over it is
// error. After a turn the turned rest, 0.55 s, comes before this at 0.8 s
// (with the halves timed exactly; a sample off made the rest after a 90°
// turn with uncalibrated offsets miss, and this then threw the attitude
// away).
func (n *Nav) staleBias(s *reading) bool {
	c := &n.cfg
	if s.quiet && s.steady && !s.calm {
		if n.staleFor == 0 {
			n.pStale = n.P
		}
		n.staleFor += s.dt
	} else {
		n.staleFor = 0
	}
	if n.staleFor < c.StillTime+c.AvgTime {
		return false
	}
	// the attitude goes back to the filter's (a gyro glitch, or the
	// filter still settling); its averages start again from there
	n.calibrated, n.learned, n.staleFor, n.primed = false, 0, 0, false
	n.stillFor, n.Still = c.StillTime, true
	n.P, n.V, n.aInt = n.pStale, [3]float32{}, [3]float32{}
	return true
}

// stillHolds reports whether the body, at rest, stays at rest: the gyro
// quiet, and no acceleration that is not steady. With no acceleration to see
// (a gentle start) only speed shows: the shadow's, vertically at
// StillSpeed/2 and horizontally at StillSpeed (two axes of noise: 0.03 m/s²
// over a 0.6 s shadow is 2.3 mm/s each, and at half the speed a still badge
// kept waking). Both rise to what the noise measured at rest can give the
// shadow (5 standard deviations, and the same tail for two axes): it
// integrates the noise over its age T, and the bias it runs against
// (biasOld, the mean of N samples) is off by noise/√N, which T multiplies;
// so σv² = σ²·(dt·T + T²/N). At 0.03 m/s² that is 11 mm/s at a long rest,
// 16 mm/s right after a turn (its bias is 0.3 s old).
func (n *Nav) stillHolds(s *reading) bool {
	c := &n.cfg
	wake := !s.quiet || !s.calm && !s.steady
	if s.calm {
		T := n.snapFor + c.StillTime
		sv2 := n.noise2 * (s.dt*T + T*T/max(n.bN, 1))
		vz := max(c.StillSpeed*c.StillSpeed/4, startTailZ*sv2)
		vh := max(c.StillSpeed*c.StillSpeed, startTailH*sv2)
		v := n.sOld.V
		wake = wake || v[2]*v[2] >= vz || v[0]*v[0]+v[1]*v[1] >= vh
	}
	return !wake
}

// leaveRest starts a motion from rest. Moving since before the older
// snapshot at the latest, it takes up what was integrated from there,
// against the bias of then; woken by the gyro alone it is a rotation, until
// something shows a translation (see watchRotation), and none of a turn was
// learned, so the accelerometer bias now is the freshest.
func (n *Nav) leaveRest(s *reading) {
	if s.translates() {
		n.Bias = n.biasOld
		n.V, n.aInt = n.sOld.V, n.sOld.A
		for i := range 3 {
			n.P[i] += n.sOld.P[i]
		}
	}
	// the gyro bias goes back to the older snapshot whatever woke the
	// body: a slow turn's first samples, under StillGyro, were learned
	// into it at rest
	n.gBias = n.gbOld
	n.Still, n.quietFor, n.glideFor, n.movingFor, n.calmFor, n.glideSum = false, 0, 0, 0, 0, [3]float32{}
	// woken by the gyro alone: a rotation, until something shows a
	// translation; the force's magnitude now is the reference a turn in
	// place keeps
	n.rot = !s.translates()
	a := [3]float32{n.avg[0] - n.sb[0], n.avg[1] - n.sb[1], n.avg[2] - n.sb[2]}
	n.fRest = math32.Sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2])
	n.sRot, n.chordMax, n.rotFor = shadow{}, 0, 0
}

// watchRotation decides whether a motion that began as a turn has shown a
// translation. A rotation in place moves nothing, and integrating it only
// adds the errors a turn brings: the accelerometer's offsets turned with the
// sensor (0.09 m/s² over 60°), the attitude's own. So a motion that began as
// a turn integrates nothing while |f| stays near what it was at rest
// (turning does not change it; a vertical stroke does) and, with the gyro
// quiet, no unsteady acceleration shows. Near: within StillAccel, plus what
// unlearned offsets can make of the turn so far, |b|·|ĝ − ĝrest| with ĝ
// gravity's direction in the sensor frame and |b| up to offsetMax (an
// uncalibrated MPU6050's 0.32/−0.48/0.40 m/s² moved |f| 0.36 m/s² over 30°
// and read as a stroke; with that much allowed, 0.03 m/s² of noise never
// crosses). Then integration starts, from what the shadow integrated since
// the turn began. A translation that never shows itself (made while turning
// by a large angle that leaves |f| alone, a gentle stroke) is taken up at
// the rest after it (see register).
func (n *Nav) watchRotation(s *reading, f [3]float32) {
	c := &n.cfg
	g := rotate([4]float32{n.att[0], -n.att[1], -n.att[2], -n.att[3]}, [3]float32{0, 0, 1})
	gx, gy, gz := g[0]-n.gRest[0], g[1]-n.gRest[1], g[2]-n.gRest[2]
	chord := math32.Sqrt(gx*gx + gy*gy + gz*gz)
	n.chordMax, n.rotFor = max(n.chordMax, chord), n.rotFor+s.dt
	if !n.rot {
		return
	}
	fx, fy, fz := f[0]-n.sb[0], f[1]-n.sb[1], f[2]-n.sb[2]
	d := fx*fx + fy*fy + fz*fz - n.fRest*n.fRest
	tol := c.StillAccel + offsetMax*chord
	if abs(d) > 2*n.fRest*tol || s.quiet && !s.calm && !s.steady {
		// a translation after all: take up what a shadow integrated
		// since the turn began, so a stroke made while turning is
		// kept from its start
		n.rot = false
		n.V, n.aInt = n.sRot.V, n.sRot.A
		for i := range 3 {
			n.P[i] += n.sRot.P[i]
		}
	}
}

// tilt moves the horizontal part of m (an acceleration seen at rest,
// already in Bias) out of the bias and into the attitude: at rest a
// horizontal force is a tilt error, and the gyro carries the attitude
// from then on. The force at rest stands g = G + Bias[2] tall (a z bias of
// a few tenths is common) and leans by θ, tan θ = |m|/g; turned upright
// it is F = √(g² + |m|²) tall, so the bias loses m and gains F − g
// vertically. lean turns by 2·atan(|d|/2), and tan(θ/2) = |m|/(F + g).
// Both snapshots move with it, so a motion that restores one finds it
// consistent with the attitude.
func (n *Nav) tilt(m [3]float32) {
	g := n.cfg.G + n.Bias[2]
	F := math32.Sqrt(g*g + m[0]*m[0] + m[1]*m[1])
	k := 2 / (F + g)
	n.att = lean(n.att, [3]float32{m[1] * k, -m[0] * k, 0})
	d := [3]float32{-m[0], -m[1], F - g}
	for i := range 3 {
		n.Bias[i] += d[i]
		n.biasNew[i] += d[i]
		n.biasOld[i] += d[i]
	}
}

// rest starts a rest: both bias snapshots are the bias now, both shadows
// empty, and the motion's references (its attitude, gravity's direction,
// the turn's error terms) start from here, so a motion is measured from
// its rest however it begins.
func (n *Nav) rest() {
	n.biasOld, n.biasNew, n.snapFor, n.restFor, n.rot, n.chordMax = n.Bias, n.Bias, 0, 0, false, 0
	n.sRot = shadow{}
	n.gbOld, n.gbNew = n.gBias, n.gBias
	n.sOld, n.sNew = shadow{}, shadow{}
	n.attRest, n.r0, n.m1, n.m2 = n.att, matrix(n.att), [9]float32{}, [9]float32{}
	n.gRest = rotate([4]float32{n.att[0], -n.att[1], -n.att[2], -n.att[3]}, [3]float32{0, 0, 1})
}

// atRest is one sample at rest: velocity zero, the bias learned, and the
// shadows integrate what is left after their snapshot's bias.
//
// The bias is a running average whose time constant grows with the rest,
// from AvgTime to 4·AvgTime: a strokes-without-pause rally integrates
// whatever error it has for seconds (0.002 m/s² of noise in a 0.5 s average
// is 6 mm over 3 s), and a long rest can afford a longer average.
//
// The first samples of a motion arrive before it is detected and are
// learned into the bias; a snapshot every StillTime keeps one from at least
// StillTime ago, so the motion starts from a bias and a shadow older than
// it.
func (n *Nav) atRest(r, w [3]float32, dt float32) {
	c := &n.cfg
	n.V, n.aInt = [3]float32{}, [3]float32{}
	n.restFor += dt
	k := min(dt/min(c.AvgTime+n.restFor, avgGrowth*c.AvgTime), 1)
	for i := range 3 {
		n.gBias[i] += k * (w[i] - n.gBias[i])
		n.Bias[i] += k * (r[i] - n.Bias[i])
	}
	n.sOld.step(r, n.biasOld, dt)
	n.sNew.step(r, n.biasNew, dt)
	n.snapFor += dt
	if n.snapFor >= c.StillTime {
		// level the attitude: move the older snapshot's horizontal bias
		// (a tilt error, at rest) into the attitude over 4·AvgTime; the
		// older snapshot has none of a motion's first samples
		if !c.ExternalAttitude {
			kl := min(n.snapFor/(avgGrowth*c.AvgTime), 1)
			n.tilt([3]float32{kl * n.biasOld[0], kl * n.biasOld[1], 0})
		}
		n.biasOld, n.biasNew, n.snapFor = n.biasNew, n.Bias, 0
		n.gbOld, n.gbNew = n.gbNew, n.gBias
		n.sOld, n.sNew = n.sNew, shadow{}
	}
}
