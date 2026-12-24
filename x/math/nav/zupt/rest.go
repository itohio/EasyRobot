package zupt

// restDetector decides, sample by sample, whether the body is at rest: it has looked still for long enough. Looking
// still is the three tests of SPEC.md: quiet and steady, which it low-passes itself, and windowed, which the window
// answers. The wrapped velocity's and the Filter's own output enter only as arguments.
type restDetector struct {
	gyro     [3]float32 // the rate less the bias, low-passed over GyroTime
	short    [3]float32 // the force, low-passed over ForceTime
	long     [3]float32 // the force, low-passed over AvgTime: the reference
	stillT   float32    // s: how long the body has looked still
	resting  bool
	byWindow bool // the last rest ended by the window test (a gentle stroke, seen late), not by the instant tests
}

// start sets the low-passes to the first sample: the rate less the bias w and the force acc.
func (d *restDetector) start(w, acc [3]float32) {
	d.gyro, d.short, d.long = w, acc, acc
}

// update takes one sample (the rate less the bias w, the force acc, the wrapped velocity vE) and says whether the
// body is at rest now, in d.resting. vOut is the Filter's output velocity, which tells a stroke's middle from rest.
func (d *restDetector) update(c *Config, win *window, dt float32, acc, w, vE, vOut [3]float32) {
	blend(&d.gyro, w, dt/(c.GyroTime+dt))
	blend(&d.short, acc, dt/(c.ForceTime+dt))
	blend(&d.long, acc, dt/(c.AvgTime+dt))
	quiet := norm2(d.gyro) < c.StillGyro*c.StillGyro
	steady := dist2(d.short, d.long) < c.StillForce*c.StillForce
	windowed := win.settled(c, vE)
	switch {
	case !quiet || !steady:
		d.stillT, d.resting, d.byWindow = 0, false, false
	case !windowed:
		d.stillT, d.resting, d.byWindow = 0, false, true
	default:
		d.stillT += dt
		need := c.StillTime
		if norm2(vOut) > c.MoveSpeed*c.MoveSpeed {
			need = c.MaxGlide
		}
		if d.stillT >= need {
			d.resting = true
		}
	}
}
