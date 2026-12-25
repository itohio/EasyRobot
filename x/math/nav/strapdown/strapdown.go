// Package strapdown dead-reckons the translation of a rigid body from an
// IMU: the accelerometer's specific force is rotated into the world by an
// attitude, gravity is removed, and the rest is integrated twice into
// velocity and position. Until its first rest the Nav takes the attitude
// of a filter (e.g. the mahony brick, [w,x,y,z], sensor to world, z up); from
// then on it carries its own on the gyro, less a gyro bias it learns at
// rest, and levels it to gravity only at rest. A filter leans its attitude
// into any acceleration it sees, so a slow horizontal stroke reads as tilt
// and cancels itself; the gyro does not. But a gyro's bias wanders (an
// MPU6050's by 0.0007 rad/s between rests), so between rests the Nav's own
// attitude drifts (about 1° in 25 s). Config.ExternalAttitude makes the
// filter's attitude the Nav's on every sample instead: the filter's
// levelling time constant (Mahony: 1/Kp) then sets the trade between the
// two, which is the caller's to choose. After every sample the Nav is the
// body's whole motion state: its attitude Q, position P and velocity V in
// the world and PB, VB in the body frame (a turn in place moves neither),
// linear acceleration A (world, every sample) and specific force F (sensor
// frame: gravity plus the body's own acceleration), for every consumer at
// once.
//
// Integrating an accelerometer drifts fast (a constant error e gives
// e·t²/2 of position), so the integrator leans on rest:
//
//   - Rest: the gyro is quiet, no linear acceleration is left (world
//     acceleration minus the learned bias) and the integrated speed is
//     under StillSpeed, all at once and without a break for StillTime. Low
//     acceleration alone is not rest: a gentle stroke (3 cm in 2 s peaks
//     at 0.04 m/s²) never shows more, only speed tells it apart. Vertical
//     speed always counts; horizontal speed over the first MaxGlide of a
//     motion (past that, over a long motion, the horizontal velocity
//     drifts by as much as a gentle stroke's speed). After a turn the
//     rules change (see Turns).
//   - Zero-velocity update (ZUPT): at rest, velocity is zero and the
//     position holds; the distance the velocity left over built while the
//     body looked still is taken back.
//   - Leaving rest: on a rotation, on a strong acceleration that is not
//     steady, or when the motion integrated during the rest (a shadow
//     velocity, from a bias snapshot StillTime to 2·StillTime old) passes
//     StillSpeed/2 vertically or StillSpeed horizontally, or five standard
//     deviations of what the noise (measured in the first rest) and the
//     bias's own error can give it, if that is more. The shadow's velocity
//     and distance are taken up, so a slow start is not lost.
//   - Rotation in place: a motion that begins with the gyro alone is a
//     rotation, and moves nothing while it lasts: a shadow integrates it
//     instead. If it shows a translation (|f| moving off its value at rest
//     by more than StillAccel plus what unlearned offsets can make of the
//     turn, an unsteady acceleration with the gyro quiet, or a speed no
//     turned offset could give), the motion is taken up from the shadow,
//     so a stroke made while turning is kept from its start. If not, its
//     rest decides: what the shadow holds, less the turn's error (see
//     Turns), is taken up if it stands out of what the noise and offsets
//     the rest cannot read could give it, and never under 1 cm. A tilt in
//     place moves nothing; a gentle stroke while the wrist turns shows at
//     the rest after it.
//   - Turns: the accelerometer's offsets turn with the sensor, and an
//     error δb in them puts (R − R0)·δb into the world acceleration from
//     the start of the motion (R0, R the attitudes then and now). The Nav
//     keeps ∫(R − R0)dt and ∫∫(R − R0)dt² over each motion. A motion that
//     turned (by 3° or more) rests on a steady force even past StillAccel,
//     without asking its speed, once StillTime + AvgTime/2 holds only
//     noise about a constant (its halves agree, its spread is the noise's)
//     that also explains the velocity at the motion's end; that constant
//     is (R1 − R0)·δb, which gives δb across the turn's axis. Its error is
//     then taken out of P, PB and the velocity over the whole motion, and
//     δb learned into the sensor-frame offsets (turns of 20° or more).
//   - Bias learning: at rest, whatever world acceleration remains is the
//     accelerometer's bias plus any error in G (the plain mean over the
//     first rest, then a running average). Its horizontal part is a tilt
//     error at rest and moves into the attitude over 4·AvgTime; the gyro
//     rate at rest is its bias. A strong acceleration held steady for
//     StillTime + AvgTime is not a hand but a stale bias (after a turn its
//     own rest comes first): the attitude goes back to the filter's and
//     the bias is learned again from scratch.
//   - First rest: the gyro quiet, the specific force steady at its running
//     average and the attitude settled (the world acceleration not
//     drifting while the filter still turns towards the true tilt) for
//     StillTime, then AvgTime of learning. Nothing is integrated before
//     it: the badge holds the origin until the filter has settled, so it
//     may be fed from power-on.
//   - Glides: a body that has looked still (quiet gyro, no acceleration,
//     steady force) for MaxGlide is at rest whatever its integrated speed;
//     this bounds the drift after a wrong velocity. What is left in its
//     acceleration over the glide built part of that velocity there, and
//     is allowed for in the distance taken back. A real glide that long is
//     stopped too, in any direction.
//   - Damping (optional): velocity decays at Damping per second while
//     moving, trading a short motion's accuracy for bounded drift in a long
//     one.
//
// Strokes without a pause have no rest to correct them: the velocity error
// accumulates. A paddle waved without a pause (10 cm strokes of 0.5 s,
// 0.02 m/s² of noise, five draws) is off by up to 4 mm after 2 s, 2 cm
// after 4 s and 11 cm after 9.5 s.
//
// Slow strokes are tracked in every direction. With an exact attitude,
// horizontal strokes of 5 cm in 2 s and faster come out within 1 %; the
// slowest, 3 cm in 2 s, at 88 % (it wakes the Nav at StillSpeed, a third
// of the way in). Through a 6-axis Mahony filter with a real sensor's bias
// and noise, 41 of 42 horizontal and 36 of 42 vertical strokes (3–30 cm,
// 0.3–2 s) end within 10 % and at rest.
//
// Tilting a badge in place, 60 cases (15–90°, over 1, 0.5 and
// 0.2 s, upright and flat, about four axes) with an MPU6050's noise
// (accelerometer 0.03 m/s², gyro 0.002 rad/s) and offsets of 0.09 m/s²,
// an uncalibrated MPU6050's 0.7 m/s² and 1.05 m/s² (past the datasheet's
// 1.04): the path and the paddle stray 0.0 mm in all 37,800 runs (30
// seeds, six ranges, gyro bias 0.005 and 0.02 rad/s) and the badge rests
// after. Strokes of 5 cm or more, and 3 cm strokes of 1 s or less,
// register (ER-067, 144 runs). Strokes made while the wrist
// wobbles (3–20 cm over 0.5–1.5 s at 0.3 and 1 rad/s) are tracked within
// 15 and 30 % and on average 1 % short; with an MPU6050's noise and offsets
// they read 72–140 % of their length (240 runs, ten seeds). A stroke right
// after a turn, before any rest, is tracked within 1 % with an exact
// attitude (3–20 cm in 0.5–2 s); with the noise, 5–20 cm read 59–153 %
// (180 runs), every one at rest after, and the badge then holds still (no
// wake in 30 s; a turn and a 10 cm stroke peak at 21.6 cm before the rest
// corrects them to 9.9 cm). Strokes that never show themselves while they
// move (3–5 cm over 1–1.5 s while turning, 3–10 cm over 1.5–2 s right
// after a turn) jump into place at the rest after them.
//
// Known failures (ER-067; the next revision's targets):
//   - 3 cm over 1.5 s: of 144 stroke runs, 5 do not register
//     (one while the wrist wobbles at 0.1 rad/s, three at 1 rad/s, one
//     right after a 45° turn) and 3
//     read the wrong way (−109 % wobbling at 0.1 rad/s; −736 % and −781 %
//     right after a 45° turn). Measured, these are mostly design
//     (the registration threshold and how a turn's offset error is
//     attributed), not the sensor: the physical part is about 23 %
//     (standard deviation) at an MPU6050's noise. What a misread rest after
//     such a stroke leaves drifts up to 20 cm over the next 10 s before it
//     rests for good.
//   - 3 cm in 2 s with no turn: one draw reads −67 % at the stroke's end,
//     −204 % a second later and −39 % at rest; the noisy horizontal
//     grid reads −302 % 1.5 s after, still gliding (an MPU6050's noise
//     leaves up to 2 cm/s, which holds rest off until MaxGlide).
//   - Slow 2 s strokes can jump back at their late rest, about 1 s after
//     the stroke (one of three draws each): 10 cm in 2 s reads 106–110 %
//     live, then 48 %; 5 cm, 95 % then 54 %.
//
// Between rests the attitude is the gyro's, so its noise random-walks the
// attitude; the filter's integral term no longer matters after the first
// rest.
//
// float32 throughout (the badge's filters are float32; per sample this is
// about a hundred operations, cheap even in software floating point).
// Update does not allocate; Nav is a 736-byte value with fixed state
// (TinyGo puts a value over 256 bytes on the heap, so New allocates it
// once).
package strapdown

import (
	"errors"

	"github.com/itohio/EasyRobot/x/math/nav/estimator"
)

// ErrConfig is returned by New for an invalid Config.
var ErrConfig = errors.New("strapdown: invalid configuration")

// StandardGravity in m/s²: estimator.StandardGravity, the same value.
const StandardGravity = estimator.StandardGravity

// offsetMax is the largest accelerometer offset assumed, m/s²: an MPU6050's
// zero-g tolerance (±50 mg on x and y, ±80 mg on z: 1.04 m/s² as a vector).
// It sets how much |f| a turn may change before the Nav takes it for a
// translation, and what offsets a rest cannot read (along the turn's axis,
// or all of them after a turn that came back to where it began) may have
// put into a motion (see update, register).
const offsetMax = 1.0

// chordTurn is how far gravity's direction in the sensor frame must move
// over a motion (|ĝ − ĝrest|, about 3°) for the motion to count as turned:
// its rest then reads what is left as the offsets' error (see update).
const chordTurn = 0.05

// Config sets the integrator. DefaultConfig suits a hand-held badge.
type Config struct {
	G          float32 // gravity removed from the world z axis, m/s² (> 0)
	StillGyro  float32 // rad/s: a faster rotation is motion (> 0)
	StillAccel float32 // m/s²: more linear acceleration than this is motion (> 0)
	StillSpeed float32 // m/s: rest needs the integrated vertical speed under this (a rotation in place has none); half of it gained during a rest ends the rest (> 0)
	StillTime  float32 // s the body must look still before velocity is zeroed (> 0)
	MaxGlide   float32 // s of looking still after which the body is at rest whatever its speed (≥ StillTime)
	AvgTime    float32 // s, time constant of the force average, of bias learning after the first rest, and the first rest's learning time (> 0)
	Damping    float32 // 1/s velocity decay while moving; 0 = none
	// ExternalAttitude takes the attitude q given to Update on every
	// sample, never carrying one on the gyro or levelling it at rest: the
	// filter that supplies q sets how fast tilt is corrected from gravity,
	// against how much a slow stroke leans it (see the package doc).
	// False: the Nav's own attitude after the first rest.
	ExternalAttitude bool
}

// DefaultConfig returns the default Config: standard gravity; still below 0.1 rad/s (6°/s), 0.2 m/s²
// of linear acceleration and 1.5 cm/s for 0.3 s, or for 2.5 s whatever the
// speed; 0.5 s averaging; no damping.
func DefaultConfig() Config {
	return Config{G: StandardGravity, StillGyro: 0.1, StillAccel: 0.2, StillSpeed: 0.015, StillTime: 0.3, MaxGlide: 2.5, AvgTime: 0.5}
}

// Nav is the badge's motion state, refreshed by every Update: position P
// (m) and velocity V (m/s) in the world frame of the attitude (z up); the
// same motion in the body (sensor) frame, PB and VB (see Update); the
// linear acceleration A (m/s², world, gravity and the learned bias
// removed, on every sample, at rest too); the specific force F (m/s², the
// sensor frame: gravity plus the body's own acceleration, as the
// accelerometer read it); the attitude Q ([w, x, y, z]: the filter's
// until the first rest, then the Nav's own, see the package doc); the
// learned world bias Bias (m/s²); and whether the body is Still (velocity
// held at zero). One Nav can feed every consumer: the path (P), the
// paddle (PB along the screen's up axis), and gravity-driven simulations
// (F).
type Nav struct {
	P, V, A, Bias [3]float32
	PB, VB        [3]float32
	F             [3]float32
	Q             [4]float32
	Still         bool

	cfg        Config
	att        [4]float32 // the Nav's attitude: the filter's until calibrated, then the gyro's, levelled at rest
	gBias      [3]float32 // gyro bias learned at rest, rad/s
	gbNew      [3]float32 // gBias at the last snapshot, and at the one before
	gbOld      [3]float32 // (as biasNew, biasOld: a slow turn's first samples are learned at rest)
	aInt       [3]float32 // the acceleration the integrator took last sample
	sb         [3]float32 // accelerometer bias in the sensor frame, learned across turns (see learnTurn)
	attRest    [4]float32 // att when the body last left rest
	rot        bool       // the motion so far is a rotation in place: nothing is integrated
	fRest      float32    // |f − sb| at rest when the motion began
	sRot       shadow     // what the rotation would have integrated, taken up if it turns out to translate
	gRest      [3]float32 // gravity's direction in the sensor frame when the motion began
	chordMax   float32    // the largest |ĝ − ĝrest| of the motion so far
	rotFor     float32    // s since the motion began
	r0         [9]float32 // the attitude when the motion began (its rest), as a rotation matrix
	m1, m2     [9]float32 // ∫(R − R0)dt and ∫∫(R − R0)dt² over the motion: an offset error δb puts (R − R0)·δb into the world acceleration
	endP       [3]float32 // a rotation's shadow P when its quiet stretch began: the motion's end
	endM2      [9]float32 // m2 then
	endT       float32    // rotFor then
	endV       [3]float32 // the velocity (a rotation's shadow's) and m1 then
	endM1      [9]float32
	noise2     float32    // variance of the world acceleration at rest, per axis (m/s²)²
	bN         float32    // samples the first rest learned the bias from (how well a young rest's bias is known)
	movingFor  float32    // s since the body last left rest
	calmFor    float32    // s quiet and calm (the body looks still, whatever its speed)
	quietSum   [3]float32 // ∫ (r − Bias) dt over the quietFor stretch
	quietLate  [3]float32 // the same over its part after half the rest's wait
	quietSq    float32    // ∫ |r − Bias|² dt over the quietFor stretch
	lateFor    float32    // s of its part after half the rest's wait
	avg        [3]float32 // low-pass of the specific force, sensor frame
	fHeld      [3]float32 // the force low-passed over AvgTime/8: a hand's tremor averaged out
	rFast      [3]float32 // low-passes of the world acceleration over AvgTime/2
	rSlow      [3]float32 // and AvgTime: they part while the attitude still turns
	primed     bool       // avg, rFast and rSlow hold a sample
	calibrated bool       // Bias has been learned over one full rest
	seeded     bool       // gBias comes from a calibration (Seed): the first rest keeps it
	stillFor   float32    // s of the first rest so far
	learned    float32    // samples averaged into Bias during the first rest
	quietFor   float32    // s moving with a quiet gyro, no acceleration and speed under StillSpeed
	glideFor   float32    // s moving with a quiet gyro, no acceleration and a steady force
	staleFor   float32    // s with a quiet gyro and a strong steady acceleration
	glideSum   [3]float32 // ∫ (r − Bias) dt over the glideFor stretch
	pStale     [3]float32 // P when that began
	biasNew    [3]float32 // Bias at the last snapshot (see atRest)
	biasOld    [3]float32 // Bias at the snapshot before
	snapFor    float32    // s of rest since the last snapshot
	restFor    float32    // s of the current rest
	sNew, sOld shadow     // motion integrated during the rest from biasNew and biasOld
}

// shadow is the motion integrated during a rest from one bias snapshot.
type shadow struct{ V, A, P [3]float32 }

// New checks c and returns a Nav at rest at the origin.
func New(c Config) (Nav, error) {
	if !(c.G > 0) || !(c.StillGyro > 0) || !(c.StillAccel > 0) || !(c.StillSpeed > 0) || !(c.StillTime > 0) ||
		!(c.MaxGlide >= c.StillTime) || !(c.AvgTime > 0) || !(c.Damping >= 0) ||
		!finite(c.G+c.StillGyro+c.StillAccel+c.StillSpeed+c.StillTime+c.MaxGlide+c.AvgTime+c.Damping) {
		return Nav{}, ErrConfig
	}
	return Nav{cfg: c}, nil
}

// Reset puts the body back at the origin, moving until it looks still, and
// forgets the average force; the learned biases and the attitude are kept
// (they belong to the sensor).
func (n *Nav) Reset() {
	n.P, n.V, n.A, n.aInt = [3]float32{}, [3]float32{}, [3]float32{}, [3]float32{}
	n.PB, n.VB = [3]float32{}, [3]float32{}
	n.Still, n.primed, n.stillFor = false, false, 0
	n.quietFor, n.glideFor, n.staleFor, n.movingFor, n.calmFor, n.glideSum = 0, 0, 0, 0, 0, [3]float32{}
	n.quietSum, n.quietLate, n.quietSq, n.lateFor, n.attRest, n.rot = [3]float32{}, [3]float32{}, 0, 0, n.att, false
	n.sNew, n.sOld, n.sRot, n.chordMax = shadow{}, shadow{}, shadow{}, 0
}

// Seed gives the Nav a calibration's gyro bias (rad/s), as a calibration at
// rest measures it over seconds (x/math/nav/calib): the first rest keeps it
// rather than learning it from its own shorter stretch, and later rests
// refine it from there as from a long rest. Call it before the first rest
// ends. (The accelerometer's noise is not seeded: the first rest's estimate
// of it is within 10 %, and seeding it changed nothing measurable.)
func (n *Nav) Seed(gyroBias [3]float32) {
	n.gBias, n.gbOld, n.gbNew = gyroBias, gyroBias, gyroBias
	n.seeded = true
}

// Update advances by dt seconds with the attitude q ([w, x, y, z], sensor
// to world, unit length), the accelerometer's specific force f (sensor
// frame, m/s²; +g up at rest) and the gyro rate w (sensor frame, rad/s).
// A sample with a non-positive or non-finite dt, or any non-finite value,
// is ignored.
//
// The body-frame motion: VB is V in the sensor frame now; PB adds up each
// sample's world displacement rotated into the sensor frame of that
// sample. A turn in place adds nothing to PB, where P rotated by the
// attitude now would swing with every tilt (a paddle that jumps when the
// badge tilts).
func (n *Nav) Update(dt float32, q [4]float32, f, w [3]float32) {
	if !(dt > 0) || !finite(dt+q[0]+q[1]+q[2]+q[3]+f[0]+f[1]+f[2]+w[0]+w[1]+w[2]) {
		return
	}
	p := n.P
	n.update(dt, q, f, w)
	qc := [4]float32{n.Q[0], -n.Q[1], -n.Q[2], -n.Q[3]}
	d := rotate(qc, [3]float32{n.P[0] - p[0], n.P[1] - p[1], n.P[2] - p[2]})
	for i := range 3 {
		n.PB[i] += d[i]
	}
	n.VB = rotate(qc, n.V)
}

// reading is what update works out about one sample before it decides
// anything: the world acceleration r (less gravity and the sensor-frame
// bias, not yet less Bias) and the measures the steps judge by.
type reading struct {
	dt      float32
	r       [3]float32
	quiet   bool // the gyro is under StillGyro
	steady  bool // the specific force is within StillAccel of its running average
	calm    bool // no linear acceleration is left after the bias
	held    bool // the force over AvgTime/8 is within StillAccel of its average
	settled bool // the world acceleration is not drifting: the attitude has settled
}

// translates reports whether the body left rest on a quiet gyro or an
// unsteady acceleration (a translation), rather than on the gyro alone (a
// rotation).
func (s *reading) translates() bool { return s.quiet || !s.calm && !s.steady }

// Fractions of AvgTime that the averages in measure run over, and the
// share of StillAccel² the world acceleration's trend may reach (1/64) before
// the attitude counts as still settling.
const (
	heldDiv      = 8
	fastDiv      = 2
	settledTrend = 1.0 / 64
)

// Tolerances of the rests, as multiples of what the noise can do.
const (
	// A gentle start shows in the shadow's speed only past 5 standard
	// deviations of the noise (the same tail for two axes): the squares,
	// vertically and horizontally (see stillHolds).
	startTailZ = 25
	startTailH = 30
	// A turned motion's quiet stretch is constant if its halves differ by
	// less than halvesVar variances of the noise, and its samples spread
	// less than spreadVar variances plus spreadTail standard deviations of a
	// variance (see quietIsConstant); quietFloorDiv sets the floor, a share
	// of StillAccel².
	halvesVar     = 16
	spreadVar     = 3
	spreadTail    = 4
	quietFloorDiv = 256
	// The speed a turned motion may end with is under endSpeeds StillSpeeds,
	// or endSigmas standard deviations of the noise integrated over it (see
	// quietExplainsEnd).
	endSpeeds = 2
	endSigmas = 4
	// avgGrowth is how many AvgTimes the bias's running average grows to
	// over a rest (see atRest); seedAvgs is how many a calibration's seed is
	// as good as.
	avgGrowth = 4
	seedAvgs  = 3
	// minRegister is the smallest translation a rotation's rest registers,
	// m (see register); registerSigmas the standard deviations of the noise
	// it must stand out of.
	minRegister    = 0.01
	registerSigmas = 4
)

// update is one valid sample of world-frame motion. Each step below decides
// one thing about it; the order is the order of the decisions.
func (n *Nav) update(dt float32, q [4]float32, f, w [3]float32) {
	c := &n.cfg
	s := reading{dt: dt}
	n.observe(&s, q, f, w)
	n.measure(&s, f, w)
	if !n.calibrated {
		n.firstRest(&s, w)
		return
	}
	if n.staleBias(&s) {
		return
	}
	if n.Still {
		if n.stillHolds(&s) {
			n.atRest(s.r, w, dt)
			return
		}
		n.leaveRest(&s)
	}
	n.watchRotation(&s, f)
	n.integrate(&s)
	n.accumulateTurn(dt)
	turned, need := n.trackQuiet(&s)
	n.trackCalm(&s)
	if turned && n.quietFor >= need {
		n.checkTurnedQuiet(dt)
	}
	// (a glide's rest waits while a turned motion's quiet stretch is under
	// way: the stroke after a turn ends, its stretch starts, and the glide
	// that counted through the stroke would take a rest that reads nothing)
	if n.quietFor >= need || n.glideFor >= c.MaxGlide && !(turned && n.quietFor > 0) {
		n.zupt(turned, need, dt)
	}
}

// observe takes the attitude and the world acceleration of the sample into the
// Nav and into s (the world acceleration r). The attitude is the filter's
// until the bias is learned; then the gyro's (less its bias), levelled to
// gravity only at rest (see atRest). The filter leans its attitude into any
// acceleration it sees (a slow stroke reads as tilt and cancels itself) and
// lags a turn; the gyro does neither.
func (n *Nav) observe(s *reading, q [4]float32, f, w [3]float32) {
	c := &n.cfg
	if n.calibrated && !c.ExternalAttitude {
		n.att = turn(n.att, [3]float32{w[0] - n.gBias[0], w[1] - n.gBias[1], w[2] - n.gBias[2]}, s.dt)
	} else {
		n.att = q
	}
	// world acceleration: rotate f, less the sensor-frame bias, by the
	// attitude, remove gravity
	r := rotate(n.att, [3]float32{f[0] - n.sb[0], f[1] - n.sb[1], f[2] - n.sb[2]})
	r[2] -= c.G
	n.F, n.Q = f, n.att
	// at rest the running bias is taking in the first samples of a motion
	// not seen yet; the older snapshot has none of them (the first rest
	// has no snapshot: A follows its mean, below)
	b := &n.Bias
	if n.Still {
		b = &n.biasOld
	}
	for i := range 3 {
		n.A[i] = r[i] - b[i]
	}
	s.r = r
}
