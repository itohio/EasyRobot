package noise

// What the click-like effects share: a Poisson countdown, a Weibull severity,
// the stereo spread, and the record of recent events the screen draws.

const recentEvents = 8

// events holds an effect's timing and its recent events. All of it is integer.
type events struct {
	rng      Rand
	until    int32  // samples to the next event
	meanQ    uint32 // mean gap in samples
	care     int    // Weibull table row
	scale    int32  // Weibull scale, Q15 (a share of full scale)
	width    int32  // stereo width, Q15
	pos      uint64 // frames run, muted ones included
	last     uint64
	count    uint32
	recorded uint64
	recent   [recentEvents]uint16 // severities, Q15

	// clustering (cluster.go)
	cluster   int                   // the Cluster step, 0 (plain Poisson) to ClusterMax
	clWin     int32                 // the window the children spread over, in samples
	nkids     int32                 // children of the cluster in progress
	kid       int32                 // the next child to schedule
	kidOff    [clusterMaxKids]int32 // their offsets from the parent, samples, sorted
	prevOff   int32                 // the offset of the last scheduled child
	parentGap int32                 // the gap from this parent to the next one
	inKid     bool                  // the event running now is a child
	maxKids   uint16                // the most children a parent has had and the highest clusterOff row read: health counters
	maxRow    uint16
}

// MaxCluster returns the most children any parent has had (the limit is clusterMaxKids) and the highest clusterOff row read (the
// limit is clusterMaxKids * clusterRows): an index at or over its limit would be an out-of-range read.
func (e *events) MaxCluster() (kids, row uint16) { return e.maxKids, e.maxRow }

func (e *events) init(seed uint32) {
	e.rng = NewRand(seed)
	e.care = 15
	e.until = 1
}

// setRate sets the mean events per second at sampleRate Hz and draws the first
// gap again (a rate change takes effect now, not after the old gap).
func (e *events) setRate(perSecond, sampleRate float64) {
	if perSecond < 0.01 {
		perSecond = 0.01
	}
	e.meanQ = uint32(min(sampleRate/perSecond, maxMeanQ))
	e.until = e.gap()
}

// setCare picks the Weibull table row for care (shape) 0.5 to 5.
func (e *events) setCare(care float64) {
	c := int((care-0.5)/0.1 + 0.5)
	e.care = min(max(c, 0), careSteps-1)
}

// setScale sets the Weibull scale as a share of full scale.
func (e *events) setScale(scale float64) {
	e.scale = int32(min(max(scale, 0), 1) * Q15One)
}

// setWidth sets the stereo width 0 (mono) to 1.
func (e *events) setWidth(w float64) {
	e.width = int32(min(max(w, 0), 1) * Q15One)
}

// gap is the next Poisson gap: the mean times an exponential from the table.
func (e *events) gap() int32 {
	g := (uint64(e.meanQ) * uint64(expTab[e.rng.Next()>>24])) >> 10 // worst case 2^26 x 6388 = 4.3e11: 64 bits
	return int32(min(max(g, 1), 1<<30))
}

// severity draws a Weibull severity, Q15, 0 to 32767.
func (e *events) severity() int32 {
	t := int32(weibullTab[e.care][e.rng.Next()>>26])
	return min(e.scale*t>>10, 32767)
}

// spread draws the stereo offsets of one event with severity g: the left and
// right gains (each within 25 % of g at full width) and which channel waits,
// by up to 3 samples at full width.
func (e *events) spread(g int32) (gl, gr, waitL, waitR int32) {
	r := int32(e.rng.Next()>>16) - 32768
	dev := ((r * e.width) >> 15) >> 2 // up to +-8192
	gl = g * (32768 + dev) >> 15
	gr = g * (32768 - dev) >> 15
	d := (int32(e.rng.Next()>>30) * e.width) >> 15
	if e.rng.Next()&1 == 0 {
		return gl, gr, 0, d
	}
	return gl, gr, d, 0
}

// note records an event of severity g at the current frame.
func (e *events) note(g int32) {
	e.count++
	e.last = e.pos
	e.recent[e.recorded%recentEvents] = uint16(g)
	e.recorded++
}

// Events returns how many events have started.
func (e *events) Events() uint32 { return e.count }

// Position returns how many frames the effect has been run for, muted ones
// included: the clock of LastEvent.
func (e *events) Position() uint64 { return e.pos }

// LastEvent returns the frame at which the latest event started; ok is false
// until one has.
func (e *events) LastEvent() (frame uint64, ok bool) { return e.last, e.count > 0 }

// Recent copies the severities of the latest events into dst as shares of full
// scale, oldest first, and returns how many. For the screen, not the audio path.
func (e *events) Recent(dst []float32) int {
	n := min(e.recorded, recentEvents, uint64(len(dst)))
	first := e.recorded - n
	for k := range int(n) {
		dst[k] = float32(e.recent[(first+uint64(k))%recentEvents]) / Q15One
	}
	return int(n)
}
