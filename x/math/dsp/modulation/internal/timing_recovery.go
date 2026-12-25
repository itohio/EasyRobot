package internal

import (
	"io"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/buffer"
)

var _ Processor = (*TimingRecovery)(nil)

// TimingRecovery implements Gardner timing recovery: it puts out one sample per symbol, taken at the instants where the stream is at its peaks.
//
// The stream has to carry at least 2 samples per symbol; the samples between the input samples are linearly interpolated, so 4 or more per symbol keep the
// interpolation error of a band-limited pulse small (under 7% of the peak at 4). Per symbol the detector takes three samples, the one it puts out (the
// strobe), the one a symbol before it, and the one half a symbol before the strobe, and computes the Gardner error
//
//	e = Re[(y(k) - y(k-1)) * conj(y(k-1/2))] / ((|y(k)|^2 + |y(k-1)|^2) / 2)
//
// (Gardner 1986; Rice, Digital Communications, 8.4), normalised by the mean power of the two strobes so that the loop gain does not depend on the signal
// level. e > 0 means the strobe is LATE, e < 0 early, and e = 0 on the peak. The loop is second order: the integrator keeps the clock offset (in fractions
// of a symbol per symbol), and the strobe advances by samplesPerSymbol*(1 - kp*e - integrator) samples.
type TimingRecovery struct {
	samplesPerSymbol float32 // Nominal samples per symbol
	symbolRate       float32 // Symbol rate in Hz
	sampleRate       float32 // Sample rate in Hz

	// Loop parameters
	kp           float32 // Proportional gain
	ki           float32 // Integral gain
	dampingRatio float32

	// Timing state
	pos         float32   // Position of the next strobe in buffered, in samples
	timingFreq  float32   // Clock offset estimate: fractions of a symbol per symbol
	timingError float32   // Last computed timing error
	prev        complex64 // The previous strobe
	havePrev    bool      // prev holds a strobe

	// Input samples not yet consumed, from the oldest one the next strobe or its half-symbol sample may still need
	buffered      []complex64
	bufferedCount int
	batchSize     int // Batch size for reading from src
	skip          int // Input samples still to be discarded when they arrive: the strobe is already past them
}

// NewTimingRecovery creates a new Gardner timing recovery processor.
// symbolRate: symbol rate in Hz
// sampleRate: sample rate in Hz (at least twice the symbol rate)
// loopBandwidth: natural frequency of the loop in Hz (typical: 0.001 to 0.01 * symbolRate); the loop updates once per symbol, omegaN = 2π*loopBandwidth/symbolRate
// dampingRatio: damping ratio (typical: 0.707)
func NewTimingRecovery(symbolRate, sampleRate, loopBandwidth, dampingRatio float32) TimingRecovery {
	return NewTimingRecoveryWithBatchSize(symbolRate, sampleRate, loopBandwidth, dampingRatio, 16)
}

// NewTimingRecoveryWithBatchSize creates a new Gardner timing recovery processor with custom batch size.
func NewTimingRecoveryWithBatchSize(symbolRate, sampleRate, loopBandwidth, dampingRatio float32, batchSize int) TimingRecovery {
	if dampingRatio <= 0 {
		dampingRatio = 0.707
	}
	if loopBandwidth <= 0 {
		loopBandwidth = symbolRate * 0.001
	}
	if batchSize <= 0 {
		batchSize = 16
	}

	samplesPerSymbol := sampleRate / symbolRate

	// Calculate gains
	omegaN := 2 * math32.Pi * loopBandwidth / symbolRate
	kp := 2 * dampingRatio * omegaN
	ki := omegaN * omegaN

	t := TimingRecovery{
		samplesPerSymbol: samplesPerSymbol,
		symbolRate:       symbolRate,
		sampleRate:       sampleRate,
		kp:               kp,
		ki:               ki,
		dampingRatio:     dampingRatio,
		buffered:         make([]complex64, int(samplesPerSymbol)*4+10), // Extra buffer for interpolation
		batchSize:        batchSize,
	}
	t.pos = t.firstStrobe()
	return t
}

// firstStrobe is where the first strobe goes: a symbol in, so that its half-symbol sample and the strobe before it are in the stream.
func (t *TimingRecovery) firstStrobe() float32 { return t.samplesPerSymbol }

// Process implements Processor.
// Resamples the stream to one sample per symbol, at the instants the Gardner detector finds. The samples come from src; with no src they come from dst
// (which then is a Reader too), as many as it held when Process was called. Outputs are written to dst while it has room.
func (t *TimingRecovery) Process(dst buffer.Writer[complex64], src buffer.Reader[complex64]) int {
	if dst == nil {
		return t.estimate(src)
	}

	reader := src
	remaining := -1 // no limit when reading from a source
	if reader == nil {
		dstReader, ok := dst.(buffer.Reader[complex64])
		if !ok {
			return 0
		}
		reader = dstReader
		remaining = dst.Len()
	}

	total := 0
	readBuf := make([]complex64, t.batchSize)
	var out [1]complex64
	for remaining != 0 {
		want := len(readBuf)
		if remaining >= 0 && remaining < want {
			want = remaining
		}
		n, err := reader.Read(readBuf[:want])
		if n > 0 {
			t.append(readBuf[:n])
			if remaining >= 0 {
				remaining -= n
			}
		}
		for dst.Len() < dst.Cap() && t.ready() {
			out[0] = t.nextSymbol()
			written, _ := dst.Write(out[:])
			total += written
		}
		if n == 0 || (err != nil && err != io.EOF) {
			break
		}
	}
	return total
}

// append adds input samples to the buffer.
func (t *TimingRecovery) append(x []complex64) {
	if t.skip > 0 {
		n := min(t.skip, len(x))
		t.skip -= n
		x = x[n:]
	}
	if t.bufferedCount+len(x) > len(t.buffered) {
		grown := make([]complex64, (t.bufferedCount+len(x))*2)
		copy(grown, t.buffered[:t.bufferedCount])
		t.buffered = grown
	}
	copy(t.buffered[t.bufferedCount:], x)
	t.bufferedCount += len(x)
}

// ready reports whether the buffer holds the samples the next strobe interpolates between.
func (t *TimingRecovery) ready() bool {
	return int(t.pos)+1 < t.bufferedCount
}

// nextSymbol puts out the sample at the strobe, runs the detector and the loop, and moves the strobe on by one (corrected) symbol period.
func (t *TimingRecovery) nextSymbol() complex64 {
	cur := t.interpolate(t.pos)
	if t.havePrev {
		mid := t.interpolate(t.pos - t.samplesPerSymbol/2)
		e := gardnerError(t.prev, mid, cur)
		if !math32.IsNaN(e) { // a NaN sample is no timing information: it must not poison the loop for every symbol after it
			t.timingError = e
			t.timingFreq = clampFloat(t.timingFreq+t.ki*e, -maxClockOffset, maxClockOffset)
			t.pos += t.samplesPerSymbol * (1 - clampFloat(t.kp*e+t.timingFreq, -maxClockOffset, maxClockOffset))
		} else {
			t.pos += t.samplesPerSymbol * (1 - t.timingFreq)
		}
	} else {
		t.pos += t.samplesPerSymbol
	}
	t.prev, t.havePrev = cur, true

	// Drop what no later strobe needs: the half-symbol sample of the next strobe is half a symbol (and one sample of interpolation) behind it
	if drop := int(t.pos-t.samplesPerSymbol/2) - 1; drop > 0 {
		have := min(drop, t.bufferedCount)
		copy(t.buffered, t.buffered[have:t.bufferedCount])
		t.bufferedCount -= have
		t.skip = drop - have // samples the strobe has already passed that have not arrived yet
		t.pos -= float32(drop)
	}
	return cur
}

// maxClockOffset bounds the clock offset the loop estimates and the correction of one symbol period, in fractions of a symbol: a loop with a bandwidth far
// above the typical one would otherwise throw the strobe back, or forward, by whole symbols.
const maxClockOffset = 0.25

func clampFloat(x, lo, hi float32) float32 {
	if x < lo {
		return lo
	}
	if x > hi {
		return hi
	}
	return x
}

// gardnerError is the Gardner timing error of the previous strobe, the sample half a symbol before the current one, and the current strobe, normalised by
// the mean power of the two strobes. It is positive when the strobes are late.
func gardnerError(prev, mid, cur complex64) float32 {
	i2, q2 := real(prev), imag(prev)
	i1, q1 := real(mid), imag(mid)
	i0, q0 := real(cur), imag(cur)
	power := (i0*i0 + q0*q0 + i2*i2 + q2*q2) / 2
	if power == 0 {
		return 0
	}
	return ((i0-i2)*i1 + (q0-q2)*q1) / power
}

// interpolate linearly interpolates the buffer at position p, which is clamped to the buffer.
func (t *TimingRecovery) interpolate(p float32) complex64 {
	if p < 0 {
		p = 0
	}
	idx := int(p)
	if idx+1 >= t.bufferedCount {
		idx = t.bufferedCount - 2
	}
	if idx < 0 {
		return t.buffered[0]
	}
	mu := p - float32(idx)
	s0, s1 := t.buffered[idx], t.buffered[idx+1]
	return complex(real(s0)*(1-mu)+real(s1)*mu, imag(s0)*(1-mu)+imag(s1)*mu)
}

func (t *TimingRecovery) estimate(src buffer.Reader[complex64]) int {
	if src == nil {
		return 0
	}
	// Timing recovery outputs approximately one sample per symbol period
	samples := src.Len() + t.bufferedCount
	return int(float32(samples) / t.samplesPerSymbol)
}

// Reset clears the internal state.
func (t *TimingRecovery) Reset() {
	t.bufferedCount = 0
	t.pos = t.firstStrobe()
	t.timingFreq = 0
	t.timingError = 0
	t.skip = 0
	t.prev, t.havePrev = 0, false
}

// TimingPhase returns where the next strobe falls within a symbol period, [0, 1).
func (t *TimingRecovery) TimingPhase() float32 {
	return t.pos/t.samplesPerSymbol - math32.Floor(t.pos/t.samplesPerSymbol)
}

// TimingError returns the last computed timing error: positive when the strobes were late, negative when early.
func (t *TimingRecovery) TimingError() float32 {
	return t.timingError
}

// SetLoopBandwidth updates the loop bandwidth and recalculates gains.
func (t *TimingRecovery) SetLoopBandwidth(loopBandwidth, dampingRatio float32) {
	if dampingRatio <= 0 {
		dampingRatio = 0.707
	}
	if loopBandwidth <= 0 {
		loopBandwidth = t.symbolRate * 0.001
	}

	omegaN := 2 * math32.Pi * loopBandwidth / t.symbolRate
	t.kp = 2 * dampingRatio * omegaN
	t.ki = omegaN * omegaN
	t.dampingRatio = dampingRatio
}
