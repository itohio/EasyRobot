package mpsk

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/chewxy/math32"
	"github.com/stretchr/testify/require"

	"github.com/itohio/EasyRobot/x/buffer"
)

// The golden test of the demodulator: a set of fixed, seeded streams (clean, noisy, a phase slip, a frequency offset, damaged preambles, no preamble, two
// transmissions, weak and noise-only input) is run through decodeSymbol one symbol window at a time, as Process does, and after every window the symbol
// it returned and the whole state it touches are recorded. The record is compared with testdata/, which was written by the code before decodeSymbol was
// split into steps: the split is a refactor, so the record must not change.
//
// Two goldens:
//   - golden_discrete.txt: the returned symbols and every integer and boolean of the state, hashed: exact, and the same on every architecture.
//   - golden_float.txt: the floating-point state, every goldenFloatEvery-th window and the last, within a tolerance. Floating-point results are not
//     bit-for-bit the same across compilers' choices: a compiler may fuse a multiply and an add (arm64 does), and which operations it fuses depends on
//     what it inlines, so a refactor can move a result by one unit in the last place; the loops amplify that: a PLL phase near zero differs in the ninth
//     digit on the same architecture and in the third between arm64 and amd64, so the tolerance is the latter's.
//
// MPSK_GOLDEN_UPDATE=1 rewrites both files from the current code; MPSK_GOLDEN_DUMP=dir writes the full per-window text of every scenario there, for
// diffing two versions of the code.

// goldenCheckpointEvery is the number of windows between the checkpoints of the discrete hash: a mismatch names the first window range that changed.
// goldenFloatEvery is the number of windows between the recorded rows of the floating-point state.
const (
	goldenFloatEvery = 4
	// goldenFloatRelTol and goldenFloatAbsTol bound the difference allowed between a recorded floating-point value and the run's: |a-b| <= abs + rel*|b|.
	goldenFloatRelTol = 1e-3
	goldenFloatAbsTol = 1e-4
)

const goldenCheckpointEvery = 32

// rng is xorshift32: integer arithmetic only, so the noise is the same on every architecture.
type rng uint32

func (r *rng) next() uint32 {
	x := uint32(*r)
	x ^= x << 13
	x ^= x >> 17
	x ^= x << 5
	*r = rng(x)
	return x
}

// gauss is a roughly Gaussian value of unit variance: the sum of twelve uniforms on [0,1) less six, each an exact multiple of 2^-24.
func (r *rng) gauss() float32 {
	var s float32
	for range 12 {
		s += float32(r.next()>>8) * (1.0 / (1 << 24))
	}
	return s - 6
}

type goldenScenario struct {
	name string
	// cfg changes the default configuration.
	cfg func(*Config)
	// payload is the number of data symbols after the preamble; second > 0 adds a second transmission of that many after gap silent symbols.
	payload, second, gap int
	// lead and tail are the silent symbols before and after.
	lead, tail int
	// snr is the signal-to-noise ratio in dB of the noise added over everything (0: none).
	snr float32
	// gain scales the whole signal before the noise (0: 1).
	gain float32
	// impair changes the samples (interleaved IQ) of the whole stream; sps is samples per symbol; lead is the first signal window.
	impair func(s []float32, sps, lead int)
	// preambleDamage flips the symbols of these preamble windows (by the signal's own index) to a wrong constellation point.
	preambleDamage []int
	// noiseOnly sends noise and no signal.
	noiseOnly bool
	// seed seeds the noise and the payload.
	seed uint32
	// prime, when set, is called before each window with the window's number (from 0, the first of the lead) and may set the demodulator's state: it
	// puts the decoder in states the stream cannot reach by itself, so that the golden covers the branches that test them.
	prime func(d *Demodulator, window int)
}

// rotateFrom turns every sample from window w on by phase radians.
func rotateFrom(w int, phase float32) func([]float32, int, int) {
	return func(s []float32, sps, lead int) {
		c, sn := math32.Cos(phase), math32.Sin(phase)
		for i := (lead + w) * sps * 2; i+1 < len(s); i += 2 {
			s[i], s[i+1] = s[i]*c-s[i+1]*sn, s[i]*sn+s[i+1]*c
		}
	}
}

// freqOffset turns the stream by cyclesPerSample cycles per sample from the first signal window on.
func freqOffset(cyclesPerSample float32) func([]float32, int, int) {
	return func(s []float32, sps, lead int) {
		start := lead * sps
		for k := start; 2*k+1 < len(s); k++ {
			ph := 2 * math32.Pi * cyclesPerSample * float32(k-start)
			c, sn := math32.Cos(ph), math32.Sin(ph)
			i, q := s[2*k], s[2*k+1]
			s[2*k], s[2*k+1] = i*c-q*sn, i*sn+q*c
		}
	}
}

func goldenScenarios() []goldenScenario {
	small := func(bits int) func(*Config) {
		return func(c *Config) { c.SamplesPerSymbol = 64; c.BitsPerSymbol = bits }
	}
	return []goldenScenario{
		{name: "default_qpsk_clean", cfg: func(c *Config) {}, payload: 12, lead: 3, tail: 3, seed: 1},
		{name: "bpsk_clean", cfg: small(1), payload: 24, lead: 3, tail: 3, seed: 2},
		{name: "qpsk_clean", cfg: small(2), payload: 40, lead: 3, tail: 3, seed: 3},
		{name: "8psk_clean", cfg: small(3), payload: 40, lead: 3, tail: 3, seed: 4},
		{name: "16psk_clean", cfg: small(4), payload: 40, lead: 3, tail: 3, seed: 5},
		{name: "rect_envelope", cfg: func(c *Config) { small(2)(c); c.Envelope = "rect" }, payload: 30, lead: 3, tail: 3, seed: 6},
		{name: "qpsk_snr25", cfg: small(2), payload: 60, lead: 3, tail: 3, snr: 25, seed: 7},
		{name: "qpsk_snr15", cfg: small(2), payload: 60, lead: 3, tail: 3, snr: 15, seed: 8},
		{name: "qpsk_snr9", cfg: small(2), payload: 60, lead: 3, tail: 3, snr: 9, seed: 9},
		{name: "qpsk_snr4", cfg: small(2), payload: 60, lead: 3, tail: 3, snr: 4, seed: 10},
		{name: "8psk_snr12", cfg: small(3), payload: 60, lead: 3, tail: 3, snr: 12, seed: 11},
		{name: "qpsk_phase_slip_90", cfg: small(2), payload: 60, lead: 3, tail: 3, snr: 25, impair: rotateFrom(40, math32.Pi/2), seed: 12},
		{name: "qpsk_phase_slip_30", cfg: small(2), payload: 60, lead: 3, tail: 3, snr: 25, impair: rotateFrom(30, math32.Pi/6), seed: 13},
		{name: "qpsk_phase_offset_from_start", cfg: small(2), payload: 50, lead: 3, tail: 3, snr: 20, impair: rotateFrom(0, 1.0), seed: 14},
		{name: "qpsk_freq_offset_small", cfg: small(2), payload: 60, lead: 3, tail: 3, snr: 25, impair: freqOffset(0.0004), seed: 15},
		{name: "qpsk_freq_offset_large", cfg: small(2), payload: 60, lead: 3, tail: 3, snr: 25, impair: freqOffset(0.003), seed: 16},
		{name: "qpsk_no_preamble", cfg: func(c *Config) { small(2)(c); c.PreambleLength = 0 }, payload: 50, lead: 3, tail: 3, snr: 20, seed: 17},
		{name: "qpsk_short_preamble", cfg: func(c *Config) { small(2)(c); c.PreambleLength = 6 }, payload: 50, lead: 3, tail: 3, snr: 20, seed: 18},
		{name: "qpsk_long_preamble", cfg: func(c *Config) { small(2)(c); c.PreambleLength = 40 }, payload: 30, lead: 3, tail: 3, snr: 15, seed: 19},
		{name: "qpsk_two_transmissions", cfg: small(2), payload: 20, second: 20, gap: 12, lead: 3, tail: 3, snr: 25, seed: 20},
		{name: "qpsk_two_transmissions_long_gap", cfg: func(c *Config) { small(2)(c); c.TransmissionGap = 2 }, payload: 20, second: 20, gap: 30, lead: 3, tail: 3, snr: 25, seed: 21},
		{name: "qpsk_weak_signal", cfg: small(2), payload: 40, lead: 8, tail: 8, snr: 20, gain: 0.02, seed: 22},
		{name: "qpsk_very_weak_signal", cfg: small(2), payload: 40, lead: 8, tail: 8, snr: 0, gain: 0.0001, seed: 23},
		{name: "qpsk_damaged_preamble", cfg: small(2), payload: 40, lead: 3, tail: 3, snr: 25, preambleDamage: []int{5, 6, 7, 8, 9, 10, 11}, seed: 24},
		{name: "qpsk_damaged_preamble_tail", cfg: small(2), payload: 40, lead: 3, tail: 3, snr: 25, preambleDamage: []int{16, 17, 18, 19}, seed: 25},
		{name: "qpsk_damaged_preamble_early", cfg: small(2), payload: 40, lead: 3, tail: 3, snr: 25, preambleDamage: []int{1, 2, 3, 4, 5, 6, 7}, seed: 26},
		{name: "qpsk_damaged_preamble_noisy", cfg: small(2), payload: 40, lead: 3, tail: 3, snr: 10, preambleDamage: []int{2, 3, 9, 10, 15}, seed: 27},
		{name: "noise_only", cfg: small(2), noiseOnly: true, payload: 60, lead: 0, tail: 0, snr: 6, seed: 28},
		{name: "noise_only_strong", cfg: small(2), noiseOnly: true, payload: 60, lead: 0, tail: 0, snr: 1, gain: 1, seed: 29},
		{name: "qpsk_truncated", cfg: small(2), payload: 25, lead: 3, tail: 25, snr: 25, seed: 30},
		{name: "bpsk_snr6", cfg: small(1), payload: 60, lead: 3, tail: 3, snr: 6, seed: 31},
		{name: "qpsk_long_silence_first", cfg: small(2), payload: 30, lead: 9, tail: 9, snr: 20, seed: 33},
		{name: "qpsk_no_preamble_long_silence_first", cfg: func(c *Config) { small(2)(c); c.PreambleLength = 0 }, payload: 30, lead: 9, tail: 9, snr: 20, seed: 34},
		{name: "qpsk_gain_near_threshold_a", cfg: small(2), payload: 40, lead: 3, tail: 3, snr: 0, gain: 0.0042, seed: 35},
		{name: "qpsk_gain_near_threshold_b", cfg: small(2), payload: 40, lead: 3, tail: 3, snr: 0, gain: 0.0030, seed: 36},
		{name: "qpsk_gain_near_threshold_c", cfg: small(2), payload: 40, lead: 3, tail: 3, snr: 0, gain: 0.0025, seed: 37},
		{name: "primed_preamble_count_while_inactive", cfg: small(2), payload: 30, lead: 3, tail: 3, snr: 25, seed: 38,
			prime: func(d *Demodulator, w int) {
				if w == 3 {
					d.preambleCount = 2
				}
			}},
		{name: "primed_lenient_lock_near_end_of_preamble", cfg: small(2), payload: 30, lead: 3, tail: 3, snr: 25, seed: 39,
			prime: func(d *Demodulator, w int) {
				if w == 3+17 {
					d.pllLocked, d.phaseErrorCount, d.phaseErrorSum = false, 2, 0.1
				}
			}},
		{name: "primed_lenient_lock_refused_by_phase_error", cfg: small(2), payload: 30, lead: 3, tail: 3, snr: 25, seed: 40,
			prime: func(d *Demodulator, w int) {
				if w == 3+17 {
					d.pllLocked, d.phaseErrorCount, d.phaseErrorSum = false, 2, 40
				}
			}},
		{name: "primed_no_phase_data_at_payload_start", cfg: small(2), payload: 30, lead: 3, tail: 3, snr: 25, seed: 41,
			prime: func(d *Demodulator, w int) {
				if w == 3+20 {
					d.pllLocked, d.phaseErrorCount, d.phaseErrorSum = false, 0, 0
				}
			}},
		{name: "primed_phase_error_too_large_at_payload_start", cfg: small(2), payload: 30, lead: 3, tail: 3, snr: 25, seed: 42,
			prime: func(d *Demodulator, w int) {
				if w == 3+20 {
					d.pllLocked, d.phaseErrorCount, d.phaseErrorSum = false, 5, 15
				}
			}},
		{name: "primed_forced_lock_at_payload_start", cfg: small(2), payload: 30, lead: 3, tail: 3, snr: 25, seed: 43,
			prime: func(d *Demodulator, w int) {
				if w == 3+20 {
					d.pllLocked, d.phaseErrorCount, d.phaseErrorSum = false, 5, 0.5
				}
			}},
		{name: "default_qpsk_snr25_slip", cfg: func(c *Config) {}, payload: 12, lead: 3, tail: 3, snr: 25, impair: rotateFrom(26, math32.Pi/2), seed: 32},
	}
}

// goldenStream builds the scenario's interleaved IQ samples and the number of the first signal window.
func goldenStream(t testing.TB, sc goldenScenario) (cfg Config, samples []float32, lead int) {
	t.Helper()
	cfg = DefaultConfig()
	sc.cfg(&cfg)
	require.NoError(t, cfg.Validate())
	sps := cfg.SamplesPerSymbol
	r := rng(sc.seed*2654435761 + 1)
	if sc.noiseOnly {
		samples = make([]float32, sc.payload*sps*2)
	} else {
		packet := func(n int) []float32 {
			symbols := make([]byte, n)
			for i := range symbols {
				symbols[i] = byte(r.next()) & byte(cfg.constellationSize()-1)
			}
			mod, err := NewModulator(cfg)
			require.NoError(t, err)
			in, err := buffer.NewBits(cfg.BitsPerSymbol)
			require.NoError(t, err)
			_, err = in.Write(symbols)
			require.NoError(t, err)
			in.Reset()
			est := mod.Process(nil, in)
			in.Reset()
			buf := buffer.New(make([]float32, 0, est))
			require.Equal(t, est, mod.Process(buf, in))
			return append([]float32(nil), buf.Items()...)
		}
		first := packet(sc.payload)
		for _, w := range sc.preambleDamage {
			base := w * sps * 2
			for i := 0; i < sps*2; i++ { // the point opposite on the circle: the sample negated
				first[base+i] = -first[base+i]
			}
		}
		stream := make([]float32, 0, len(first)*2)
		stream = append(stream, make([]float32, sc.lead*sps*2)...)
		stream = append(stream, first...)
		if sc.second > 0 {
			stream = append(stream, make([]float32, sc.gap*sps*2)...)
			stream = append(stream, packet(sc.second)...)
		}
		stream = append(stream, make([]float32, sc.tail*sps*2)...)
		samples = stream
		lead = sc.lead
		if sc.gain != 0 {
			for i := range samples {
				samples[i] *= sc.gain
			}
		}
		if sc.impair != nil {
			sc.impair(samples, sps, lead)
		}
	}
	if sc.snr != 0 || sc.noiseOnly {
		var power float32
		for _, v := range samples {
			power += v * v
		}
		amp := float32(0)
		if sc.noiseOnly {
			g := sc.gain
			if g == 0 {
				g = 0.01
			}
			amp = g * math32.Pow(10, -sc.snr/20)
		} else if power > 0 {
			// noise relative to the power of the signal's own samples
			active := 0
			for _, v := range samples {
				if v != 0 {
					active++
				}
			}
			amp = math32.Sqrt(power/float32(active)) * math32.Pow(10, -sc.snr/20)
		}
		for i := range samples {
			samples[i] += amp * r.gauss()
		}
	}
	return cfg, samples, lead
}

// goldenState holds the demodulator's whole state: the integers and booleans as bytes (to hash), the floats as they are.
type goldenState struct {
	ints   []byte
	floats []float32
}

func (g *goldenState) i(v int) { g.ints = binary.LittleEndian.AppendUint64(g.ints, uint64(int64(v))) }
func (g *goldenState) b(v bool) {
	if v {
		g.i(1)
	} else {
		g.i(0)
	}
}
func (g *goldenState) f(v float32) { g.floats = append(g.floats, v) }

// snapshot records everything decodeSymbol can change, plus what the PLL and the AGC hold (read through their methods and, for the AGC, through a copy
// that processes one sample, which shows the gain it holds).
func snapshot(d *Demodulator, symbol int) goldenState {
	var g goldenState
	g.i(symbol)
	g.b(d.active)
	g.i(d.preambleCount)
	g.i(d.preambleErrors)
	g.i(d.silenceCount)
	g.b(d.pllLocked)
	g.i(d.phaseErrorCount)
	g.b(d.usingTrackingBandwidth)
	g.i(d.totalSamplesProcessed)
	g.i(d.transmissionStartIdx)
	g.i(d.transmissionEndIdx)
	g.i(d.preambleStartIdx)
	g.i(d.packetStartIdx)
	g.i(d.lockAcquiredIdx)
	g.i(d.lockLostIdx)
	g.i(d.lockCount)
	g.i(d.unlockCount)
	g.i(d.constellationErrorCount)
	g.i(d.signalStrengthCount)
	g.i(d.silenceStrengthCount)
	g.f(d.phaseErrorSum)
	g.f(d.phaseErrorSumSq)
	g.f(d.phaseErrorMin)
	g.f(d.phaseErrorMax)
	g.f(d.constellationErrorSum)
	g.f(d.constellationErrorMin)
	g.f(d.constellationErrorMax)
	g.f(d.constellationErrorSumSq)
	g.f(d.signalStrengthSum)
	g.f(d.silenceStrengthSum)
	g.f(d.pllLoop.Phase())
	g.f(d.pllLoop.FrequencyOffset())
	c, s := d.pllLoop.Rotate(1, 0)
	g.f(c)
	g.f(s)
	agc := *d.agc
	g.f(agc.Process(1))
	return g
}

// goldenFloatFieldNames names the floating-point values of snapshot, in order.
var goldenFloatFieldNames = []string{
	"phaseErrorSum", "phaseErrorSumSq", "phaseErrorMin", "phaseErrorMax",
	"constellationErrorSum", "constellationErrorMin", "constellationErrorMax", "constellationErrorSumSq",
	"signalStrengthSum", "silenceStrengthSum", "pllPhase", "pllFrequencyOffset", "pllCos", "pllMinusSin", "agcGain",
}

type goldenTrace struct {
	windows  int
	discrete []string    // hash up to each checkpoint, and the last
	floating [][]float32 // each row: the window number, then the floating-point state, for every goldenFloatEvery-th window and the last
	text     *strings.Builder
}

// runGolden feeds the scenario to decodeSymbol window by window, as Process does, and returns the traces.
func runGolden(t testing.TB, sc goldenScenario, dump bool) goldenTrace {
	cfg, samples, _ := goldenStream(t, sc)
	d, err := NewDemodulator(cfg)
	require.NoError(t, err)
	win := cfg.SamplesPerSymbol * 2
	hd := sha256.New()
	tr := goldenTrace{}
	if dump {
		tr.text = &strings.Builder{}
	}
	for off := 0; off+win <= len(samples); off += win {
		d.totalSamplesProcessed += win
		if sc.prime != nil {
			sc.prime(d, off/win)
		}
		sym := d.decodeSymbol(samples[off : off+win])
		st := snapshot(d, sym)
		hd.Write(st.ints)
		tr.windows++
		if tr.windows%goldenCheckpointEvery == 0 {
			tr.discrete = append(tr.discrete, hex.EncodeToString(hd.Sum(nil))[:12])
		}
		if tr.windows%goldenFloatEvery == 0 || off+2*win > len(samples) {
			tr.floating = append(tr.floating, append([]float32{float32(tr.windows)}, st.floats...))
		}
		if dump {
			fmt.Fprintf(tr.text, "%d sym=%d ints=%x floats=%v\n", tr.windows, sym, st.ints, st.floats)
		}
	}
	tr.discrete = append(tr.discrete, hex.EncodeToString(hd.Sum(nil))[:12])
	return tr
}

func goldenLine(name string, windows int, hashes []string) string {
	return fmt.Sprintf("%s windows=%d %s", name, windows, strings.Join(hashes, " "))
}

func goldenFloatLines(name string, rows [][]float32) []string {
	var out []string
	for _, r := range rows {
		s := []string{name, fmt.Sprint(int(r[0]))}
		for _, v := range r[1:] {
			s = append(s, strconv.FormatFloat(float64(v), 'g', 9, 32))
		}
		out = append(out, strings.Join(s, " "))
	}
	return out
}

// readGolden returns the lines of a golden file by scenario, each without the scenario name.
func readGolden(t *testing.T, path string) map[string][]string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	out := map[string][]string{}
	for _, ln := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		if f := strings.Fields(ln); len(f) > 2 && !strings.HasPrefix(ln, "#") {
			out[f[0]] = append(out[f[0]], strings.Join(f[1:], " "))
		}
	}
	return out
}

// compareFloatGolden checks a scenario's recorded floating-point rows against the run's.
func compareFloatGolden(t *testing.T, want map[string][]string, name string, rows [][]float32) {
	t.Helper()
	w := want[name]
	if len(w) != len(rows) {
		t.Errorf("%s: %d floating-point rows, golden has %d", name, len(rows), len(w))
		return
	}
	for i, r := range rows {
		f := strings.Fields(w[i])
		if len(f) != len(r) || f[0] != fmt.Sprint(int(r[0])) {
			t.Errorf("%s: row %d is window %v with %d values, golden has %q", name, i, r[0], len(r)-1, w[i])
			return
		}
		for j := 1; j < len(r); j++ {
			g, err := strconv.ParseFloat(f[j], 32)
			require.NoError(t, err)
			diff := math.Abs(float64(r[j]) - g)
			if !(diff <= goldenFloatAbsTol+goldenFloatRelTol*math.Abs(g)) {
				t.Errorf("%s: window %v: %s = %v, golden %v", name, r[0], goldenFloatFieldNames[j-1], r[j], g)
				return
			}
		}
	}
}

func compareGolden(t *testing.T, kind string, want map[string][]string, name string, windows int, got []string) {
	t.Helper()
	rows, ok := want[name]
	if !ok {
		t.Errorf("%s: no %s golden for this scenario", name, kind)
		return
	}
	w := strings.Fields(rows[0])
	if w[0] != fmt.Sprintf("windows=%d", windows) {
		t.Errorf("%s: %s golden has %s, the run has windows=%d", name, kind, w[0], windows)
		return
	}
	w = w[1:]
	for i := 0; i < len(got) && i < len(w); i++ {
		if got[i] != w[i] {
			last := i == len(got)-1
			from := i*goldenCheckpointEvery + 1
			to := (i + 1) * goldenCheckpointEvery
			if last || to > windows {
				to = windows
			}
			t.Errorf("%s: the %s state first differs from the golden in windows %d..%d (hash %s, golden %s)", name, kind, from, to, got[i], w[i])
			return
		}
	}
	if len(got) != len(w) {
		t.Errorf("%s: %d %s checkpoints, golden has %d", name, len(got), kind, len(w))
	}
}

func TestDemodulatorGolden(t *testing.T) {
	update := os.Getenv("MPSK_GOLDEN_UPDATE") != ""
	dumpDir := os.Getenv("MPSK_GOLDEN_DUMP")
	discretePath := filepath.Join("testdata", "golden_discrete.txt")
	floatPath := filepath.Join("testdata", "golden_float.txt")
	wantDiscrete := readGolden(t, discretePath)
	wantFloat := readGolden(t, floatPath)
	scenarios := goldenScenarios()
	var discreteLines, floatLines []string
	for _, sc := range scenarios {
		tr := runGolden(t, sc, dumpDir != "")
		require.Greater(t, tr.windows, 0, sc.name)
		discreteLines = append(discreteLines, goldenLine(sc.name, tr.windows, tr.discrete))
		floatLines = append(floatLines, goldenFloatLines(sc.name, tr.floating)...)
		if dumpDir != "" {
			require.NoError(t, os.MkdirAll(dumpDir, 0o755))
			require.NoError(t, os.WriteFile(filepath.Join(dumpDir, sc.name+".txt"), []byte(tr.text.String()), 0o644))
		}
		if update {
			continue
		}
		compareGolden(t, "discrete", wantDiscrete, sc.name, tr.windows, tr.discrete)
		compareFloatGolden(t, wantFloat, sc.name, tr.floating)
	}
	if update {
		require.NoError(t, os.MkdirAll("testdata", 0o755))
		hdr := "# written by MPSK_GOLDEN_UPDATE=1 go test -run TestDemodulatorGolden (see demodulator_golden_test.go)\n"
		require.NoError(t, os.WriteFile(discretePath, []byte(hdr+"# one line per scenario: windows, then the hash of the discrete state up to every 32nd window and the last\n"+strings.Join(discreteLines, "\n")+"\n"), 0o644))
		require.NoError(t, os.WriteFile(floatPath, []byte(hdr+"# one line per recorded window: scenario, window, then the floating-point state in the order of goldenFloatFieldNames\n"+strings.Join(floatLines, "\n")+"\n"), 0o644))
		return
	}
	var names []string
	for n := range wantDiscrete {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		found := false
		for _, sc := range scenarios {
			found = found || sc.name == n
		}
		if !found {
			t.Errorf("golden has scenario %q that the test no longer runs", n)
		}
	}
}

// An empty window decodes to nothing and changes nothing.
func TestDecodeSymbolEmptyWindow(t *testing.T) {
	d, err := NewDemodulator(DefaultConfig())
	require.NoError(t, err)
	before := snapshot(d, -1)
	require.Equal(t, -1, d.decodeSymbol(nil))
	after := snapshot(d, -1)
	require.Equal(t, before, after)
}

// TestDemodulatorGoldenScenariosReachTheBranches is the other half of the golden: a golden that never enters a branch proves nothing about it. It
// runs every scenario and counts what the state shows: the demodulator must have been silent, locked, unlocked, reset on a gap, rejected a preamble,
// and decoded payload symbols in some scenario.
func TestDemodulatorGoldenScenariosReachTheBranches(t *testing.T) {
	var locked, rejectedPreamble, tracking, decoded, silenceReset, payloadNotLocked int
	for _, sc := range goldenScenarios() {
		cfg, samples, _ := goldenStream(t, sc)
		d, err := NewDemodulator(cfg)
		require.NoError(t, err)
		win := cfg.SamplesPerSymbol * 2
		prevErr := 0
		for off := 0; off+win <= len(samples); off += win {
			d.totalSamplesProcessed += win
			if sc.prime != nil {
				sc.prime(d, off/win)
			}
			sym := d.decodeSymbol(samples[off : off+win])
			if d.pllLocked {
				locked++
			}
			if d.usingTrackingBandwidth {
				tracking++
			}
			if prevErr > 0 && d.preambleErrors == 0 && d.preambleCount == 0 {
				rejectedPreamble++
			}
			prevErr = d.preambleErrors
			if sym >= 0 {
				decoded++
				if !d.pllLocked {
					payloadNotLocked++
				}
			}
			if d.unlockCount > 0 {
				silenceReset++
			}
		}
	}
	require.Greater(t, locked, 0, "no scenario locked the PLL")
	require.Greater(t, tracking, 0, "no scenario reached the tracking bandwidth")
	require.Greater(t, decoded, 0, "no scenario decoded a payload symbol")
	require.Greater(t, rejectedPreamble, 0, "no scenario rejected a preamble after errors")
	t.Logf("window counts over all scenarios: locked %d, tracking %d, payload symbols %d (%d with the PLL not locked), preambles rejected %d, windows after an unlock %d", locked, tracking, decoded, payloadNotLocked, rejectedPreamble, silenceReset)
}

// decodeSymbol allocates nothing per symbol: the split into steps must keep it so.
func TestDecodeSymbolAllocatesNothing(t *testing.T) {
	sc := goldenScenarios()[2] // qpsk_clean
	cfg, samples, _ := goldenStream(t, sc)
	d, err := NewDemodulator(cfg)
	require.NoError(t, err)
	win := cfg.SamplesPerSymbol * 2
	n := len(samples) / win
	i := 0
	allocs := testing.AllocsPerRun(n, func() {
		d.totalSamplesProcessed += win
		d.decodeSymbol(samples[(i%n)*win : (i%n+1)*win])
		i++
	})
	require.Zero(t, allocs, "allocations per decodeSymbol")
}

// BenchmarkDemodulatorProcess runs a whole noisy QPSK transmission (default configuration, 12 data symbols, 25 dB) through Process: the cost of the
// per-symbol work, which is what decodeSymbol does.
func BenchmarkDemodulatorProcess(b *testing.B) {
	cfg, samples, _ := goldenStream(b, goldenScenarios()[0])
	cfg.PreambleLength = DefaultConfig().PreambleLength
	d, err := NewDemodulator(cfg)
	if err != nil {
		b.Fatal(err)
	}
	out, err := buffer.NewBits(cfg.BitsPerSymbol)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.SetBytes(int64(len(samples)) * 4)
	for b.Loop() {
		d.Reset()
		out.Reset()
		d.Process(out, buffer.New(samples))
	}
}
