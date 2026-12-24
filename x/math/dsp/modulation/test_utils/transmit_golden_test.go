package test_utils

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"testing"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
	"github.com/itohio/EasyRobot/x/math/dsp/modulation"
)

// The golden file pins what Transmit returns and reports for a fake modulator whose output is
// exact arithmetic (so the file is the same on every architecture), with no noise. The noise
// stage draws from the global math/rand source, which a test cannot seed (Go 1.24 made
// rand.Seed a no-op), so it is tested by its statistics further down. Regenerate the golden only
// for an intended change of behaviour: go test -run TestTransmitGolden ./x/math/dsp/modulation/test_utils -update
var updateTransmitGolden = flag.Bool("update", false, "rewrite testdata/transmit_golden.txt")

const transmitGoldenPath = "testdata/transmit_golden.txt"

const (
	fakePreambleLen = 3 // samples a fresh modulator writes before the payload
	fakeParamsLine  = "Transmitter Params: BaudRate=250.00 Hz, SampleRate=8000.00 Hz, SignalStrength=-3.00 dB, Bandwidth=500.00 Hz, CarrierFrequency=1000.00 Hz\n"
)

// fakeModulator writes fakePreambleLen preamble samples the first time after a Reset and then two
// samples per input byte. Its estimate (nil dst) always counts the preamble and changes no state,
// like the real modulators', so a packet processed without a Reset first comes out
// fakePreambleLen samples short. shortBy makes the real pass write that many samples fewer
// than it estimated.
type fakeModulator struct {
	preambleSent bool
	resets       int
	shortBy      int
	writeNothing bool
	silent       bool // every sample is zero
	// consumeOnEstimate makes the estimate read the bits, as a modulator that cannot size its output
	// without walking the input would; the real pass then needs them rewound.
	consumeOnEstimate bool
}

func (m *fakeModulator) Reset() { m.preambleSent = false; m.resets++ }

func (m *fakeModulator) Params() modulation.TransmitterParams {
	return modulation.TransmitterParams{BaudRate: 250, SampleRate: 8000, SignalStrength: -3, Bandwidth: 500, CarrierFrequency: 1000}
}

func (m *fakeModulator) Process(dst buffer.Writer[float32], src buffer.Reader[byte]) int {
	n := src.Len()
	if n == 0 {
		return 0
	}
	count := 2 * n
	if dst == nil {
		if m.consumeOnEstimate {
			src.Read(make([]byte, n))
		}
		return count + fakePreambleLen
	}
	if !m.preambleSent {
		count += fakePreambleLen
	}
	out := make([]float32, 0, count)
	if !m.preambleSent {
		out = append(out, 0.5, -0.5, 0.5)
	}
	in := make([]byte, n)
	src.Read(in)
	for _, b := range in {
		v := float32(b)/128 - 1
		out = append(out, v, -v/2)
	}
	m.preambleSent = true
	if m.silent {
		for i := range out {
			out[i] = 0
		}
	}
	if m.writeNothing {
		return 0
	}
	out = out[:len(out)-m.shortBy]
	dst.Write(out)
	return len(out)
}

// plainProcessor is a Processor with no Params, so it is not a modulation.Transmitter.
type plainProcessor struct{ inner fakeModulator }

func (p *plainProcessor) Process(dst buffer.Writer[float32], src buffer.Reader[byte]) int {
	return p.inner.Process(dst, src)
}
func (p *plainProcessor) Reset() {}

// byteReader is a Reader[byte] whose Reset rewinds it (a buffer.Values one would empty it).
type byteReader struct {
	data []byte
	off  int
}

func (r *byteReader) Read(p []byte) (int, error) {
	n := copy(p, r.data[r.off:])
	r.off += n
	return n, nil
}
func (r *byteReader) Len() int { return len(r.data) - r.off }
func (r *byteReader) Cap() int { return len(r.data) }
func (r *byteReader) Reset()   { r.off = 0 }

func toBytes(p []byte) (buffer.Reader[byte], error) { return &byteReader{data: p}, nil }

func quiet(f func()) {
	old := os.Stdout
	null, _ := os.OpenFile(os.DevNull, os.O_WRONLY, 0)
	os.Stdout = null
	defer func() { os.Stdout = old; null.Close() }()
	f()
}

type transmitCase struct {
	name string
	run  func() []string
}

func hexSamples(s []float32) string {
	var b strings.Builder
	for i, v := range s {
		if i > 0 {
			b.WriteByte(' ')
		}
		fmt.Fprintf(&b, "%08x", math32.Float32bits(v))
	}
	return b.String()
}

// transmitReport runs Transmit and describes everything observable about the call.
func transmitReport(sampleRate float32, mod chain.Processor[float32, byte], data [][]byte, padding, snr float32, conv BytesToBits, opts *TransmitOptions) []string {
	var samples []float32
	var regions [][]float32
	var inspected []string
	if opts != nil {
		o := *opts
		o.Inspect = func(sb, eb, ss, es int, tx modulation.Transmitter) {
			inspected = append(inspected, fmt.Sprintf("inspect bytes %d..%d samples %d..%d params %v", sb, eb, ss, es, tx.Params()))
		}
		if opts.Inspect == nil {
			o.Inspect = nil
		}
		opts = &o
	}
	quiet(func() { samples, regions = Transmit(sampleRate, mod, data, padding, snr, conv, opts) })
	out := []string{fmt.Sprintf("samples nil=%v len=%d", samples == nil, len(samples)), "samples " + hexSamples(samples), fmt.Sprintf("regions nil=%v count=%d", regions == nil, len(regions))}
	for i, r := range regions {
		start := -1
		for j := 0; j+len(r) <= len(samples) && len(r) > 0; j++ {
			if &samples[j] == &r[0] {
				start = j
				break
			}
		}
		out = append(out, fmt.Sprintf("region %d start %d len %d cap %d", i, start, len(r), cap(r)))
	}
	out = append(out, inspected...)
	if fm, ok := mod.(*fakeModulator); ok {
		out = append(out, fmt.Sprintf("resets %d", fm.resets))
	}
	return out
}

func transmitCases() []transmitCase {
	inf := math32.Inf(1)
	data3 := [][]byte{{10, 200}, {0, 255, 128, 64}, {7}}
	withInspect := &TransmitOptions{Inspect: func(int, int, int, int, modulation.Transmitter) {}}
	var cases []transmitCase
	add := func(name string, f func() []string) { cases = append(cases, transmitCase{name, f}) }
	add("one packet, no padding", func() []string {
		return transmitReport(8000, &fakeModulator{}, [][]byte{{10, 200, 33}}, 0, inf, toBytes, nil)
	})
	add("three packets, padding 10 samples", func() []string {
		return transmitReport(1000, &fakeModulator{}, data3, 0.01, inf, toBytes, nil)
	})
	add("padding is truncated to whole samples", func() []string {
		return transmitReport(1000, &fakeModulator{}, data3, 0.0057, inf, toBytes, nil)
	})
	add("IQ interleaved doubles the padding", func() []string {
		return transmitReport(1000, &fakeModulator{}, data3, 0.01, inf, toBytes, &TransmitOptions{IQInterleaved: true})
	})
	add("explicit zero options", func() []string {
		return transmitReport(1000, &fakeModulator{}, data3, 0.01, inf, toBytes, &TransmitOptions{})
	})
	add("inspect callback sees every packet", func() []string {
		return transmitReport(1000, &fakeModulator{}, data3, 0.01, inf, toBytes, withInspect)
	})
	add("no data", func() []string {
		return transmitReport(1000, &fakeModulator{}, nil, 0.01, inf, toBytes, nil)
	})
	add("empty packets only", func() []string {
		return transmitReport(1000, &fakeModulator{}, [][]byte{{}, {}}, 0.01, inf, toBytes, nil)
	})
	add("an empty packet in the middle is skipped", func() []string {
		return transmitReport(1000, &fakeModulator{}, [][]byte{{1, 2}, {}, {3}}, 0.01, inf, toBytes, withInspect)
	})
	add("a packet whose conversion fails is skipped", func() []string {
		conv := func(p []byte) (buffer.Reader[byte], error) {
			if len(p) == 4 {
				return nil, errors.New("no bits")
			}
			return toBytes(p)
		}
		return transmitReport(1000, &fakeModulator{}, data3, 0.01, inf, conv, withInspect)
	})
	add("a packet that converts to nil is skipped", func() []string {
		conv := func(p []byte) (buffer.Reader[byte], error) {
			if len(p) == 1 {
				return nil, nil
			}
			return toBytes(p)
		}
		return transmitReport(1000, &fakeModulator{}, data3, 0.01, inf, conv, withInspect)
	})
	add("modulator that writes less than it estimated", func() []string {
		return transmitReport(1000, &fakeModulator{shortBy: 2}, data3, 0.01, inf, toBytes, withInspect)
	})
	add("modulator that writes nothing", func() []string {
		return transmitReport(1000, &fakeModulator{writeNothing: true}, data3, 0.01, inf, toBytes, withInspect)
	})
	add("modulator that is not a Transmitter", func() []string {
		return transmitReport(1000, &plainProcessor{}, data3, 0.01, inf, toBytes, withInspect)
	})
	add("no noise at snr 0, negative and +Inf", func() []string {
		var out []string
		for _, snr := range []float32{0, -5, inf} {
			out = append(out, transmitReport(1000, &fakeModulator{}, data3, 0.01, snr, toBytes, nil)...)
		}
		return out
	})
	add("an estimate that consumes shared bits needs them rewound", func() []string {
		shared := map[*byte]*byteReader{}
		conv := func(p []byte) (buffer.Reader[byte], error) {
			if r, ok := shared[&p[0]]; ok {
				return r, nil
			}
			r := &byteReader{data: p}
			shared[&p[0]] = r
			return r, nil
		}
		return transmitReport(1000, &fakeModulator{consumeOnEstimate: true}, data3, 0.01, inf, conv, withInspect)
	})
	return cases
}

func TestTransmitGolden(t *testing.T) {
	cases := transmitCases()
	var b strings.Builder
	for _, c := range cases {
		fmt.Fprintf(&b, "case %s\n%s\n", c.name, strings.Join(c.run(), "\n"))
	}
	got := b.String()
	if *updateTransmitGolden {
		if err := os.WriteFile(transmitGoldenPath, []byte(got), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	wantBytes, err := os.ReadFile(transmitGoldenPath)
	if err != nil {
		t.Fatal(err)
	}
	want := string(wantBytes)
	if got == want {
		return
	}
	gl, wl := strings.Split(got, "\n"), strings.Split(want, "\n")
	for i := 0; i < len(gl) && i < len(wl); i++ {
		if gl[i] != wl[i] {
			t.Fatalf("golden differs at line %d (case %q):\n got %s\nwant %s", i+1, lastCase(gl[:i+1]), gl[i], wl[i])
		}
	}
	t.Fatalf("golden has %d lines, got %d", len(wl), len(gl))
}

func lastCase(lines []string) string {
	for i := len(lines) - 1; i >= 0; i-- {
		if strings.HasPrefix(lines[i], "case ") {
			return lines[i][5:]
		}
	}
	return ""
}

// The golden must describe real transmissions, not empty ones.
func TestTransmitGoldenIsNotTrivial(t *testing.T) {
	nonEmpty, empty := 0, 0
	for _, c := range transmitCases() {
		r := c.run()
		if strings.Contains(r[0], "len=0") {
			empty++
		} else {
			nonEmpty++
		}
	}
	if nonEmpty < 12 || empty != 2 {
		t.Errorf("%d cases with samples, %d without: the case list lost its mix", nonEmpty, empty)
	}
}

// Transmit prints the modulator's parameters when it is a Transmitter, and nothing otherwise.
func TestTransmitPrintsTheTransmitterParams(t *testing.T) {
	printed := func(mod chain.Processor[float32, byte]) string {
		old := os.Stdout
		r, w, _ := os.Pipe()
		os.Stdout = w
		Transmit(1000, mod, [][]byte{{1}}, 0, math32.Inf(1), toBytes, nil)
		w.Close()
		os.Stdout = old
		out, _ := io.ReadAll(r)
		return string(out)
	}
	if got := printed(&fakeModulator{}); got != fakeParamsLine {
		t.Errorf("printed %q, want %q", got, fakeParamsLine)
	}
	if got := printed(&plainProcessor{}); got != "" {
		t.Errorf("a modulator without Params printed %q", got)
	}
}

// The returned regions are views into samples (writes through one show in the other).
func TestTransmitRegionsAreViewsOfSamples(t *testing.T) {
	var samples []float32
	var regions [][]float32
	quiet(func() {
		samples, regions = Transmit(1000, &fakeModulator{}, [][]byte{{1, 2}, {3}}, 0.01, math32.Inf(1), toBytes, nil)
	})
	if len(regions) != 2 {
		t.Fatalf("%d regions", len(regions))
	}
	regions[1][0] = 99
	found := false
	for _, v := range samples {
		if v == 99 {
			found = true
		}
	}
	if !found {
		t.Error("a write through a region did not reach samples")
	}
}

// noise statistics --------------------------------------------------------------------------------

func meanPower(s []float32) float64 {
	p := 0.0
	for _, v := range s {
		p += float64(v) * float64(v)
	}
	return p / float64(len(s))
}

// bigPackets are enough samples (about 40000) that the measured noise power is within a few
// percent of its expectation.
func bigPackets() [][]byte {
	d := make([]byte, 6000)
	for i := range d {
		d[i] = byte(i*37 + 11)
	}
	return [][]byte{d, d[:3000]}
}

func transmitClean(snr float32, data [][]byte, padding float32) (samples []float32, regions [][]float32) {
	quiet(func() { samples, regions = Transmit(1000, &fakeModulator{}, data, padding, snr, toBytes, nil) })
	return
}

// The noise is white noise from dsp.NewNoiseWhiteGenerator, uniform in +-amp, whose power is
// amp^2/3; amp^2 is the signal power over 10^(snr/10), the signal power being measured over the
// non-zero samples of the signal regions only. The noise covers the whole buffer, padding too.
func TestTransmitNoisePowerFollowsTheSNR(t *testing.T) {
	data := bigPackets()
	clean, regions := transmitClean(math32.Inf(1), data, 0.05)
	nonZero, sum := 0, 0.0
	for _, r := range regions {
		for _, v := range r {
			if v != 0 {
				sum += float64(v) * float64(v)
				nonZero++
			}
		}
	}
	signalPower := sum / float64(nonZero)
	for _, snr := range []float32{6, 10, 20} {
		noisy, _ := transmitClean(snr, data, 0.05)
		if len(noisy) != len(clean) {
			t.Fatalf("snr %v: %d samples, clean has %d", snr, len(noisy), len(clean))
		}
		diff := make([]float32, len(noisy))
		for i := range diff {
			diff[i] = noisy[i] - clean[i]
		}
		want := signalPower / float64(math32.Pow(10, snr/10)) / 3
		if got := meanPower(diff); got < want*0.9 || got > want*1.1 {
			t.Errorf("snr %v dB: noise power %.6f, want about %.6f", snr, got, want)
		}
		// Padding gets noise too.
		pad := 50
		if p := meanPower(diff[:pad]); p == 0 {
			t.Errorf("snr %v dB: no noise in the leading padding", snr)
		}
		if p := meanPower(diff[len(diff)-pad:]); p == 0 {
			t.Errorf("snr %v dB: no noise in the trailing padding", snr)
		}
	}
}

// A signal that is all zero has no power to set a noise level from, so none is added.
func TestTransmitAddsNoNoiseToASilentSignal(t *testing.T) {
	var samples []float32
	quiet(func() {
		samples, _ = Transmit(1000, &fakeModulator{silent: true}, [][]byte{{1, 2, 3}}, 0.01, 10, toBytes, nil)
	})
	if len(samples) == 0 {
		t.Fatal("no samples")
	}
	for i, v := range samples {
		if v != 0 {
			t.Fatalf("sample %d = %v: noise was added to a silent signal", i, v)
		}
	}
}

// The signal power uses only the non-zero samples of the regions, not the padding or the zeros.
func TestTransmitNoiseIgnoresZeroSamplesInTheSignalPower(t *testing.T) {
	// Every second payload sample is -v/2 and v = 0 for byte 128: mixing zeros into the packet must
	// not lower the noise level.
	mixed := make([]byte, 4000)
	for i := range mixed {
		if i%2 == 0 {
			mixed[i] = 128
		} else {
			mixed[i] = byte(i)
		}
	}
	solid := make([]byte, 4000)
	for i := range solid {
		solid[i] = byte(i) | 1
	}
	level := func(data []byte) (noisePower, signalPower float64) {
		clean, regions := transmitClean(math32.Inf(1), [][]byte{data}, 0.02)
		noisy, _ := transmitClean(10, [][]byte{data}, 0.02)
		diff := make([]float32, len(clean))
		for i := range diff {
			diff[i] = noisy[i] - clean[i]
		}
		n, sum := 0, 0.0
		for _, v := range regions[0] {
			if v != 0 {
				sum += float64(v) * float64(v)
				n++
			}
		}
		return meanPower(diff), sum / float64(n)
	}
	for _, data := range [][]byte{mixed, solid} {
		np, sp := level(data)
		want := sp / 10 / 3
		if np < want*0.9 || np > want*1.1 {
			t.Errorf("noise power %.6f, want about %.6f (signal power %.6f over its non-zero samples)", np, want, sp)
		}
	}
}
