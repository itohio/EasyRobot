package eskf

import (
	"crypto/md5"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// The golden test holds the filter to what it computes: after each of seven seeded IMU streams (still, still
// with a hand's noise, with and without a calibration, turning, tilted, shaken with the accelerometer clipping,
// pushed) the nominal state, the counters, the covariance and the internal averages, bit for bit, every 100
// samples (testdata/golden_<GOARCH>.txt: arm64 fuses a multiply and an add, amd64 does not, so each
// architecture has its own file; GOLDEN_UPDATE=1 rewrites the one for this architecture). A Config changed
// only in a field added later, left at its zero value, must reproduce it exactly.

func bitsOf(v []float32) string {
	var sb strings.Builder
	for i, x := range v {
		if i > 0 {
			sb.WriteByte(',')
		}
		fmt.Fprintf(&sb, "%08x", math.Float32bits(x))
	}
	return sb.String()
}

func hashOf(v []float32) string {
	h := md5.New()
	var b [4]byte
	for _, x := range v {
		binary.LittleEndian.PutUint32(b[:], math.Float32bits(x))
		h.Write(b[:])
	}
	return hex.EncodeToString(h.Sum(nil))[:12]
}

// snapshot describes everything the filter holds after a sample but its configuration.
func snapshot(f *Filter) string {
	var cov []float32
	for i := range n {
		cov = append(cov, f.cov.p[i][:]...)
	}
	internal := []float32{f.span, f.power.v, float32(f.tilts)}
	internal = append(internal, f.power.mean[:]...)
	internal = append(internal, f.gPrev[:]...)
	internal = append(internal, f.gMid[:]...)
	internal = append(internal, f.dx[:]...)
	return fmt.Sprintf("Q=%s V=%s P=%s Bg=%s Ba=%s rej=%d clip=%d ready=%v cov=%s diag=%s internal=%s",
		bitsOf(f.Q[:]), bitsOf(f.V[:]), bitsOf(f.P[:]), bitsOf(f.GyroBias[:]), bitsOf(f.AccelBias[:]),
		f.Rejected, f.Clipped, f.ready, hashOf(cov), bitsOf(diag(f)), hashOf(internal))
}

func diag(f *Filter) []float32 {
	d := make([]float32, n)
	for i := range n {
		d[i] = f.cov.p[i][i]
	}
	return d
}

// goldenStreams plays each stream into a filter from cfg and returns a snapshot every 100 samples and at the end.
func goldenStreams(cfg Config) []string {
	var lines []string
	play := func(name string, calibrate bool, h *hand, body func(f *Filter, feed func(acc, gyro [3]float32))) {
		f, err := New(cfg)
		if err != nil {
			panic(err)
		}
		if calibrate {
			calibrated(h, &f)
		}
		i := 0
		feed := func(acc, gyro [3]float32) {
			f.Update(1/rate, acc, gyro)
			if i++; i%100 == 0 {
				lines = append(lines, fmt.Sprintf("%s %05d %s", name, i, snapshot(&f)))
			}
		}
		body(&f, feed)
		lines = append(lines, fmt.Sprintf("%s end %05d %s", name, i, snapshot(&f)))
	}
	handFeed := func(h *hand, feed func(acc, gyro [3]float32), q quat, s float64) {
		for range int(s * rate) {
			a, g, _ := h.sample(q, [3]float64{}, [3]float64{})
			feed(a, g)
		}
	}

	play("still-exact", false, nil, func(f *Filter, feed func(acc, gyro [3]float32)) {
		for range int(10 * rate) {
			feed(exact(upright, [3]float64{}, [3]float64{}))
		}
	})
	h := steadyHand(3)
	play("still-calibrated", true, h, func(f *Filter, feed func(acc, gyro [3]float32)) { handFeed(h, feed, upright, 20) })
	h = steadyHand(4)
	play("still-uncalibrated", false, h, func(f *Filter, feed func(acc, gyro [3]float32)) { handFeed(h, feed, upright, 20) })

	play("turning", false, nil, func(f *Filter, feed func(acc, gyro [3]float32)) {
		for range int(3 * rate) {
			feed(exact(upright, [3]float64{}, [3]float64{}))
		}
		q := upright
		for _, ax := range [][3]float64{{0, 0, 1}, {1, 0, 0}, {0.577, 0.577, 0.577}} {
			for i := 1; i <= int(3*rate); i++ {
				_, w := quintic(float64(i)/rate, math.Pi/2, 3)
				wv := [3]float64{ax[0] * w, ax[1] * w, ax[2] * w}
				q = q.mul(axisAngle(wv, math.Sqrt(wv[0]*wv[0]+wv[1]*wv[1]+wv[2]*wv[2])/rate))
				feed(exact(q, [3]float64{}, wv))
			}
		}
	})

	h = steadyHand(5)
	play("tilted", true, h, func(f *Filter, feed func(acc, gyro [3]float32)) {
		handFeed(h, feed, upright, 5)
		q := upright
		for _, ax := range [][3]float64{{1, 0, 0}, {0, 1, 0}} {
			q0 := q
			for i := 1; i <= int(1*rate); i++ {
				ang, w := quintic(float64(i)/rate, 30*math.Pi/180, 1)
				a, g, _ := h.sample(q0.mul(axisAngle(ax, ang)), [3]float64{}, [3]float64{ax[0] * w, ax[1] * w, ax[2] * w})
				feed(a, g)
			}
			q = q0.mul(axisAngle(ax, 30*math.Pi/180))
			handFeed(h, feed, q, 8)
		}
	})

	h = steadyHand(6)
	play("shaken", true, h, func(f *Filter, feed func(acc, gyro [3]float32)) {
		handFeed(h, feed, upright, 3)
		q := shake(h, feed, upright, 6, 6, nil)
		handFeed(h, feed, q, 8)
	})

	play("pushed", false, nil, func(f *Filter, feed func(acc, gyro [3]float32)) {
		q := upright
		for i := range int(10 * rate) {
			tt := float64(i) / rate
			push := 2.0
			if int(tt)%2 == 1 {
				push = -2
			}
			w := [3]float64{0.3 * math.Sin(2*tt), 0.4 * math.Cos(1.3*tt), 0.2}
			q = q.mul(axisAngle(w, math.Sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2])/rate))
			feed(exact(q, [3]float64{push, 0.5 * push, 0}, w))
		}
	})
	return lines
}

func TestGolden(t *testing.T) {
	path := filepath.Join("testdata", "golden_"+runtime.GOARCH+".txt")
	text := "# eskf filter state after seeded streams (GOLDEN_UPDATE=1 rewrites this file; one file per GOARCH)\n" +
		strings.Join(goldenStreams(DefaultConfig()), "\n") + "\n"
	if os.Getenv("GOLDEN_UPDATE") != "" {
		if err := os.MkdirAll("testdata", 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	b, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		t.Skipf("no golden file for %s", runtime.GOARCH)
	}
	if err != nil {
		t.Fatal(err)
	}
	want := strings.Split(strings.TrimSuffix(string(b), "\n"), "\n")
	got := strings.Split(strings.TrimSuffix(text, "\n"), "\n")
	bad := 0
	for i := 0; i < len(got) && i < len(want); i++ {
		if got[i] != want[i] {
			if bad++; bad <= 3 {
				t.Errorf("line %d:\n got %s\nwant %s", i+1, got[i], want[i])
			}
		}
	}
	if bad > 3 {
		t.Errorf("... %d lines differ", bad)
	}
	if len(got) != len(want) {
		t.Errorf("%d lines, golden has %d", len(got), len(want))
	}
}
