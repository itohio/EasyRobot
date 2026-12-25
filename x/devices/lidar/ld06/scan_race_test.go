package ld06

import (
	"context"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	mat "github.com/itohio/EasyRobot/x/math/mat"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

// rotationStream is n rotations of a sensor at 10 Hz as the bytes it sends: 38 packets of 12 points a rotation, packet k
// covering 9.6k to 9.6k+8.8 degrees, every point of packet j of rotation r at distance 100r+j mm, so a scan that is
// complete and from one rotation has dist/100 the same everywhere and dist%100 = packet number.
func rotationStream(n int) []byte {
	var s []byte
	for k := 0; k < 38*n; k++ {
		r, j := k/38, k%38
		dist := make([]uint16, 12)
		conf := make([]uint8, 12)
		for i := range dist {
			dist[i] = uint16(100*r + j)
			conf[i] = 200
		}
		s = append(s, BuildMeasurementPacket(3600, 9.6*float64(k), 9.6*float64(k)+8.8, dist, conf)...)
	}
	return s
}

// checkScan returns "" if the first n columns of m are exactly one rotation as rotationStream sends it, else what is wrong.
func checkScan(m [][]float32, n int) string {
	if n != 456 {
		return "scan does not have 456 points"
	}
	r := int(m[0][0]) / 100
	for idx := 0; idx < n; idx++ {
		j := idx / 12
		if int(m[0][idx]) != 100*r+j {
			return "a point from another rotation or packet: a scan that was being written"
		}
		want := math.Mod(9.6*float64(38*r+j)+0.8*float64(idx%12), 360)
		if d := math.Abs(float64(m[1][idx]) - want); d > 0.02 && d < 359.98 {
			return "an angle that does not belong to its point"
		}
	}
	return ""
}

// A reader taking completed scans with Read while the decoder goroutine assembles the next rotation never sees a scan
// that is being written: every scan it gets is one whole rotation as fed, and the race detector sees no race.
func TestReadWhileTheDecoderAssemblesTheNextRotation(t *testing.T) {
	defer deadline(t)()
	const rotations = 200
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	ser := &stubSerial{data: rotationStream(rotations)}
	dev := New(ctx, ser, nil, 0, 3600)

	var done atomic.Int32
	var cbBad atomic.Value
	dev.OnRead(func(m matTypes.Matrix) {
		// the view handed to the callback is valid for the callback; check it too
		v := m.View().(mat.Matrix)
		if msg := checkScan(v, m.Cols()); msg != "" {
			cbBad.Store("callback view: " + msg)
		}
		done.Add(1)
	})
	_ = dev.Configure(false)

	var wg sync.WaitGroup
	var bad atomic.Value
	var reads atomic.Int32
	for g := 0; g < 2; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			dst := mat.New(2, 3600)
			for done.Load() < rotations {
				n := dev.Read(dst)
				if n == 0 {
					runtime.Gosched()
					continue
				}
				reads.Add(1)
				if msg := checkScan(dst, n); msg != "" {
					bad.Store(msg)
					return
				}
			}
		}()
	}
	wg.Wait()
	if v := bad.Load(); v != nil {
		t.Fatalf("Read returned %v", v)
	}
	if v := cbBad.Load(); v != nil {
		t.Fatalf("%v", v)
	}
	if reads.Load() == 0 {
		t.Fatal("the readers never got a scan")
	}
}

// Close stops the read loop: no goroutine of the device is left running.
func TestCloseLeavesNoGoroutine(t *testing.T) {
	defer deadline(t)()
	before := runtime.NumGoroutine()
	for i := 0; i < 5; i++ {
		dev := New(context.Background(), &stubSerial{data: rotationStream(2)}, nil, 0, 3600)
		_ = dev.Configure(false)
		time.Sleep(20 * time.Millisecond)
		dev.Close()
	}
	deadlineAt := time.Now().Add(2 * time.Second)
	for runtime.NumGoroutine() > before && time.Now().Before(deadlineAt) {
		time.Sleep(10 * time.Millisecond)
	}
	if after := runtime.NumGoroutine(); after > before {
		t.Fatalf("%d goroutines before, %d after Close", before, after)
	}
}
