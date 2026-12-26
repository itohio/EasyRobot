package ld06

import (
	"context"
	"fmt"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	mat "github.com/itohio/EasyRobot/x/math/mat"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

// A sensor at 10 Hz sends 12-point packets 9.6 degrees apart, packet k covering 9.6k to 9.6k+8.8 degrees: 37.5 packets
// to a turn. The decoder ends a scan with the packet whose end angle wraps past 360 (that packet is part of the finished
// scan), so scans have 38 or 37 packets alternately.
//
// rotationStream is the bytes of n such scans, every point of the packet j of scan s at distance 100s+j mm, so a scan
// that is whole and from one rotation has dist/100 the same everywhere and dist%100 = packet number, with firstK[s] the
// number of its first packet (and so the angles 9.6k + 0.8i of its points).
func rotationStream(n int) (data []byte, firstK []int) {
	scan, j := 0, 0
	firstK = append(firstK, 0)
	prevEnd := -1
	for len(firstK) <= n {
		k := len(data) / 47
		dist := make([]uint16, 12)
		conf := make([]uint8, 12)
		for i := range dist {
			dist[i] = uint16(100*scan + j)
			conf[i] = 200
		}
		data = append(data, BuildMeasurementPacket(3600, 9.6*float64(k), 9.6*float64(k)+8.8, dist, conf)...)
		end := (96*k + 88) % 3600 // tenths of a degree
		j++
		if end < prevEnd { // the wrap: this packet ends the scan
			scan++
			j = 0
			firstK = append(firstK, k+1)
		}
		prevEnd = end
	}
	return data, firstK
}

// checkScan returns "" if the first n columns of m are exactly one scan as rotationStream sends it, else what is wrong.
func checkScan(m [][]float32, n int, firstK []int) string {
	if n != 456 && n != 444 {
		return fmt.Sprintf("scan has %d points, not 456 or 444", n)
	}
	s := int(m[0][0]) / 100
	for idx := 0; idx < n; idx++ {
		j := idx / 12
		if int(m[0][idx]) != 100*s+j {
			return "a point from another scan or packet: a scan that was being written"
		}
		want := math.Mod(9.6*float64(firstK[s]+j)+0.8*float64(idx%12), 360)
		if d := math.Abs(float64(m[1][idx]) - want); d > 0.02 && d < 359.98 {
			return "an angle that does not belong to its point"
		}
	}
	return ""
}

// pacedSerial serves the stream one packet (47 bytes) per token sent on tick, so a test decides when the decoder moves on.
// stop releases a Read that is waiting for a token.
type pacedSerial struct {
	data []byte
	pos  int
	tick chan struct{}
	stop chan struct{}
}

func (s *pacedSerial) Read(p []byte) (int, error) {
	select {
	case <-s.tick:
	case <-s.stop:
		time.Sleep(5 * time.Millisecond)
		return 0, nil
	}
	n := copy(p, s.data[s.pos:min(s.pos+47, len(s.data))])
	s.pos += n
	return n, nil
}

func (s *pacedSerial) Write(p []byte) (int, error) { return len(p), nil }
func (s *pacedSerial) Buffered() int               { return 0 }

// A reader taking completed scans with Read while the decoder goroutine assembles the next rotation never sees a scan
// that is being written: every scan it gets is one whole rotation as fed, and the race detector sees no race.
//
// The decoder is paced by the test: it gets the next packet only after the readers have called Read at least once since
// the previous one, so the readers run all through the 60 rotations however fast or loaded the machine is (with the
// whole stream available at once the decoder could finish before the readers started, and they would get no scan).
func TestReadWhileTheDecoderAssemblesTheNextRotation(t *testing.T) {
	defer deadline(t)()
	const rotations = 60
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	data, firstK := rotationStream(rotations)
	ser := &pacedSerial{data: data, tick: make(chan struct{}), stop: make(chan struct{})}
	defer close(ser.stop)
	dev := New(ctx, ser, nil, 0, 3600)

	var done atomic.Int32
	var cbBad atomic.Value
	dev.OnRead(func(m matTypes.Matrix) {
		// the view handed to the callback is valid for the callback; check it too
		v := m.View().(mat.Matrix)
		if msg := checkScan(v, m.Cols(), firstK); msg != "" {
			cbBad.Store("callback view: " + msg)
		}
		done.Add(1)
	})
	_ = dev.Configure(false)

	var wg sync.WaitGroup
	var bad atomic.Value
	var reads, calls atomic.Int32
	stopReaders := make(chan struct{})
	for g := 0; g < 2; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			dst := mat.New(2, 3600)
			for {
				select {
				case <-stopReaders:
					return
				default:
				}
				n := dev.Read(dst)
				calls.Add(1)
				if n == 0 {
					runtime.Gosched()
					continue
				}
				reads.Add(1)
				if msg := checkScan(dst, n, firstK); msg != "" {
					bad.Store(msg)
					return
				}
			}
		}()
	}
	// one packet at a time; wait for the readers to have called Read since the last one
	for k := 0; k < len(data)/47 && bad.Load() == nil; k++ {
		seen := calls.Load()
		ser.tick <- struct{}{}
		for calls.Load() == seen && bad.Load() == nil {
			runtime.Gosched()
		}
	}
	// the last scan is the decoder's to finish; the readers then take it
	for done.Load() < rotations || reads.Load() == 0 {
		runtime.Gosched()
	}
	close(stopReaders)
	wg.Wait()
	if v := bad.Load(); v != nil {
		t.Fatalf("Read returned %v", v)
	}
	if v := cbBad.Load(); v != nil {
		t.Fatalf("%v", v)
	}
}

// Close stops the read loop: no goroutine of the device is left running. The test waits for each device's decoder to have
// finished a scan (so its goroutine is certainly running) before closing it, and then for the goroutine count to fall back;
// the 2 s bound only caps a failure, a device that does stop is seen to stop as soon as its goroutine returns.
func TestCloseLeavesNoGoroutine(t *testing.T) {
	defer deadline(t)()
	before := runtime.NumGoroutine()
	for i := 0; i < 5; i++ {
		data, _ := rotationStream(2)
		dev := New(context.Background(), &stubSerial{data: data}, nil, 0, 3600)
		scanned := make(chan struct{})
		var once sync.Once
		dev.OnRead(func(matTypes.Matrix) { once.Do(func() { close(scanned) }) })
		_ = dev.Configure(false)
		<-scanned
		dev.Close()
	}
	limit := time.Now().Add(2 * time.Second)
	for runtime.NumGoroutine() > before && time.Now().Before(limit) {
		runtime.Gosched()
	}
	if after := runtime.NumGoroutine(); after > before {
		t.Fatalf("%d goroutines before, %d after Close", before, after)
	}
}
