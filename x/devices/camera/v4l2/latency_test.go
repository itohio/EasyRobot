package v4l2

import (
	"context"
	"encoding/binary"
	"log/slog"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// Latency of the reader itself: the time from the moment the driver has a
// buffer ready (the fake kernel's Poll returns it) to the moment the reader
// calls Sink.Frame with it. Nothing downstream is in the span: no copy by the
// sink, no encoder, no network. The test logs min, median, p99 and max and
// asserts no time bound, so a loaded machine cannot make it fail; what it does
// assert is what the reader must do with a queue that has filled up: hand the
// sink the newest buffer and give the older ones back to the driver.

const (
	latFrameBytes = 50_000 // padding in each frame: a typical 720x576 MJPEG frame is 50-100 KB
	latSteady     = 100    // buffers that arrive one at a time
	latBursts     = 50     // times several buffers are ready at once
	latBurstSize  = 3      // buffers ready at once in a burst (the reader asks the driver for 4)
)

// latFrame is a complete JPEG whose number (seq) sits in a COM segment after
// SOI, followed by latFrameBytes of padding, so a sink can tell which buffer a
// frame came from. The reader does not decode frames.
func latFrame(base []byte, seq int) []byte {
	com := make([]byte, 4+4+latFrameBytes)
	com[0], com[1] = 0xFF, 0xFE
	binary.BigEndian.PutUint16(com[2:], uint16(2+4+latFrameBytes))
	binary.BigEndian.PutUint32(com[4:], uint32(seq))
	return slices.Concat(base[:2], com, base[2:])
}

// latSeq reads the number latFrame wrote (4 bytes after SOI, the COM marker and its length); 0 when absent.
func latSeq(b []byte) int {
	if len(b) < 10 || b[2] != 0xFF || b[3] != 0xFE {
		return 0
	}
	return int(binary.BigEndian.Uint32(b[6:10]))
}

// latKernel is the fake driver with buffers that become ready when the test
// says so, and a clock reading taken as Poll returns them.
type latKernel struct {
	*burstKernel
	base    time.Time
	wake    chan struct{}
	readyAt atomic.Int64 // ns since base of the last Poll that reported a ready buffer
}

func newLatKernel() *latKernel {
	fk := newFake(fmtMJPG)
	fk.poisonLen = 16 // overwriting the whole 1 MB buffer at each requeue would be the fake's cost, not the reader's
	return &latKernel{burstKernel: &burstKernel{fakeKernel: fk}, base: time.Now(), wake: make(chan struct{}, 1)}
}

// ready makes the buffers ready at once, oldest first, and wakes Poll.
func (k *latKernel) ready(bufs ...fakeBuf) {
	k.bmu.Lock()
	k.burstKernel.ready = append(k.burstKernel.ready, bufs...)
	k.bmu.Unlock()
	select {
	case k.wake <- struct{}{}:
	default:
	}
}

func (k *latKernel) Poll(_ int, timeout time.Duration) (bool, error) {
	deadline := time.NewTimer(timeout)
	defer deadline.Stop()
	for {
		k.bmu.Lock()
		n := len(k.burstKernel.ready)
		k.bmu.Unlock()
		if n > 0 {
			k.readyAt.Store(int64(time.Since(k.base)))
			return true, nil
		}
		select {
		case <-k.wake:
		case <-deadline.C:
			return false, nil
		}
	}
}

// latSink notes when Frame was called, relative to the last ready Poll.
type latSink struct {
	k     *latKernel
	calls atomic.Int32
	C     chan latGot
}

type latGot struct {
	seq     int
	latency time.Duration
}

func (s *latSink) Frame(jpeg []byte, _, _ int, _ int64) bool {
	now := int64(time.Since(s.k.base))
	s.calls.Add(1)
	s.C <- latGot{seq: latSeq(jpeg), latency: time.Duration(now - s.k.readyAt.Load())}
	return true
}

func latLine(t *testing.T, what string, d []time.Duration) {
	t.Helper()
	d = slices.Clone(d)
	slices.Sort(d)
	at := func(p float64) time.Duration { return d[min(len(d)-1, int(float64(len(d))*p))] }
	t.Logf("latency buffer-ready to Frame, %s: min=%d median=%d p99=%d max=%d µs (%d frames of %d bytes)",
		what, d[0].Microseconds(), at(0.5).Microseconds(), at(0.99).Microseconds(), d[len(d)-1].Microseconds(), len(d), latFrameBytes)
}

func TestLatencyBufferReadyToFrame(t *testing.T) {
	base := jpegOf(t, 1)
	k := newLatKernel()
	sink := &latSink{k: k, C: make(chan latGot, 4)}
	logs := &logBuf{}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		done <- run(ctx, k, "/dev/v4l/by-path/fake", Config{Log: slog.New(slog.NewTextHandler(logs, nil))}, sink)
	}()
	k.fakeKernel.waitStreaming(t)

	var steady, burst []time.Duration
	seq := 0
	deliver := func(n int) latGot {
		t.Helper()
		var bufs []fakeBuf
		for range n {
			seq++
			bufs = append(bufs, fakeBuf{data: latFrame(base, seq)})
		}
		k.ready(bufs...)
		select {
		case g := <-sink.C:
			return g
		case <-time.After(3 * time.Second):
			t.Fatalf("no frame for buffers up to %d", seq)
			return latGot{}
		}
	}
	for range latSteady {
		g := deliver(1)
		if g.seq != seq {
			t.Fatalf("frame %d delivered, want %d", g.seq, seq)
		}
		steady = append(steady, g.latency)
	}
	for range latBursts {
		g := deliver(latBurstSize)
		if g.seq != seq {
			t.Fatalf("with %d buffers ready the sink got frame %d, want the newest, %d", latBurstSize, g.seq, seq)
		}
		burst = append(burst, g.latency)
	}
	// Nothing else arrives: the older buffers of a burst were not delivered later.
	select {
	case g := <-sink.C:
		t.Fatalf("an extra frame %d was delivered after frame %d", g.seq, seq)
	case <-time.After(50 * time.Millisecond):
	}
	cancel()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("the reader did not return")
	}

	if got, want := int(sink.calls.Load()), latSteady+latBursts; got != want {
		t.Errorf("the sink was called %d times, want %d (one per Poll)", got, want)
	}
	wantDropped := latBursts * (latBurstSize - 1)
	if text := logs.String(); !strings.Contains(text, "frames="+strconv.Itoa(latSteady+latBursts)) || !strings.Contains(text, "dropped="+strconv.Itoa(wantDropped)) {
		t.Errorf("stop line does not say frames=%d dropped=%d:\n%s", latSteady+latBursts, wantDropped, text)
	}
	k.fakeKernel.state(func() {
		if len(k.fakeKernel.queued) != len(k.fakeKernel.mapped) {
			t.Errorf("%d of %d buffers are back with the driver", len(k.fakeKernel.queued), len(k.fakeKernel.mapped))
		}
	})
	latLine(t, "one buffer ready", steady)
	latLine(t, "3 buffers ready, newest kept", burst)
}
