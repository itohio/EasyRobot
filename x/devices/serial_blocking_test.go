package devices

import (
	"io"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// gapSerial is a port like machine.Serial on USB CDC: bytes arrive one at a
// time, gap apart, and between them Buffered is 0 and ReadByte fails.
type gapSerial struct {
	mu      sync.Mutex
	data    []byte
	gap     time.Duration
	next    time.Time // when the next byte becomes available
	polls   atomic.Int64
	written []byte
}

func newGapSerial(data []byte, gap time.Duration) *gapSerial {
	return &gapSerial{data: data, gap: gap, next: time.Now().Add(gap)}
}

func (g *gapSerial) ready() bool { return len(g.data) > 0 && !time.Now().Before(g.next) }

func (g *gapSerial) Buffered() int {
	g.polls.Add(1)
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.ready() {
		return 1
	}
	return 0
}

func (g *gapSerial) ReadByte() (byte, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if !g.ready() {
		return 0, io.EOF // like usbcdc.ErrBufferEmpty
	}
	b := g.data[0]
	g.data = g.data[1:]
	g.next = time.Now().Add(g.gap)
	return b, nil
}

func (g *gapSerial) Write(p []byte) (int, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.written = append(g.written, p...)
	return len(p), nil
}

const (
	// byteGap is the time between bytes on the fake line.
	byteGap = 2 * time.Millisecond
	// maxPollsPerByte bounds how often a reader may poll the port per byte it
	// delivers. Sleeping between polls keeps it near byteGap/PollEvery; a busy
	// loop makes it millions.
	maxPollsPerByte = 20
	// testDeadline fails a test whose Read does not come back.
	testDeadline = 2 * time.Second
)

// within runs f and fails the test if it takes longer than testDeadline.
func within(t *testing.T, f func()) {
	t.Helper()
	done := make(chan struct{})
	go func() { f(); close(done) }()
	select {
	case <-done:
	case <-time.After(testDeadline):
		t.Fatal("did not return in time")
	}
}

func TestReadNeverReturnsNothingWithoutAnError(t *testing.T) {
	port := newGapSerial([]byte{7}, byteGap)
	s := NewBlockingSerial(port)
	within(t, func() {
		buf := make([]byte, 4)
		n, err := s.Read(buf)
		if n != 1 || err != nil || buf[0] != 7 {
			t.Errorf("Read = %d, %v, %v; want 1, nil, [7]", n, err, buf[:n])
		}
	})
}

func TestReadFullPollsAtMostMaxPerByte(t *testing.T) {
	frame := []byte("0123456789abcdef")
	port := newGapSerial(append([]byte(nil), frame...), byteGap)
	s := NewBlockingSerial(port)
	within(t, func() {
		got := make([]byte, len(frame))
		if _, err := io.ReadFull(s, got); err != nil {
			t.Errorf("ReadFull: %v", err)
		}
		if string(got) != string(frame) {
			t.Errorf("read %q, want %q", got, frame)
		}
	})
	if polls := port.polls.Load(); polls > maxPollsPerByte*int64(len(frame)) {
		t.Fatalf("%d polls for %d bytes: more than %d per byte", polls, len(frame), maxPollsPerByte)
	}
}

func TestCloseEndsABlockedRead(t *testing.T) {
	s := NewBlockingSerial(newGapSerial(nil, byteGap)) // never has data
	result := make(chan error, 1)
	go func() {
		_, err := s.Read(make([]byte, 1))
		result <- err
	}()
	time.Sleep(20 * time.Millisecond) // let the Read start waiting
	s.Close()
	select {
	case err := <-result:
		if err != io.EOF {
			t.Fatalf("Read after Close = %v, want io.EOF", err)
		}
	case <-time.After(testDeadline):
		t.Fatal("Read still blocked after Close")
	}
}

func TestWritePassesThrough(t *testing.T) {
	port := newGapSerial(nil, byteGap)
	if n, err := NewBlockingSerial(port).Write([]byte("hi")); n != 2 || err != nil || string(port.written) != "hi" {
		t.Fatalf("Write = %d, %v; wrote %q", n, err, port.written)
	}
}
