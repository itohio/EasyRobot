package i2s

import (
	"errors"
	"reflect"
	"testing"
)

// fakePort records the calls it gets and hands out blocks whose RX words count up, so a copy to TX can be checked word for word.
type fakePort struct {
	calls    []string
	rx       [][]uint32 // the RX words of each Take, in order
	tx       [][]uint32 // the TX words as they were at each Release
	taken    int
	held     Block
	failAt   string // the name of the call that returns errFake: "Configure", "Start", "Take" (the nth Take: failTake), "Release", "Stop"
	failTake int
}

var errFake = errors.New("fake")

func (f *fakePort) fail(name string) error {
	if f.failAt == name {
		return errFake
	}
	return nil
}

func (f *fakePort) Configure(Config) error {
	f.calls = append(f.calls, "Configure")
	return f.fail("Configure")
}
func (f *fakePort) Start() error        { f.calls = append(f.calls, "Start"); return f.fail("Start") }
func (f *fakePort) Stop() error         { f.calls = append(f.calls, "Stop"); return f.fail("Stop") }
func (f *fakePort) SampleRate() float64 { return 48000 }

func (f *fakePort) Take() (Block, error) {
	f.calls = append(f.calls, "Take")
	if f.failAt == "Take" && f.taken == f.failTake {
		return Block{}, errFake
	}
	b := Block{RX: make([]uint32, 4), TX: make([]uint32, 4), Seq: uint32(f.taken)}
	for i := range b.RX {
		b.RX[i] = uint32(f.taken*4 + i + 1)
	}
	f.taken++
	f.held = b
	f.rx = append(f.rx, append([]uint32(nil), b.RX...))
	return b, nil
}

func (f *fakePort) Release(b Block) error {
	f.calls = append(f.calls, "Release")
	f.tx = append(f.tx, append([]uint32(nil), b.TX...))
	return f.fail("Release")
}

var _ Port = (*fakePort)(nil)

func names(n int, mid ...string) []string {
	s := []string{"Configure", "Start"}
	for range n {
		s = append(s, mid...)
	}
	return append(s, "Stop")
}

func TestPassThroughCallsInOrderAndCopiesRXToTX(t *testing.T) {
	f := &fakePort{}
	if err := PassThrough(f, DefaultConfig(), 3); err != nil {
		t.Fatal(err)
	}
	if want := names(3, "Take", "Release"); !reflect.DeepEqual(f.calls, want) {
		t.Fatalf("calls %v, want %v", f.calls, want)
	}
	if len(f.tx) != 3 {
		t.Fatalf("%d releases, want 3", len(f.tx))
	}
	for i := range f.tx {
		if !reflect.DeepEqual(f.tx[i], f.rx[i]) {
			t.Fatalf("block %d: TX %v, want RX %v", i, f.tx[i], f.rx[i])
		}
	}
}

func TestPassThroughZeroBlocksOnlyStartsAndStops(t *testing.T) {
	f := &fakePort{}
	if err := PassThrough(f, DefaultConfig(), 0); err != nil {
		t.Fatal(err)
	}
	if want := names(0); !reflect.DeepEqual(f.calls, want) {
		t.Fatalf("calls %v, want %v", f.calls, want)
	}
}

func TestPassThroughStopsAtTheFirstErrorAndStillStopsTheStream(t *testing.T) {
	for _, tc := range []struct {
		failAt   string
		failTake int
		want     []string
	}{
		{"Configure", 0, []string{"Configure"}},                     // nothing started, so no Stop
		{"Start", 0, []string{"Configure", "Start"}},                // Start failed: not running, so no Stop
		{"Take", 0, []string{"Configure", "Start", "Take", "Stop"}}, // the stream was started: Stop
		{"Take", 2, []string{"Configure", "Start", "Take", "Release", "Take", "Release", "Take", "Stop"}},
		{"Release", 0, []string{"Configure", "Start", "Take", "Release", "Stop"}},
	} {
		f := &fakePort{failAt: tc.failAt, failTake: tc.failTake}
		err := PassThrough(f, DefaultConfig(), 5)
		if !errors.Is(err, errFake) {
			t.Fatalf("%s: error %v, want the fake's", tc.failAt, err)
		}
		if !reflect.DeepEqual(f.calls, tc.want) {
			t.Fatalf("%s: calls %v, want %v", tc.failAt, f.calls, tc.want)
		}
	}
}

func TestPassThroughReturnsTheFirstErrorNotStops(t *testing.T) {
	f := &stopFails{fakePort: fakePort{failAt: "Take"}}
	if err := PassThrough(f, DefaultConfig(), 1); !errors.Is(err, errFake) || errors.Is(err, errStop) {
		t.Fatalf("error %v: want the Take error, not Stop's", err)
	}
	g := &stopFails{}
	if err := PassThrough(g, DefaultConfig(), 1); !errors.Is(err, errStop) {
		t.Fatalf("error %v: a clean run whose Stop fails returns Stop's error", err)
	}
}

var errStop = errors.New("stop")

type stopFails struct{ fakePort }

func (s *stopFails) Stop() error { s.calls = append(s.calls, "Stop"); return errStop }

func TestPassThroughDoesNotAllocateInItsLoop(t *testing.T) {
	f := &noAllocPort{blk: Block{RX: make([]uint32, 128), TX: make([]uint32, 128)}}
	cfg := DefaultConfig()
	if n := testing.AllocsPerRun(20, func() { _ = PassThrough(f, cfg, 100) }); n != 0 {
		t.Fatalf("%v allocations for 100 blocks, want 0", n)
	}
}

// noAllocPort is a Port that does nothing, to measure PassThrough alone.
type noAllocPort struct{ blk Block }

func (p *noAllocPort) Configure(Config) error { return nil }
func (p *noAllocPort) Start() error           { return nil }
func (p *noAllocPort) Take() (Block, error)   { return p.blk, nil }
func (p *noAllocPort) Release(Block) error    { return nil }
func (p *noAllocPort) Stop() error            { return nil }
func (p *noAllocPort) SampleRate() float64    { return 48000 }
