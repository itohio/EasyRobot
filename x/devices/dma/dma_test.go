package dma

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// The first two pairs on a fresh chip are 0,1 and 2,3, in that order: the order the i2s port's TX and RX ping-pongs are numbered in.
func TestPairsComeInChainOrderFromZero(t *testing.T) {
	var a Allocator
	for _, want := range [][2]Channel{{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {10, 11}} {
		p, err := a.ClaimPair()
		if err != nil || p.A != want[0] || p.B != want[1] {
			t.Fatalf("pair %v: got %d, %d, %v", want, p.A, p.B, err)
		}
	}
	if a.Free() != 0 {
		t.Errorf("%d free after six pairs", a.Free())
	}
}

func TestExhaustionFailsWithoutChangingAnything(t *testing.T) {
	var a Allocator
	for range Channels {
		if _, err := a.Claim(); err != nil {
			t.Fatal(err)
		}
	}
	if c, err := a.Claim(); err == nil || c != None || !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("13th claim: %d, %v", c, err)
	}
	if p, err := a.ClaimPair(); err == nil || p.A != None || p.B != None {
		t.Errorf("pair when full: %d, %d, %v", p.A, p.B, err)
	}
	if a.Free() != 0 {
		t.Errorf("free %d", a.Free())
	}
}

// A pair needs both channels of an even-aligned couple: with channel 0 claimed alone the next pair is 2,3, and with one channel of every
// couple claimed there is no pair although six are free.
func TestPairSkipsACoupleWithOneChannelTaken(t *testing.T) {
	var a Allocator
	c, _ := a.Claim()
	if c != 0 {
		t.Fatalf("first single claim is %d", c)
	}
	if p, err := a.ClaimPair(); err != nil || p.A != 2 || p.B != 3 {
		t.Fatalf("pair after channel 0: %d, %d, %v", p.A, p.B, err)
	}
	var b Allocator
	for k := Channel(0); k < Channels; k += 2 {
		b.claimed |= 1 << k
	}
	if b.Free() != 6 {
		t.Fatalf("free %d", b.Free())
	}
	if _, err := b.ClaimPair(); err == nil {
		t.Error("a pair was found with one channel of every couple claimed")
	}
	if c, err := b.Claim(); err != nil || c != 1 {
		t.Errorf("single claim there: %d, %v", c, err)
	}
}

func TestDoubleReleaseAndReleaseOfAnUnclaimedChannelFail(t *testing.T) {
	var a Allocator
	c, _ := a.Claim()
	if err := a.Release(c); err != nil {
		t.Fatal(err)
	}
	if err := a.Release(c); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("double release: %v", err)
	}
	if err := a.Release(5); err == nil {
		t.Error("release of a never-claimed channel succeeded")
	}
	if err := a.Release(None); err == nil {
		t.Error("release of None succeeded")
	}
	p, _ := a.ClaimPair()
	if err := a.ReleasePair(Pair{p.A, p.B + 1}); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("a non-pair: %v", err)
	}
	if err := a.ReleasePair(p); err != nil {
		t.Fatal(err)
	}
	if err := a.ReleasePair(p); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("double pair release: %v", err)
	}
	if a.Free() != Channels {
		t.Errorf("free %d, want all", a.Free())
	}
}

// A released channel is claimed again, lowest first: claim 0..3, release 1 and 0, the next claims are 0 then 1.
func TestReleasedChannelsAreClaimedAgainLowestFirst(t *testing.T) {
	var a Allocator
	for range 4 {
		a.Claim()
	}
	a.Release(1)
	a.Release(0)
	for _, want := range []Channel{0, 1, 4} {
		if c, err := a.Claim(); err != nil || c != want {
			t.Fatalf("got %d, %v, want %d", c, err, want)
		}
	}
	if !a.Claimed(4) || a.Claimed(5) || a.Claimed(None) {
		t.Error("Claimed")
	}
}

// The enable word is changed one channel's bit at a time: whatever other devices had enabled stays.
func TestInterruptEnableIsAReadModifyWriteOfOneBit(t *testing.T) {
	const others = 1<<0 | 1<<5 | 1<<11 // channels of other devices
	for c := Channel(0); c < Channels; c++ {
		on := withEnabled(others, c)
		if on != others|1<<c {
			t.Errorf("enable %d: %#x", c, on)
		}
		if off := withDisabled(on, c); off != others&^(1<<c) {
			t.Errorf("disable %d: %#x", c, off)
		}
		if withDisabled(others, c)|1<<c != others|1<<c {
			t.Errorf("disable %d changed another bit", c)
		}
	}
	if withEnabled(withEnabled(0, 2), 2) != 1<<2 || withDisabled(0, 3) != 0 {
		t.Error("enable twice or disable of a clear bit changed something")
	}
}

// The interrupt reaches the handler of each channel that completed, with that channel, lowest first, and no other; a bit with no handler is
// dropped; a removed handler is not called.
func TestDispatchReachesTheRightHandlers(t *testing.T) {
	var d Dispatcher
	var got []Channel
	rec := func(c Channel) { got = append(got, c) }
	if before := d.Set(2, rec); before != 0 {
		t.Fatalf("before %d", before)
	}
	if before := d.Set(3, rec); before != 1 {
		t.Fatalf("before %d", before)
	}
	d.Set(7, rec)
	d.Dispatch(1<<3 | 1<<2 | 1<<9) // 9 has no handler
	if len(got) != 2 || got[0] != 2 || got[1] != 3 {
		t.Errorf("handlers called for %v, want [2 3]", got)
	}
	got = nil
	d.Dispatch(0)
	d.Dispatch(1 << 5)
	if len(got) != 0 {
		t.Errorf("called for %v", got)
	}
	d.Set(3, nil)
	d.Dispatch(1<<2 | 1<<3 | 1<<7)
	if len(got) != 2 || got[0] != 2 || got[1] != 7 || d.count != 2 {
		t.Errorf("after removing 3: %v, count %d", got, d.count)
	}
	// replacing a handler does not change the count
	d.Set(2, func(Channel) {})
	if d.count != 2 {
		t.Errorf("count %d after a replace", d.count)
	}
	// all twelve
	got = nil
	for c := Channel(0); c < Channels; c++ {
		d.Set(c, rec)
	}
	d.Dispatch(1<<Channels - 1)
	if len(got) != Channels {
		t.Fatalf("%d handlers called", len(got))
	}
	for i, c := range got {
		if int(c) != i {
			t.Fatalf("order %v", got)
		}
	}
}

// A channel is busy when bit 24 of its control word is set and no other bit matters.
func TestBusyIsBit24OfTheControlWord(t *testing.T) {
	for ctrl, want := range map[uint32]bool{0: false, 1 << 24: true, 1<<24 | 1: true, 1<<23 | 1<<25: false, 0xFEFFFFFF: false, 0xFFFFFFFF: true} {
		if got := Busy(ctrl); got != want {
			t.Errorf("ctrl %08x: busy = %v, want %v", ctrl, got, want)
		}
	}
}

func TestPairMaskIsTheTwoChannelBits(t *testing.T) {
	for _, c := range []struct {
		p    Pair
		want uint32
	}{{Pair{0, 1}, 0b11}, {Pair{2, 3}, 0b1100}, {Pair{10, 11}, 3 << 10}} {
		if !c.p.Valid() || c.p.Mask() != c.want {
			t.Errorf("%v: valid %v mask %#b, want %#b", c.p, c.p.Valid(), c.p.Mask(), c.want)
		}
	}
	for _, p := range []Pair{{1, 2}, {0, 2}, {2, 2}, {None, None}, {11, 12}} {
		if p.Valid() {
			t.Errorf("%v is valid", p)
		}
	}
}
