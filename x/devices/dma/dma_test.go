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
		f, s, err := a.ClaimPair()
		if err != nil || f != want[0] || s != want[1] {
			t.Fatalf("pair %v: got %d, %d, %v", want, f, s, err)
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
	if f, s, err := a.ClaimPair(); err == nil || f != None || s != None {
		t.Errorf("pair when full: %d, %d, %v", f, s, err)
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
	if f, s, err := a.ClaimPair(); err != nil || f != 2 || s != 3 {
		t.Fatalf("pair after channel 0: %d, %d, %v", f, s, err)
	}
	var b Allocator
	for k := Channel(0); k < Channels; k += 2 {
		b.claimed |= 1 << k
	}
	if b.Free() != 6 {
		t.Fatalf("free %d", b.Free())
	}
	if _, _, err := b.ClaimPair(); err == nil {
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
	f, s, _ := a.ClaimPair()
	if err := a.ReleasePair(f, s+1); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("a non-pair: %v", err)
	}
	if err := a.ReleasePair(f, s); err != nil {
		t.Fatal(err)
	}
	if err := a.ReleasePair(f, s); !errors.Is(err, devices.ErrInvalidState) {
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
