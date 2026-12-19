package dma

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// TinyGo's machine package drives SPI0 and SPI1 transmit through channels 0 and 1 (machine_rp2.go:115-116 of TinyGo 0.43: spi0DMAChannel =
// iota, spi1DMAChannel; machine_rp2_spi.go:280,283). Those numbers are the constants.
func TestTinyGoSPIChannelsAreZeroAndOne(t *testing.T) {
	if TinyGoSPI0 != 0 || TinyGoSPI1 != 1 {
		t.Errorf("TinyGoSPI0 = %d, TinyGoSPI1 = %d", TinyGoSPI0, TinyGoSPI1)
	}
}

// A reserved channel is not handed out: Claim moves past it, and a pair skips the couple it is in.
func TestReservedChannelsAreNeverClaimed(t *testing.T) {
	var a Allocator
	if err := a.Reserve(TinyGoSPI0); err != nil {
		t.Fatal(err)
	}
	if c, err := a.Claim(); err != nil || c != 1 {
		t.Errorf("claim after reserving 0: %d, %v; want 1", c, err)
	}
	var b Allocator
	if err := b.Reserve(TinyGoSPI0); err != nil {
		t.Fatal(err)
	}
	if p, err := b.ClaimPair(); err != nil || p.A != 2 || p.B != 3 {
		t.Errorf("pair after reserving 0: %d, %d, %v; want 2, 3", p.A, p.B, err)
	}
}

func TestBothSPIChannelsReservedLeaveTenForClaims(t *testing.T) {
	var a Allocator
	if a.Reserve(TinyGoSPI0) != nil || a.Reserve(TinyGoSPI1) != nil {
		t.Fatal("reserve failed")
	}
	if a.Free() != Channels-2 {
		t.Errorf("free %d, want %d", a.Free(), Channels-2)
	}
	if c, err := a.Claim(); err != nil || c != 2 {
		t.Errorf("first claim: %d, %v; want 2", c, err)
	}
}

// Without a reservation nothing changes: the first claim on a fresh chip is still channel 0 (what the audio ports and dmacopy rely on).
func TestClaimWithoutAReservationStillStartsAtZero(t *testing.T) {
	var a Allocator
	if c, _ := a.Claim(); c != 0 {
		t.Errorf("first claim %d", c)
	}
	var b Allocator
	if p, _ := b.ClaimPair(); p.A != 0 || p.B != 1 {
		t.Errorf("first pair %d, %d", p.A, p.B)
	}
}

// A channel somebody already claimed cannot be reserved, an invalid number is refused, and a reservation is the same bit as a claim: it is
// given back with Release, and reserving twice fails the second time.
func TestReserveRefusesTakenAndInvalidChannels(t *testing.T) {
	var a Allocator
	c, _ := a.Claim()
	if err := a.Reserve(c); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("reserve of a claimed channel: %v", err)
	}
	if err := a.Reserve(Channels); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("reserve of channel %d: %v", Channels, err)
	}
	if err := a.Reserve(None); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("reserve of None: %v", err)
	}
	if err := a.Reserve(5); err != nil || !a.Claimed(5) {
		t.Fatalf("reserve 5: %v, claimed %v", err, a.Claimed(5))
	}
	if err := a.Reserve(5); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("second reserve of 5: %v", err)
	}
	if err := a.Release(5); err != nil || a.Claimed(5) {
		t.Errorf("release of a reservation: %v, claimed %v", err, a.Claimed(5))
	}
}

func TestReserveAllocatesNothing(t *testing.T) {
	var a Allocator
	if n := testing.AllocsPerRun(100, func() { _ = a.Reserve(3); _ = a.Release(3) }); n != 0 {
		t.Errorf("%v allocations", n)
	}
}
