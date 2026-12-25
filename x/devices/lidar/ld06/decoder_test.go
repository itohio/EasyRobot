package ld06

import (
	"context"
	"math"
	"testing"
	"time"

	mat "github.com/itohio/EasyRobot/x/math/mat"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

type stubSerial struct {
	data []byte
	pos  int
}

func (s *stubSerial) Read(p []byte) (int, error) {
	if s.pos >= len(s.data) {
		time.Sleep(5 * time.Millisecond)
		return 0, nil
	}
	n := copy(p, s.data[s.pos:])
	s.pos += n
	return n, nil
}

func (s *stubSerial) Write(p []byte) (int, error) { return len(p), nil }
func (s *stubSerial) Buffered() int               { return 0 }

func TestCRC8(t *testing.T) {
	// Test CRC8 calculation
	b := []byte{0x54, 0x01, 0x00, 0x00}
	crc := crc8(b)
	if crc == 0 {
		t.Fatal("CRC should not be zero")
	}

	// Test that CRC validates correctly
	packet := append(b, crc)
	if crc8(packet[:len(packet)-1]) != packet[len(packet)-1] {
		t.Fatal("CRC validation failed")
	}
}

// A sensor turning at 10 Hz (3600 degrees per second) sends 12-point packets whose angles advance 9.6 degrees each (12
// points at 4500 a second) and span 8.8 degrees from the first point to the last. Packet k covers 9.6k to 9.6k+8.8
// degrees; packet 37 ends at 364 degrees, i.e. 4.0 after the wrap, and completes the rotation: 38 packets, 456 points.
func TestParseAndAssembleFullRotation(t *testing.T) {
	defer deadline(t)()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	ser := &stubSerial{}
	dev := New(ctx, ser, nil, 0, 3600) // no motor, no target points

	var stream []byte
	for k := 0; k < 38; k++ {
		dist := make([]uint16, 12)
		conf := make([]uint8, 12)
		for i := range dist {
			dist[i] = uint16(1000 + 10*k + i)
			conf[i] = 200
		}
		stream = append(stream, BuildMeasurementPacket(3600, 9.6*float64(k), 9.6*float64(k)+8.8, dist, conf)...)
	}
	ser.data = stream

	scanReceived := make(chan bool, 1)
	dev.OnRead(func(m matTypes.Matrix) {
		if m.Cols() > 0 {
			scanReceived <- true
		}
	})

	_ = dev.Configure(false)

	select {
	case <-scanReceived:
		dst := mat.New(2, 600)
		n := dev.Read(dst)
		if n != 456 {
			t.Fatalf("expected 456 points, got %d", n)
		}
		// distance of point 12k+i is 1000+10k+i; the angle of point 12k+i is 9.6k + 0.8i (mod 360)
		for k := 0; k < 38; k++ {
			for i := 0; i < 12; i++ {
				j := 12*k + i
				wantAng := math.Mod(9.6*float64(k)+0.8*float64(i), 360)
				if dst[0][j] != float32(1000+10*k+i) || math.Abs(float64(dst[1][j])-wantAng) > 0.02 {
					t.Fatalf("point %d: distance %g angle %g, want %d and %g", j, dst[0][j], dst[1][j], 1000+10*k+i, wantAng)
				}
			}
		}
	case <-time.After(3 * time.Second):
		t.Fatal("timeout waiting for scan")
	}
}
