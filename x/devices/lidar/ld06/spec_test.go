package ld06

import (
	"context"
	"math"
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

// The LD06 packet as the manufacturer specifies it (LD06 Development manual v1.0, LDROBOT, section 3):
//
//	54 | VerLen | speed (deg/s, u16) | start angle (0.01 deg, u16) | 12 x (distance mm u16, confidence u8) |
//	end angle (0.01 deg, u16) | timestamp (ms, u16) | CRC8
//
// VerLen: the first three bits are reserved, the last five are the number of points (fixed 12), so a packet starts 54 2C.
// The angle of point i is start + (end - start) / (len - 1) * i, with end taken past 360 when the packet crosses 0.
// CRC8: table lookup, polynomial 0x4D, initial value 0, over every byte before the CRC.

// manualPacket is the example packet printed in section 3.3 of the manual, verbatim.
var manualPacket = []byte{
	0x54, 0x2C, 0x68, 0x08, 0xAB, 0x7E,
	0xE0, 0x00, 0xE4, 0xDC, 0x00, 0xE2, 0xD9, 0x00, 0xE5, 0xD5, 0x00, 0xE3, 0xD3, 0x00, 0xE4, 0xD0, 0x00, 0xE9,
	0xCD, 0x00, 0xE4, 0xCA, 0x00, 0xE2, 0xC7, 0x00, 0xE9, 0xC5, 0x00, 0xE5, 0xC2, 0x00, 0xE5, 0xC0, 0x00, 0xE5,
	0xBE, 0x82, 0x3A, 0x1A, 0x50,
}

// bitwiseCRC8 is the CRC-8 with polynomial 0x4D, initial value 0, most significant bit first, computed bit by bit.
func bitwiseCRC8(b []byte) uint8 {
	var crc uint8
	for _, v := range b {
		crc ^= v
		for range 8 {
			if crc&0x80 != 0 {
				crc = crc<<1 ^ 0x4D
			} else {
				crc <<= 1
			}
		}
	}
	return crc
}

// The CRC of the manual's example is the 0x50 it prints, and the lookup table is the polynomial 0x4D CRC for every byte
// value (not 0x31, as the source comment says).
func TestCRC8MatchesTheManual(t *testing.T) {
	defer deadline(t)()
	if got := crc8(manualPacket[:len(manualPacket)-1]); got != 0x50 {
		t.Errorf("crc8 of the manual's example = %#02x, want 0x50", got)
	}
	for v := 0; v < 256; v++ {
		if got, want := crc8([]byte{byte(v)}), bitwiseCRC8([]byte{byte(v)}); got != want {
			t.Fatalf("crc8 table[%#02x] = %#02x, want %#02x (polynomial 0x4D)", v, got, want)
		}
	}
}

// specPacket builds a packet by the manual's layout: 12 points of dist0+10*i mm and confidence 200+i, angles in 0.01 deg.
func specPacket(speedDegPerSec, startCenti, endCenti uint16, dist0 uint16) []byte {
	b := []byte{0x54, 0x2C, byte(speedDegPerSec), byte(speedDegPerSec >> 8), byte(startCenti), byte(startCenti >> 8)}
	for i := 0; i < 12; i++ {
		d := dist0 + 10*uint16(i)
		b = append(b, byte(d), byte(d>>8), byte(200+i))
	}
	b = append(b, byte(endCenti), byte(endCenti>>8), 0x3A, 0x1A)
	return append(b, bitwiseCRC8(b))
}

// decodeOne feeds one packet to a fresh Device's parser and returns the bytes it consumed and the (distance, angle) it stored.
func decodeOne(t *testing.T, packet []byte) (consumed int, dist, ang []float32) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	d := New(ctx, &stubSerial{}, nil, 0, 3600)
	d.buf = append(d.buf, packet...)
	consumed = d.consumeOnePacket()
	return consumed, append([]float32(nil), d.mat2xN[0][:d.writeIdx]...), append([]float32(nil), d.mat2xN[1][:d.writeIdx]...)
}

// A packet from the device starts 54 2C: VerLen 0x2C is 12 points, the first three bits reserved. Taking the whole byte
// as the count (44) makes a 143-byte packet that never arrives.
func TestDecodeReadsTheLengthFromTheLowFiveBitsOfVerLen(t *testing.T) {
	defer deadline(t)()
	packet := specPacket(3600, 1000, 1880, 500) // 10.00 deg to 18.80 deg
	consumed, dist, ang := decodeOne(t, packet)
	if consumed != len(packet) || len(dist) != 12 {
		t.Fatalf("consumed %d of %d bytes, %d points, want the whole packet and 12 points", consumed, len(packet), len(dist))
	}
	for i := range dist {
		if dist[i] != float32(500+10*i) {
			t.Errorf("distance[%d] = %g, want %d", i, dist[i], 500+10*i)
		}
		if want := 10 + 0.8*float64(i); math.Abs(float64(ang[i])-want) > 1e-3 {
			t.Errorf("angle[%d] = %g, want %g", i, ang[i], want)
		}
	}
}

// The start and end angle are unsigned 0.01 degree counts, so 0 to 359.99: 330.00 degrees is 33000, which as a signed
// 16-bit value is -32536 and read as 39.2 degrees: the last 32 degrees of every rotation land in the wrong place.
func TestDecodeAnglesAbove327Degrees(t *testing.T) {
	defer deadline(t)()
	packet := specPacket(3600, 33000, 33880, 500) // 330.00 deg to 338.80 deg
	_, _, ang := decodeOne(t, packet)
	if len(ang) != 12 {
		t.Fatalf("%d points decoded, want 12", len(ang))
	}
	for i := range ang {
		if want := 330 + 0.8*float64(i); math.Abs(float64(ang[i])-want) > 1e-3 {
			t.Errorf("angle[%d] = %g, want %g", i, ang[i], want)
		}
	}
}

// Radar speed is in degrees per second. At 10 turns a second it is 3600, and 12 points (12/4500 s of the sensor's 4500
// samples a second) span 9.6 degrees: a packet with an 8.8 degree start-to-end span is valid. Read as 0.01 Hz units
// the limit on the span is 0.14 degrees and every packet of a running sensor is dropped.
func TestDecodeAcceptsTheSpanOfARunningSensor(t *testing.T) {
	defer deadline(t)()
	packet := specPacket(3600, 5000, 5880, 500) // 50.00 deg to 58.80 deg at 3600 deg/s
	consumed, dist, _ := decodeOne(t, packet)
	if consumed != len(packet) || len(dist) != 12 {
		t.Fatalf("consumed %d of %d bytes, %d points, want the packet decoded", consumed, len(packet), len(dist))
	}
}

// A packet that crosses 0 degrees interpolates through the wrap: 355.00 to 3.80 is 8.8 degrees, points at 355, 355.8 ...
func TestDecodeAcrossZero(t *testing.T) {
	defer deadline(t)()
	packet := specPacket(3600, 35500, 380, 500)
	_, _, ang := decodeOne(t, packet)
	if len(ang) != 12 {
		t.Fatalf("%d points decoded, want 12", len(ang))
	}
	for i := range ang {
		want := math.Mod(355+0.8*float64(i), 360)
		if math.Abs(float64(ang[i])-want) > 1e-3 {
			t.Errorf("angle[%d] = %g, want %g", i, ang[i], want)
		}
	}
}

// rotation streams whole packets of a sensor turning at hz, starting at startDeg, until n packets, and returns the
// number of scans the device emitted and the number of points in each.
func rotation(t *testing.T, hz float64, startDeg float64, packets int) (scans []int) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	d := New(ctx, &stubSerial{}, nil, 0, 3600)
	d.OnRead(func(m matTypes.Matrix) { scans = append(scans, m.Cols()) })
	speed := hz * 360
	perPacket := speed * 12 / 4500 // degrees turned while 12 points are taken
	deg := startDeg
	for p := 0; p < packets; p++ {
		start := math.Mod(deg, 360)
		end := math.Mod(deg+perPacket*11/12, 360)
		d.buf = append(d.buf[:0], specPacket(uint16(speed), uint16(math.Round(start*100)), uint16(math.Round(end*100)), 500)...)
		d.consumeOnePacket()
		deg += perPacket
	}
	return scans
}

// A rotation is complete when the angle wraps past 360: whatever the speed. The wrap is seen as the end angle dropping
// by 360 minus one packet's step (about 9.6 degrees at 10 Hz), which is more than 350 only below 10.4 Hz.
func TestAFullRotationIsEmittedAtAnySpeed(t *testing.T) {
	defer deadline(t)()
	for _, hz := range []float64{5, 8, 10, 11, 12} {
		packets := int(math.Ceil(3*360/(hz*360*12/4500))) + 2 // three turns
		scans := rotation(t, hz, 20, packets)
		if len(scans) < 2 {
			t.Errorf("%g Hz: %d scans emitted over three turns, want at least 2", hz, len(scans))
		}
	}
}
