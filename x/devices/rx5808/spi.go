package rx5808

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"sync"

	"github.com/itohio/EasyRobot/x/devices"
)

// spiBus sends frames over a hardware SPI bus whose chip select is the receiver's latch.
type spiBus struct {
	bus      devices.SPI
	msbFirst bool

	mu  sync.Mutex
	buf [4]byte // the frame in transmission order; reused so ShiftOut allocates nothing
}

// NewSPI returns a Bus over a hardware SPI bus, mode 0, whose chip select is the receiver's latch. msbFirst
// says the bus sends each byte MSB first (a controller without an LSB-first mode); the bytes are then
// bit-reversed so the wire order is the same.
func NewSPI(bus devices.SPI, msbFirst bool) Bus {
	return &spiBus{bus: bus, msbFirst: msbFirst}
}

// ShiftOut sends the frame in one transfer. See spiFrame for the padding.
func (s *spiBus) ShiftOut(word uint32, n int) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	buf, size, err := spiFrame(word, n, s.msbFirst)
	if err != nil {
		return err
	}
	s.buf = buf
	return s.bus.Tx(s.buf[:size], nil)
}

// spiFrame packs a frame of 1 to 32 bits into bytes in transmission order for a bus that sends each byte LSB
// first. Whole-byte frames are sent as is. Other lengths are padded to 32 bits with the padding clocked first,
// so the frame's last bit is the last bit before the latch rises: the chip keeps the last 25 bits shifted in,
// so leading dummy bits fall out of its shift register (a 25-bit frame gets 7 leading zero bits). With
// msbFirst each byte is bit-reversed.
func spiFrame(word uint32, n int, msbFirst bool) (buf [4]byte, size int, err error) {
	if n < 1 || n > 32 {
		return buf, 0, fmt.Errorf("rx5808: %d bits, want 1 to 32: %w", n, devices.ErrInvalidSize)
	}
	word &= 1<<uint(n) - 1
	size = n / 8
	if n%8 != 0 {
		word <<= uint(32 - n)
		size = 4
	}
	binary.LittleEndian.PutUint32(buf[:], word)
	if msbFirst {
		for i := range buf {
			buf[i] = bits.Reverse8(buf[i])
		}
	}
	return buf, size, nil
}
