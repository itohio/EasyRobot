package devices

import (
	"io"
	"sync/atomic"
	"time"
)

// ByteSerial is what a TinyGo serial port offers: machine.Serial on a chip with
// USB CDC (the machine.Serialer type) and machine.UART both have these methods.
// Neither has a blocking Read: USB CDC's Read returns (0, nil) when nothing is
// buffered.
type ByteSerial interface {
	io.Writer

	// ReadByte returns the next buffered byte, or an error when there is none.
	ReadByte() (byte, error)
	// Buffered returns the number of bytes waiting in the receive buffer.
	Buffered() int
}

// PollEvery is how long Read sleeps between looks at an empty port. The sleep
// yields to TinyGo's cooperative scheduler, so other goroutines (the control
// loop) run while a Read waits; a busy loop would starve them. A byte at
// 115200 baud takes about 87 µs, so 1 ms is a few bytes of the port's own
// receive buffer, which is the most a wait can add to the latency.
const PollEvery = time.Millisecond

// BlockingSerial is a port as a blocking io.ReadWriteCloser: Read waits until
// at least one byte is buffered, and returns io.EOF once the port is closed.
// It adds no allocation per Read.
type BlockingSerial struct {
	port   ByteSerial
	closed atomic.Bool
}

var _ io.ReadWriteCloser = (*BlockingSerial)(nil)

// NewBlockingSerial wraps port.
func NewBlockingSerial(port ByteSerial) *BlockingSerial {
	return &BlockingSerial{port: port}
}

// Read implements io.Reader. It blocks while the port is empty, polling every
// PollEvery, and returns the bytes that are buffered at that moment, up to
// len(p). A Read of an empty p returns (0, nil) at once.
func (s *BlockingSerial) Read(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	for {
		if s.closed.Load() {
			return 0, io.EOF
		}
		n := 0
		for n < len(p) && s.port.Buffered() > 0 {
			b, err := s.port.ReadByte()
			if err != nil {
				break
			}
			p[n] = b
			n++
		}
		if n > 0 {
			return n, nil
		}
		time.Sleep(PollEvery)
	}
}

// Write implements io.Writer.
func (s *BlockingSerial) Write(p []byte) (int, error) { return s.port.Write(p) }

// Close implements io.Closer: a Read that is waiting returns io.EOF at its next
// poll. The port itself stays open; machine.Serial has no Close.
func (s *BlockingSerial) Close() error {
	s.closed.Store(true)
	return nil
}
