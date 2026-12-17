package devices

import "io"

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

// BlockingSerial is a port as a blocking io.ReadWriteCloser.
type BlockingSerial struct {
	port ByteSerial
}

var _ io.ReadWriteCloser = (*BlockingSerial)(nil)

// NewBlockingSerial wraps port.
func NewBlockingSerial(port ByteSerial) *BlockingSerial {
	return &BlockingSerial{port: port}
}

// Read implements io.Reader.
func (s *BlockingSerial) Read(p []byte) (int, error) {
	n := 0
	for n < len(p) && s.port.Buffered() > 0 {
		b, err := s.port.ReadByte()
		if err != nil {
			break
		}
		p[n] = b
		n++
	}
	return n, nil
}

// Write implements io.Writer.
func (s *BlockingSerial) Write(p []byte) (int, error) { return s.port.Write(p) }

// Close implements io.Closer.
func (s *BlockingSerial) Close() error { return nil }
