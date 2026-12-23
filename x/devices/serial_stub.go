//go:build !tinygo && !linux && !windows

package devices

// Stubs until the stub serial is implemented.

// StubSerial is the serial port of a platform that has no serial driver.
type StubSerial struct{}

func ListSerialPorts() ([]string, error) { return []string{}, nil }

func NewSerial(device string) (*StubSerial, error) { return &StubSerial{}, nil }

func NewSerialWithConfig(device string, config SerialConfig) (*StubSerial, error) {
	return &StubSerial{}, nil
}

func (*StubSerial) Read([]byte) (int, error)  { return 0, nil }
func (*StubSerial) Write([]byte) (int, error) { return 0, nil }
func (*StubSerial) Buffered() int             { return 0 }
func (*StubSerial) Close() error              { return nil }
