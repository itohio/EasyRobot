//go:build !tinygo && linux

package devices

import (
	"fmt"
	"os"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

	"golang.org/x/sys/unix"
)

// LinuxSerial implements Serial interface using Linux serial port.
type LinuxSerial struct {
	file   *os.File
	config SerialConfig

	readTimeout atomic.Int64 // time.Duration; see SetReadTimeout
}

// NewSerial creates a new Serial interface for Linux.
// Common Linux serial devices:
//   - /dev/ttyUSB0, /dev/ttyUSB1, etc. - USB-to-serial adapters
//   - /dev/ttyAMA0 - Primary UART (on Raspberry Pi, GPIO 14/15)
//   - /dev/ttyS0 - Serial port (on Raspberry Pi, Mini UART)
//   - /dev/serial0 - Symlink to primary UART (on Raspberry Pi)
func NewSerial(device string) (*LinuxSerial, error) {
	return NewSerialWithConfig(device, DefaultSerialConfig())
}

// NewSerialWithConfig creates a new Serial interface with custom configuration.
func NewSerialWithConfig(device string, config SerialConfig) (*LinuxSerial, error) {
	file, err := os.OpenFile(device, os.O_RDWR|syscall.O_NOCTTY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil, fmt.Errorf("failed to open serial device %s: %w (ensure user is in dialout group)", device, err)
	}

	// Set to blocking mode (clear O_NONBLOCK flag)
	flags, _, errno := syscall.Syscall(syscall.SYS_FCNTL, file.Fd(), syscall.F_GETFL, 0)
	if errno != 0 {
		file.Close()
		return nil, fmt.Errorf("failed to get file flags: %v", errno)
	}
	flags &^= syscall.O_NONBLOCK
	_, _, errno = syscall.Syscall(syscall.SYS_FCNTL, file.Fd(), syscall.F_SETFL, flags)
	if errno != 0 {
		file.Close()
		return nil, fmt.Errorf("failed to set blocking mode: %v", errno)
	}

	// Configure serial port parameters using termios
	// TCGETS2/TCSETS2 (struct termios2) carry the speeds; the legacy TCGETS/TCSETS ignore c_ispeed and
	// c_ospeed, so only the Bxxx bits in c_cflag would count. x/sys has no Termios2 type, but its Termios has the
	// same 44-byte layout on Linux (checked by a test).
	termios, err := unix.IoctlGetTermios(int(file.Fd()), unix.TCGETS2)
	if err != nil {
		file.Close()
		return nil, fmt.Errorf("failed to get termios: %w", err)
	}

	// Set baud rate
	baudRate := config.BaudRate
	if baudRate == 0 {
		baudRate = 115200 // Default if not set
	}
	baudConst := baudRateToConstant(baudRate)
	// Clear the old rate flags (output and input), then name the rate: a Bxxx constant for the standard
	// rates, BOTHER with the exact speed for any other.
	termios.Cflag &^= unix.CBAUD | unix.CIBAUD
	if baudConst == 0 {
		termios.Cflag |= unix.BOTHER
	} else {
		termios.Cflag |= baudConst
	}
	termios.Ispeed = uint32(baudRate)
	termios.Ospeed = uint32(baudRate)

	// Set 8N1 (8 data bits, no parity, 1 stop bit)
	termios.Cflag &^= unix.CSIZE | unix.PARENB | unix.CSTOPB
	termios.Cflag |= unix.CS8
	termios.Cflag |= unix.CREAD | unix.CLOCAL // Enable receiver, ignore modem control lines

	// Disable canonical mode and echo
	termios.Lflag &^= unix.ICANON | unix.ECHO | unix.ECHOE | unix.ISIG

	// Set minimum characters and timeout
	termios.Cc[unix.VMIN] = 0
	termios.Cc[unix.VTIME] = 0

	if err := unix.IoctlSetTermios(int(file.Fd()), unix.TCSETS2, termios); err != nil {
		file.Close()
		return nil, fmt.Errorf("failed to set termios: %w", err)
	}

	return &LinuxSerial{
		file:   file,
		config: config,
	}, nil
}

// SetReadTimeout sets how long Read waits for data. With d > 0 a Read that finds nothing waits up to d (at
// millisecond granularity, rounded up) and then returns (0, nil); data arriving earlier ends the wait. With
// d == 0, the default, Read returns at once when nothing is waiting. A negative d is refused with
// ErrInvalidValue. This is what crsf/tx.Port asks of a port. It may be called while another goroutine reads;
// the next Read uses the new value.
func (s *LinuxSerial) SetReadTimeout(d time.Duration) error {
	if d < 0 {
		return fmt.Errorf("serial read timeout %v: %w", d, ErrInvalidValue)
	}
	s.readTimeout.Store(int64(d))
	return nil
}

// Read reads data from the serial port. With a read timeout (SetReadTimeout) it waits for data up to that
// long and returns (0, nil) when none came.
// On Linux, os.File.Read() can incorrectly return EOF for serial ports.
// We use syscall.Read directly to avoid this issue.
func (s *LinuxSerial) Read(p []byte) (n int, err error) {
	if len(p) == 0 {
		return 0, nil
	}
	if d := time.Duration(s.readTimeout.Load()); d > 0 {
		fds := [1]unix.PollFd{{Fd: int32(s.file.Fd()), Events: unix.POLLIN}}
		ready, err := unix.Poll(fds[:], int((d+time.Millisecond-1)/time.Millisecond))
		if err == unix.EINTR {
			return 0, nil
		}
		if err != nil {
			return 0, err
		}
		if ready == 0 {
			return 0, nil
		}
	}
	n, err = syscall.Read(int(s.file.Fd()), p)
	if err != nil {
		// syscall.Read returns syscall.Errno, convert to error
		if err == syscall.EAGAIN || err == syscall.EWOULDBLOCK {
			// No data available, return 0, nil (not an error)
			return 0, nil
		}
		return n, err
	}
	if n == 0 {
		// No data read, but not an error
		return 0, nil
	}
	return n, nil
}

// Write writes data to the serial port.
func (s *LinuxSerial) Write(p []byte) (n int, err error) {
	return s.file.Write(p)
}

// Buffered returns the number of bytes currently in the receive buffer.
// Only works if EnableBuffering was set to true in the configuration.
// Returns 0 if buffering is disabled (default) to avoid issues with devices
// like Arduino that expect immediate, unbuffered communication.
func (s *LinuxSerial) Buffered() int {
	if !s.config.EnableBuffering {
		return 0
	}

	const FIONREAD = 0x541B
	var n int32
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, s.file.Fd(), FIONREAD, uintptr(unsafe.Pointer(&n)))
	if errno != 0 {
		return 0
	}
	return int(n)
}

// Close closes the serial port.
func (s *LinuxSerial) Close() error {
	return s.file.Close()
}

// File returns the underlying *os.File.
func (s *LinuxSerial) File() *os.File {
	return s.file
}
