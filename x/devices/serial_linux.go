//go:build !tinygo && linux

package devices

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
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

// baudRateToConstant converts a baud rate to the corresponding termios constant.
func baudRateToConstant(baud int) uint32 {
	switch baud {
	case 50:
		return unix.B50
	case 75:
		return unix.B75
	case 110:
		return unix.B110
	case 134:
		return unix.B134
	case 150:
		return unix.B150
	case 200:
		return unix.B200
	case 300:
		return unix.B300
	case 600:
		return unix.B600
	case 1200:
		return unix.B1200
	case 1800:
		return unix.B1800
	case 2400:
		return unix.B2400
	case 4800:
		return unix.B4800
	case 9600:
		return unix.B9600
	case 19200:
		return unix.B19200
	case 38400:
		return unix.B38400
	case 57600:
		return unix.B57600
	case 115200:
		return unix.B115200
	case 230400:
		return unix.B230400
	case 460800:
		return unix.B460800
	case 500000:
		return unix.B500000
	case 576000:
		return unix.B576000
	case 921600:
		return unix.B921600
	case 1000000:
		return unix.B1000000
	case 1152000:
		return unix.B1152000
	case 1500000:
		return unix.B1500000
	case 2000000:
		return unix.B2000000
	case 2500000:
		return unix.B2500000
	case 3000000:
		return unix.B3000000
	case 3500000:
		return unix.B3500000
	case 4000000:
		return unix.B4000000
	default:
		return 0
	}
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

// serialPortPatterns are the device name patterns ListSerialPorts looks for.
var serialPortPatterns = []string{
	"/dev/ttyUSB*", // USB-to-serial adapters
	"/dev/ttyACM*", // USB CDC ACM devices
	"/dev/ttyS*",   // Serial ports
	"/dev/ttyAMA*", // Primary UART (Raspberry Pi)
}

// ListSerialPorts enumerates serial ports on Linux/Unix by checking /dev/tty* devices.
func ListSerialPorts() ([]string, error) {
	return listSerialPorts(serialPortPatterns)
}

// listSerialPorts returns the sorted, distinct paths matching patterns.
func listSerialPorts(patterns []string) ([]string, error) {
	ports := make([]string, 0)
	seen := make(map[string]bool)

	for _, pattern := range patterns {
		matches, err := filepath.Glob(pattern)
		if err != nil {
			continue
		}
		for _, match := range matches {
			// Check if it's actually accessible (os.Stat follows symlinks; a loop fails here)
			info, err := os.Stat(match)
			if err != nil {
				continue
			}
			// Real ports are character devices; plain files stand in for them in tests and on some systems.
			// Directories (and symlinks to them), sockets and pipes are skipped.
			if mode := info.Mode(); !mode.IsRegular() && mode&os.ModeCharDevice == 0 {
				continue
			}
			if !seen[match] {
				ports = append(ports, match)
				seen[match] = true
			}
		}
	}

	sort.Strings(ports)
	return ports, nil
}
