//go:build !tinygo && linux

package devices

import (
	"fmt"
	"os"
	"testing"
	"unsafe"

	"golang.org/x/sys/unix"
)

// openPty returns a pseudo-terminal: the master (kept open for the test) and the path of its slave, which a
// serial port is opened on exactly as a real /dev/ttyXXX would be.
func openPty(t *testing.T) (master *os.File, slave string) {
	t.Helper()
	m, err := os.OpenFile("/dev/ptmx", os.O_RDWR|unix.O_NOCTTY, 0)
	if err != nil {
		t.Skipf("no /dev/ptmx: %v", err)
	}
	t.Cleanup(func() { m.Close() })
	if err := unix.IoctlSetPointerInt(int(m.Fd()), unix.TIOCSPTLCK, 0); err != nil {
		t.Fatalf("unlock pty: %v", err)
	}
	n, err := unix.IoctlGetInt(int(m.Fd()), unix.TIOCGPTN)
	if err != nil {
		t.Fatalf("pty number: %v", err)
	}
	return m, fmt.Sprintf("/dev/pts/%d", n)
}

// Termios2 is the layout of the kernel's struct termios2; x/sys has no type for it, but its Termios is the same
// 44 bytes, so TCGETS2 can fill one.
func TestTermiosIsTheKernelsTermios2(t *testing.T) {
	if got := unsafe.Sizeof(unix.Termios{}); got != 0x2c {
		t.Fatalf("unix.Termios is %d bytes, termios2 is 44", got)
	}
}

// The port must really run at the rate asked for, read back from the tty by TCGETS2 (the rates the fpv rig
// uses: 115200, 400000 for CRSF, 420000 for ELRS, 921600). The legacy TCSETS call leaves the pty at 38400.
func TestLinuxSerialAppliesTheBaudRate(t *testing.T) {
	for _, baud := range []int{9600, 115200, 400000, 420000, 921600, 1000000} {
		t.Run(fmt.Sprint(baud), func(t *testing.T) {
			_, slave := openPty(t)
			s, err := NewSerialWithConfig(slave, SerialConfig{BaudRate: baud})
			if err != nil {
				t.Fatalf("NewSerialWithConfig: %v", err)
			}
			defer s.Close()

			tio, err := unix.IoctlGetTermios(int(s.File().Fd()), unix.TCGETS2)
			if err != nil {
				t.Fatalf("TCGETS2: %v", err)
			}
			if int(tio.Ospeed) != baud || int(tio.Ispeed) != baud {
				t.Errorf("baud %d: tty reports out %d, in %d", baud, tio.Ospeed, tio.Ispeed)
			}
		})
	}
}

// The line is 8N1 raw whatever the rate: no canonical mode, no echo, no signals.
func TestLinuxSerialIsRaw8N1(t *testing.T) {
	_, slave := openPty(t)
	s, err := NewSerialWithConfig(slave, SerialConfig{BaudRate: 420000})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	tio, err := unix.IoctlGetTermios(int(s.File().Fd()), unix.TCGETS2)
	if err != nil {
		t.Fatal(err)
	}
	if tio.Cflag&unix.CSIZE != unix.CS8 || tio.Cflag&(unix.PARENB|unix.CSTOPB) != 0 {
		t.Errorf("cflag %#x is not 8N1", tio.Cflag)
	}
	if tio.Lflag&(unix.ICANON|unix.ECHO|unix.ISIG) != 0 {
		t.Errorf("lflag %#x is not raw", tio.Lflag)
	}
}
