//go:build !tinygo && linux

package devices

import (
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"testing"
	"time"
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

// With a read timeout set, Read waits that long for data and then returns (0, nil): it neither spins nor
// blocks for good, which is what crsf/tx.Port asks of its reader.
func TestLinuxSerialReadTimesOutWithNoData(t *testing.T) {
	_, slave := openPty(t)
	s, err := NewSerialWithConfig(slave, SerialConfig{BaudRate: 420000})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.SetReadTimeout(80 * time.Millisecond); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 16)
	start := time.Now()
	n, err := s.Read(buf)
	el := time.Since(start)
	if n != 0 || err != nil {
		t.Fatalf("Read = %d, %v; want 0, nil", n, err)
	}
	if el < 60*time.Millisecond {
		t.Fatalf("Read returned after %v with no data, want it to wait about the 80ms timeout", el)
	}
	if el > 2*time.Second {
		t.Fatalf("Read took %v, want it to give up at the timeout", el)
	}
}

// Data that arrives inside the timeout ends the wait at once.
func TestLinuxSerialReadReturnsDataBeforeTheTimeout(t *testing.T) {
	master, slave := openPty(t)
	s, err := NewSerialWithConfig(slave, SerialConfig{BaudRate: 420000})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.SetReadTimeout(5 * time.Second); err != nil {
		t.Fatal(err)
	}
	go func() {
		time.Sleep(30 * time.Millisecond)
		master.Write([]byte{0xC8})
	}()
	buf := make([]byte, 16)
	start := time.Now()
	n, err := s.Read(buf)
	if err != nil || n != 1 || buf[0] != 0xC8 {
		t.Fatalf("Read = %d, %v, %#x; want the one byte 0xC8", n, err, buf[0])
	}
	if el := time.Since(start); el > 2*time.Second {
		t.Fatalf("Read took %v for data that arrived after 30ms", el)
	}
}

// A zero timeout keeps the old behaviour (Read returns at once), and a negative one is refused.
func TestLinuxSerialZeroTimeoutReturnsAtOnceAndNegativeIsRefused(t *testing.T) {
	_, slave := openPty(t)
	s, err := NewSerialWithConfig(slave, SerialConfig{BaudRate: 115200})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.SetReadTimeout(-time.Second); !errors.Is(err, ErrInvalidValue) {
		t.Fatalf("SetReadTimeout(-1s) = %v, want ErrInvalidValue", err)
	}
	if err := s.SetReadTimeout(0); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	if n, err := s.Read(make([]byte, 4)); n != 0 || err != nil {
		t.Fatalf("Read = %d, %v; want 0, nil", n, err)
	}
	if el := time.Since(start); el > 50*time.Millisecond {
		t.Fatalf("a zero-timeout Read took %v", el)
	}
}

// *LinuxSerial has the method set of crsf/tx.Port (io.ReadWriter and SetReadTimeout), the contract of the
// ELRS module driver's port; it is spelled out here so x/devices needs no import of crsf/tx.
var _ interface {
	io.ReadWriter
	SetReadTimeout(d time.Duration) error
} = (*LinuxSerial)(nil)

// ListSerialPorts lists character devices (every real /dev/tty* is one) and the plain files that stand in for them, and
// leaves out directories, symlinks to directories, loops and sockets.
func TestListSerialPortsListsCharacterDevices(t *testing.T) {
	dir := t.TempDir()
	mk := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	mk(os.Symlink("/dev/null", dir+"/ttyUSB0"))  // a character device, through a symlink as /dev/serial/by-id are
	mk(os.WriteFile(dir+"/ttyUSB1", nil, 0o600)) // a plain file
	mk(os.Mkdir(dir+"/ttyUSB2", 0o700))          // a directory
	mk(os.Symlink(dir+"/ttyUSB2", dir+"/ttyUSB3"))
	mk(os.Symlink(dir+"/ttyUSB4", dir+"/ttyUSB4")) // a loop
	ln, err := net.Listen("unix", dir+"/ttyUSB5")  // a socket
	mk(err)
	defer ln.Close()

	got, err := listSerialPorts([]string{dir + "/ttyUSB*", dir + "/ttyUSB[01]"}) // the second pattern repeats two matches
	if err != nil {
		t.Fatal(err)
	}
	want := []string{dir + "/ttyUSB0", dir + "/ttyUSB1"}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("listSerialPorts = %v, want %v", got, want)
	}
}
