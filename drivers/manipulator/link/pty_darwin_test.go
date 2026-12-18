//go:build integration && darwin

package link

import (
	"os"
	"testing"
	"unsafe"

	"golang.org/x/sys/unix"
)

// ptyPair returns the two ends of a pseudo-terminal in raw mode: master is the host's end, slave the arm's. The line
// discipline would otherwise echo and translate bytes, which a serial link to a board does not.
func ptyPair(t testing.TB) (master, slave *os.File) {
	t.Helper()
	m, err := os.OpenFile("/dev/ptmx", os.O_RDWR, 0)
	if err != nil {
		t.Skipf("no pty here: %v", err)
	}
	fd := m.Fd()
	if _, _, e := unix.Syscall(unix.SYS_IOCTL, fd, unix.TIOCPTYGRANT, 0); e != 0 {
		t.Fatalf("TIOCPTYGRANT: %v", e)
	}
	if _, _, e := unix.Syscall(unix.SYS_IOCTL, fd, unix.TIOCPTYUNLK, 0); e != 0 {
		t.Fatalf("TIOCPTYUNLK: %v", e)
	}
	var name [128]byte
	if _, _, e := unix.Syscall(unix.SYS_IOCTL, fd, unix.TIOCPTYGNAME, uintptr(unsafe.Pointer(&name[0]))); e != 0 {
		t.Fatalf("TIOCPTYGNAME: %v", e)
	}
	path := ""
	for i, c := range name {
		if c == 0 {
			path = string(name[:i])
			break
		}
	}
	s, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	termios, err := unix.IoctlGetTermios(int(s.Fd()), unix.TIOCGETA)
	if err != nil {
		t.Fatal(err)
	}
	termios.Iflag &^= unix.IGNBRK | unix.BRKINT | unix.PARMRK | unix.ISTRIP | unix.INLCR | unix.IGNCR | unix.ICRNL | unix.IXON
	termios.Oflag &^= unix.OPOST
	termios.Lflag &^= unix.ECHO | unix.ECHONL | unix.ICANON | unix.ISIG | unix.IEXTEN
	termios.Cflag &^= unix.CSIZE | unix.PARENB
	termios.Cflag |= unix.CS8
	termios.Cc[unix.VMIN] = 1
	termios.Cc[unix.VTIME] = 0
	if err := unix.IoctlSetTermios(int(s.Fd()), unix.TIOCSETA, termios); err != nil {
		t.Fatal(err)
	}
	return m, s
}
