//go:build linux && !tinygo

package v4l2

import (
	"context"
	"errors"
	"fmt"
	"time"
	"unsafe"

	"golang.org/x/sys/unix"
)

// Capture reads path (a /dev/video* node or a /dev/v4l/by-path link) until ctx
// ends or the device fails, handing each MJPEG (or JPEG) buffer, unaltered, to
// sink. It is the real-kernel entry point of run. The error is ErrUnavailable
// when the device is missing, busy or not a capture board, and ctx's error when
// ctx ends.
func Capture(ctx context.Context, path string, cfg Config, sink Sink) error {
	if unsafe.Sizeof(uintptr(0)) != 8 {
		return fmt.Errorf("%w: the V4L2 reader supports 64-bit systems only", ErrUnavailable)
	}
	return run(ctx, sysKernel{}, path, cfg, sink)
}

// sysKernel is the Linux kernel through golang.org/x/sys/unix.
type sysKernel struct{}

func (sysKernel) Open(path string) (int, error) {
	return unix.Open(path, unix.O_RDWR|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
}

func (sysKernel) Close(fd int) error { return unix.Close(fd) }

// Ioctl is the pattern of internal/rig/hal/platform_linux.go: a raw ioctl on fd.
func (sysKernel) Ioctl(fd int, req uintptr, arg unsafe.Pointer) error {
	for {
		_, _, errno := unix.Syscall(unix.SYS_IOCTL, uintptr(fd), req, uintptr(arg))
		switch errno {
		case 0:
			return nil
		case unix.EINTR:
			continue
		}
		return errno
	}
}

func (sysKernel) Mmap(fd int, offset int64, length int) ([]byte, error) {
	return unix.Mmap(fd, offset, length, unix.PROT_READ, unix.MAP_SHARED)
}

func (sysKernel) Munmap(b []byte) error { return unix.Munmap(b) }

func (sysKernel) Poll(fd int, timeout time.Duration) (bool, error) {
	fds := []unix.PollFd{{Fd: int32(fd), Events: unix.POLLIN}}
	n, err := unix.Poll(fds, int(timeout.Milliseconds()))
	if err != nil {
		if errors.Is(err, unix.EINTR) {
			return false, nil
		}
		return false, err
	}
	if n == 0 {
		return false, nil
	}
	if fds[0].Revents&(unix.POLLERR|unix.POLLHUP|unix.POLLNVAL) != 0 && fds[0].Revents&unix.POLLIN == 0 {
		return false, unix.ENODEV
	}
	return fds[0].Revents&unix.POLLIN != 0, nil
}
