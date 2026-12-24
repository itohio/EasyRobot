//go:build !tinygo && linux

package devices

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

// pinOn is a LinuxPin whose value file is a regular file in a temporary directory holding content, opened with flag.
func pinOn(t *testing.T, content string, flag int) *LinuxPin {
	t.Helper()
	path := filepath.Join(t.TempDir(), "value")
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(path, flag, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	return &LinuxPin{pinNum: 7, value: f}
}

func TestLinuxPinWorkingFileReportsNoError(t *testing.T) {
	p := pinOn(t, "0\n", os.O_RDWR)
	p.Set(true)
	if !p.Get() {
		t.Error("Get after Set(true) = false")
	}
	p.Low()
	if p.Get() {
		t.Error("Get after Low = true")
	}
	p.High()
	if !p.Get() {
		t.Error("Get after High = false")
	}
	if err := p.Err(); err != nil {
		t.Errorf("Err() = %v after working I/O, want nil", err)
	}
}

// Get still answers false when it cannot read, as before; Err says it was a failure and not a low pin.
func TestLinuxPinGetFailureIsVisibleInErr(t *testing.T) {
	p := pinOn(t, "1\n", os.O_RDWR)
	p.value.Close()
	if p.Get() {
		t.Error("Get on a closed file = true, want false")
	}
	err := p.Err()
	if !errors.Is(err, os.ErrClosed) {
		t.Fatalf("Err() = %v, want an error wrapping os.ErrClosed", err)
	}
	if !strings.HasPrefix(err.Error(), "GPIO 7 ") {
		t.Errorf("Err() = %q, want it to start with the pin number: \"GPIO 7 \"", err)
	}
}

func TestLinuxPinWriteFailuresAreVisibleInErr(t *testing.T) {
	for name, write := range map[string]func(*LinuxPin){
		"Set(true)":  func(p *LinuxPin) { p.Set(true) },
		"Set(false)": func(p *LinuxPin) { p.Set(false) },
		"High":       (*LinuxPin).High,
		"Low":        (*LinuxPin).Low,
	} {
		t.Run(name+"/read-only file", func(t *testing.T) {
			p := pinOn(t, "0\n", os.O_RDONLY)
			write(p)
			if p.Err() == nil {
				t.Error("Err() = nil after a write to a read-only file")
			}
		})
		t.Run(name+"/closed file", func(t *testing.T) {
			p := pinOn(t, "0\n", os.O_RDWR)
			p.value.Close()
			write(p)
			if err := p.Err(); !errors.Is(err, os.ErrClosed) {
				t.Errorf("Err() = %v, want an error wrapping os.ErrClosed", err)
			}
		})
	}
}

// Err is the most recent failure since Err was last called: it stays after a later success, is replaced by a later
// failure, and is empty once it has been read.
func TestLinuxPinErrIsTheLastFailureUntilRead(t *testing.T) {
	p := pinOn(t, "1\n", os.O_RDONLY)
	p.Set(true) // fails: read-only
	if !p.Get() {
		t.Fatal("Get on a readable file = false")
	}
	err := p.Err()
	if err == nil {
		t.Fatal("the failed Set was forgotten by the Get that followed")
	}
	if p.Err() != nil {
		t.Error("Err() returned the same error twice, want nil once it has been read")
	}

	p.value.Close()
	p.Get() // fails: closed
	p.Low() // fails: closed
	err = p.Err()
	if err == nil || !strings.Contains(err.Error(), "write") {
		t.Errorf("Err() = %v, want the later failure (the write)", err)
	}
	if p.Err() != nil {
		t.Error("Err() not cleared by being read")
	}
}

// The interrupt loop clears an edge event by reading the value file; when that read fails, Err reports it. The value file
// here is the read end of a pipe: epoll accepts it (it does not accept a regular file), and ReadAt on it fails with ESPIPE.
func TestLinuxPinInterruptLoopReportsAFailedRead(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	defer w.Close()
	p := &LinuxPin{pinNum: 7, value: r}
	called := make(chan struct{}, 1)
	p.callback = func(Pin) { called <- struct{}{} }
	p.stopCh = make(chan struct{})
	p.doneCh = make(chan struct{})
	go p.interruptLoop()
	defer func() {
		close(p.stopCh)
		<-p.doneCh
	}()

	if _, err := w.Write([]byte{'1'}); err != nil {
		t.Fatal(err)
	}
	select {
	case <-called:
	case <-time.After(5 * time.Second):
		t.Fatal("the callback was not called after an edge")
	}
	err = p.Err()
	if err == nil || !strings.Contains(err.Error(), "GPIO 7 read") {
		t.Errorf("Err after a failed clearing read = %v, want one naming GPIO 7 read", err)
	}
	if err := p.Err(); err != nil {
		t.Errorf("second Err = %v, want nil (Err clears)", err)
	}
}

// loopOn runs p's interrupt loop and returns when it ends by itself, or after stopping it.
func loopEnds(t *testing.T, p *LinuxPin, stop bool) {
	t.Helper()
	p.callback = func(Pin) {}
	p.stopCh = make(chan struct{})
	p.doneCh = make(chan struct{})
	go p.interruptLoop()
	if stop {
		time.Sleep(300 * time.Millisecond)
		close(p.stopCh)
	}
	select {
	case <-p.doneCh:
	case <-time.After(5 * time.Second):
		t.Fatal("the interrupt loop did not end")
	}
}

// A regular file is not pollable: epoll_ctl refuses it, and the loop ends. Err says so.
func TestLinuxPinInterruptLoopReportsEpollCtlFailure(t *testing.T) {
	p := pinOn(t, "0\n", os.O_RDWR)
	loopEnds(t, p, false)
	if err := p.Err(); err == nil || !strings.Contains(err.Error(), "GPIO 7 epoll_ctl") {
		t.Errorf("Err after epoll_ctl failed = %v, want one naming GPIO 7 epoll_ctl", err)
	}
}

func TestLinuxPinInterruptLoopReportsEpollCreateFailure(t *testing.T) {
	old := epollCreate1
	epollCreate1 = func(int) (int, error) { return -1, syscall.EMFILE }
	defer func() { epollCreate1 = old }()
	p := pinOn(t, "0\n", os.O_RDWR)
	loopEnds(t, p, false)
	err := p.Err()
	if err == nil || !strings.Contains(err.Error(), "GPIO 7 epoll_create") || !errors.Is(err, syscall.EMFILE) {
		t.Errorf("Err after epoll_create1 failed = %v, want GPIO 7 epoll_create wrapping EMFILE", err)
	}
}

func TestLinuxPinInterruptLoopReportsEpollWaitFailure(t *testing.T) {
	old := epollWait
	epollWait = func(int, []syscall.EpollEvent, int) (int, error) { return -1, syscall.EBADF }
	defer func() { epollWait = old }()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	defer w.Close()
	p := &LinuxPin{pinNum: 7, value: r}
	loopEnds(t, p, false)
	err = p.Err()
	if err == nil || !strings.Contains(err.Error(), "GPIO 7 epoll_wait") || !errors.Is(err, syscall.EBADF) {
		t.Errorf("Err after epoll_wait failed = %v, want GPIO 7 epoll_wait wrapping EBADF", err)
	}
}

// An interrupted epoll_wait (EINTR) is retried: the loop goes on and Err stays nil.
func TestLinuxPinInterruptLoopRetriesEINTR(t *testing.T) {
	var calls atomic.Int32
	old := epollWait
	epollWait = func(int, []syscall.EpollEvent, int) (int, error) {
		if calls.Add(1) <= 3 {
			return -1, syscall.EINTR
		}
		time.Sleep(20 * time.Millisecond)
		return 0, nil
	}
	defer func() { epollWait = old }()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	defer w.Close()
	p := &LinuxPin{pinNum: 7, value: r}
	loopEnds(t, p, true)
	if n := calls.Load(); n <= 3 {
		t.Errorf("epoll_wait called %d times: the loop gave up after EINTR", n)
	}
	if err := p.Err(); err != nil {
		t.Errorf("Err after EINTRs = %v, want nil", err)
	}
}
