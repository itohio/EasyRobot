package main

import (
	"errors"
	"testing"
)

var errTimeout = errors.New("timeout")

// A stuck sensor makes every capture wait out its timeout (2 s and more); a command from the host must not wait for all the retries behind it.
func TestCaptureRetryStopsWhenTheHostHasSentACommand(t *testing.T) {
	attempts := 0
	err := captureRetry(3, func() error { attempts++; return errTimeout }, func() bool { return attempts >= 1 })
	if !errors.Is(err, errTimeout) || attempts != 1 {
		t.Fatalf("%d attempts, err %v: want 1 attempt then the error, because a command was waiting", attempts, err)
	}
}

func TestCaptureRetryStillRetriesWhenNothingIsWaiting(t *testing.T) {
	attempts := 0
	err := captureRetry(3, func() error {
		attempts++
		if attempts < 3 {
			return errTimeout
		}
		return nil
	}, func() bool { return false })
	if err != nil || attempts != 3 {
		t.Fatalf("%d attempts, err %v: want success on the third", attempts, err)
	}
	attempts = 0
	err = captureRetry(3, func() error { attempts++; return errTimeout }, func() bool { return false })
	if !errors.Is(err, errTimeout) || attempts != 3 {
		t.Fatalf("%d attempts, err %v: want 3 attempts then the error", attempts, err)
	}
}
