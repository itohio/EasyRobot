//go:build !wasm
// +build !wasm

// Operations on several devices at once: synchronised start and flush.

package audio

import (
	"context"
	"fmt"
	"time"

	"github.com/itohio/EasyRobot/x/workers"
)

// startCapture synchronizes start of all devices for simultaneous capture.
// Uses worker pool to start all devices in parallel.
func startCaptureDevices(devices []deviceInterface, workerPool *workers.WorkerPool) error {
	if len(devices) == 0 {
		return nil
	}

	// Create callbacks for parallel start
	callbacks := make([]workers.SimpleCallback, len(devices))
	for i, dev := range devices {
		dev := dev // Capture for closure
		callbacks[i] = func(ctx context.Context) error {
			return dev.start()
		}
	}

	// Start all devices in parallel using worker pool
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err := workerPool.Do(ctx, callbacks...); err != nil {
		return fmt.Errorf("failed to start devices in parallel: %w", err)
	}

	// Small delay to ensure all devices are ready
	time.Sleep(50 * time.Millisecond)

	return nil
}

// flushDevices flushes all devices in parallel using worker pool.
func flushDevices(devices []deviceInterface, workerPool *workers.WorkerPool) error {
	if len(devices) == 0 {
		return nil
	}

	// Create callbacks for parallel flush
	callbacks := make([]workers.SimpleCallback, len(devices))
	for i, dev := range devices {
		dev := dev // Capture for closure
		callbacks[i] = func(ctx context.Context) error {
			if md, ok := dev.(*malgoDevice); ok {
				md.flush()
			}
			return nil
		}
	}

	// Flush all devices in parallel using worker pool
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err := workerPool.Do(ctx, callbacks...); err != nil {
		return fmt.Errorf("failed to flush devices in parallel: %w", err)
	}

	return nil
}
