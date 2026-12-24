//go:build xiao_esp32s3

// Command camaudio runs the XIAO ESP32-S3 Sense camera and TinyGo's I2S together, to check that the two share the GDMA controller without
// harming each other: the I2S takes GDMA channel 0 (hard-coded in TinyGo), the camera is handed a channel from gdma.Chip, which never returns
// channel 0. A goroutine moves audio blocks (what the receive line gets goes out on the transmit line; no codec needs to be attached: the
// clocks and the DMA run regardless) and counts the blocks it did not get, from the gaps in Block.Seq (which counts Takes, so it stays 0 when
// TinyGo's ring drops a block) and, as "overruns", from the port's count of the blocks the ring dropped (esp32i2s.Port.Overruns). The main goroutine first waits idleSeconds with the camera closed (the baseline), then captures 640x480 JPEG frames. Once a
// second it prints:
//
//	camaudio: idle  lost 0 overruns 0 blocks 187
//	camaudio: gdma channel 1 frames 9 bad 0 audio blocks 187 lost 0 overruns 0 errors 0
//
// The check passes when, with the camera streaming, frames stay complete ("bad 0") and "overruns" stays 0 (or a few, see Port.Overruns: the
// count is a lower bound, and a crystal's rate error adds some over minutes) and the audio blocks per second stay near 750. If the idle line
// already shows overruns the audio path is the problem, not the camera. Capture's wait for the VSYNC pulse yields (waitLevel), so the camera
// should no longer starve the audio goroutine; a board run decides (ER-S3-BOARD-1 saw 750 blocks/s idle and 548/s streaming).
//
// The counters are written by the audio goroutine and read by main without a lock: TinyGo on the ESP32-S3 runs goroutines on one core,
// cooperatively, so a read sees a whole word.
//
// Wiring (free pins of the Sense board, away from the camera's): BCK GPIO4, LRCK GPIO5, data in GPIO7, data out GPIO8.
//
// Build: tinygo build -target=xiao-esp32s3 ./drivers/esp32s3/xiaosense/examples/camaudio
package main

import (
	"time"

	"github.com/itohio/EasyRobot/drivers/esp32s3/xiaosense"
	"github.com/itohio/EasyRobot/x/devices/camera"
	"github.com/itohio/EasyRobot/x/devices/camera/esp32s3cam"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
	"github.com/itohio/EasyRobot/x/devices/esp32i2s"
	"github.com/itohio/EasyRobot/x/devices/esp32s3/gdma"
	"github.com/itohio/EasyRobot/x/devices/i2s"
	"github.com/itohio/EasyRobot/x/devices/sysclock"
)

const (
	bckPin, lrckPin, dinPin, doutPin = 4, 5, 7, 8
	reportEvery                      = time.Second
	// idleSeconds is how long the baseline runs with the camera closed, before the first frame: one "idle lost N" line per second.
	idleSeconds = 5
)

var (
	gaps      gapCounter
	audioErrs uint32
)

func fatal(what string, err error) {
	for {
		println("camaudio:", what, err.Error())
		time.Sleep(time.Second)
	}
}

// audio passes what the receive line gets to the transmit line, for ever, counting blocks.
func audio(port *esp32i2s.Port) {
	for {
		b, err := port.Take()
		if err != nil {
			audioErrs++
			time.Sleep(time.Millisecond)
			continue
		}
		gaps.see(b.Seq)
		copy(b.TX, b.RX)
		if err := port.Release(b); err != nil {
			audioErrs++
		}
	}
}

func main() {
	time.Sleep(2 * time.Second) // let the host open the port
	if err := sysclock.Set(sysclock.MHz240); err != nil {
		fatal("system clock", err)
	}
	port, err := esp32i2s.NewMachine(esp32i2s.Pins{SCK: bckPin, WS: lrckPin})
	if err != nil {
		fatal("i2s port", err)
	}
	if err = port.SetRX(i2s.RXLine{Pin: dinPin, Format: i2s.LeftJustified}); err != nil {
		fatal("i2s rx", err)
	}
	if err = port.SetTX(i2s.TXLine{Pin: doutPin, Format: i2s.LeftJustified}); err != nil {
		fatal("i2s tx", err)
	}
	cfg := i2s.DefaultConfig()
	cfg.MaxErrorPPM = i2s.MaxErrorAudio
	if err = port.Configure(cfg); err != nil {
		fatal("i2s configure", err)
	}
	if err = port.Start(); err != nil {
		fatal("i2s start", err)
	}
	go audio(port)

	ch, err := gdma.Chip.Claim()
	if err != nil {
		fatal("gdma claim", err)
	}
	rx, err := gdma.Chip.RX(ch)
	if err != nil {
		fatal("gdma rx", err)
	}
	for range idleSeconds { // the baseline: audio alone
		time.Sleep(reportEvery)
		println("camaudio: idle  lost", gaps.Lost, "overruns", port.Overruns(), "blocks", gaps.Blocks, "errors", audioErrs)
	}
	ccfg := camera.Config{Mode: sensor.Mode{Resolution: sensor.Resolution{W: 640, H: 480}, Format: sensor.JPEG}}
	cam := esp32s3cam.New(xiaosense.CameraPins, esp32s3cam.Deps{RX: rx})
	for err = cam.Open(ccfg); err != nil; err = cam.Open(ccfg) {
		println("camaudio: open:", err.Error())
		time.Sleep(time.Second)
	}
	buf := make([]byte, esp32s3cam.JPEGBufSize(ccfg)) // internal SRAM, 4-byte aligned by the allocator
	var frames, bad uint32
	last := time.Now()
	for {
		if _, err := cam.Capture(buf); err != nil {
			bad++
			println("camaudio: capture:", err.Error())
		} else {
			frames++
		}
		if time.Since(last) >= reportEvery {
			println("camaudio: gdma channel", int(ch), "frames", frames, "bad", bad, "audio blocks", gaps.Blocks, "lost", gaps.Lost, "overruns", port.Overruns(), "errors", audioErrs)
			last = time.Now()
		}
	}
}
