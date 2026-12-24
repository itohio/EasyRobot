// The LCD_CAM and GDMA register sequence follows target/esp32s3/ll_cam.c of espressif/esp32-camera v2.1.9 (ll_cam_config, ll_cam_dma_reset, ll_cam_start, ll_cam_set_pin), https://github.com/espressif/esp32-camera, whose licence is:
//
// Copyright 2010-2020 Espressif Systems (Shanghai) PTE LTD
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// The full text is in LICENSES/Apache-2.0.txt at the repository root.
//
// Changes: the sequence is rewritten in Go on TinyGo's device registers, polling instead of interrupts (EasyRobot, 2026).

//go:build esp32s3

package esp32s3cam

// ESP32-S3 LCD_CAM camera mode + one GDMA RX channel, polling only (no CPU
// interrupts). The register sequence follows espressif/esp32-camera v2.1.9
// target/esp32s3/ll_cam.c (ll_cam_config, ll_cam_dma_reset, ll_cam_start,
// ll_cam_set_pin); brought up in ER-ESP32CAM E3–E5 and M3–M5 (evidence
// outside the repo):
//   - frame start: poll the VSYNC pin and arm right after a VSYNC pulse;
//   - frame end: CAM_VS_EOF_EN, so VSYNC raises GDMA in_suc_eof (polled).
// LCD_CAM starts receiving only at the first VSYNC after CAM_START, so one
// capture costs about two frame periods.

import (
	"device/esp"
	"machine"
	"runtime"
	"runtime/volatile"
	"time"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices/camera"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
)

// GPIO matrix input signals (soc/esp32s3 gpio_sig_map.h).
const (
	sigCamData0   = 133
	sigCamPCLK    = 149
	sigCamHEnable = 150
	sigCamVSync   = 152
)

const (
	// gpioInSelStride is the distance in bytes between GPIO.FUNCn_IN_SEL_CFG registers: one 32-bit register per peripheral input signal n.
	gpioInSelStride = 4
	// nsPerSecond turns a frequency into the period TinyGo's PWMConfig takes, in nanoseconds.
	nsPerSecond = 1_000_000_000
	// camPixelClockHz is the LCD_CAM camera clock the divider is set for, from camClkHz; it is not the sensor's pixel clock (the sensor drives PCLK).
	camPixelClockHz = 20_000_000
	// camClkSelPLL160 is the value of LCD_CAM CAM_CLK_SEL that selects the 160 MHz PLL.
	camClkSelPLL160 = 3
	// camVsyncFilterThreshold is the number of LCD_CAM clocks a VSYNC level must hold to count (CAM_VSYNC_FILTER_THRES), as esp32-camera sets it.
	camVsyncFilterThreshold = 4
	// lcdCamIntAll is every defined bit of LCD_CAM's LC_DMA_INT_CLR register (bits 0-3: VSYNC, HS, TRANS_DONE, and the DMA-done bit).
	lcdCamIntAll = 0xF
)

const (
	camClkHz = 160_000_000
)

func inSignal(p machine.Pin, sig uint32, invert bool) {
	p.Configure(machine.PinConfig{Mode: machine.PinInput})
	v := esp.GPIO_FUNC_IN_SEL_CFG_SEL | uint32(p)<<esp.GPIO_FUNC_IN_SEL_CFG_IN_SEL_Pos
	if invert {
		v |= esp.GPIO_FUNC_IN_SEL_CFG_IN_INV_SEL
	}
	(*volatile.Register32)(unsafe.Add(unsafe.Pointer(&esp.GPIO.FUNC0_IN_SEL_CFG), uintptr(sig)*gpioInSelStride)).Set(v)
}

// startXCLK drives pins.XCLK with a 50 % LEDC PWM at hz.
func startXCLK(pins Pins, hz uint32) error {
	pwm := pins.XCLKTimer
	if pwm == nil {
		pwm = machine.PWM0
	}
	if err := pwm.Configure(machine.PWMConfig{Period: uint64(nsPerSecond / hz)}); err != nil {
		return err
	}
	ch, err := pwm.Channel(pins.XCLK)
	if err != nil {
		return err
	}
	pwm.Set(ch, (pwm.Top()+1)/2)
	return nil
}

// lcdcam is the camera's side of the chip: the pins, XCLK, the SCCB bus and LCD_CAM in camera mode. It is the esp32s3 implementation of hardware.
type lcdcam struct {
	pins        Pins
	bus         sccbBus
	vsyncActive bool // the level VSYNC has during its pulse, found by probe
}

func (l *lcdcam) powerUp(cfg camera.Config) error {
	if err := startXCLK(l.pins, xclkHz(cfg)); err != nil {
		return err
	}
	l.bus.i2c = l.pins.i2c()
	if err := l.bus.i2c.Configure(machine.I2CConfig{SCL: l.pins.SCL, SDA: l.pins.SDA, Frequency: sccbHz}); err != nil {
		return err
	}
	time.Sleep(xclkSettle)
	return nil
}

func (l *lcdcam) sccb() sensor.Bus { return &l.bus }

// powerDown stops XCLK: the sensor's own sleep is its row's PowerDown, called before this.
func (l *lcdcam) powerDown() {
	l.pins.XCLK.Configure(machine.PinConfig{Mode: machine.PinOutput})
	l.pins.XCLK.Low()
}

// setup routes the data and sync pins into LCD_CAM and configures it (ll_cam_set_pin, ll_cam_config).
func (l *lcdcam) setup() error {
	pins := l.pins
	for i, p := range pins.D {
		inSignal(p, sigCamData0+uint32(i), false)
	}
	inSignal(pins.PCLK, sigCamPCLK, false)
	inSignal(pins.VSYNC, sigCamVSync, true) // vsync_invert = true (cam_hal.c)
	inSignal(pins.HREF, sigCamHEnable, false)

	esp.SYSTEM.SetPERIP_CLK_EN1_LCD_CAM_CLK_EN(1)
	esp.SYSTEM.SetPERIP_RST_EN1_LCD_CAM_RST(1)
	esp.SYSTEM.SetPERIP_RST_EN1_LCD_CAM_RST(0)

	cam := esp.LCD_CAM
	cam.CAM_CTRL.Set(0)
	cam.SetCAM_CTRL_CAM_CLKM_DIV_NUM(camClkHz / camPixelClockHz)
	cam.SetCAM_CTRL_CAM_CLK_SEL(camClkSelPLL160)
	cam.SetCAM_CTRL_CAM_VSYNC_FILTER_THRES(camVsyncFilterThreshold)
	cam.SetCAM_CTRL_CAM_VS_EOF_EN(1)
	cam.CAM_CTRL1.Set(0)
	cam.SetCAM_CTRL1_CAM_VSYNC_FILTER_EN(1) // the record length is set per frame, in prepare (it must precede CAM_UPDATE in start)
	cam.CAM_RGB_YUV.Set(0)
	cam.SetCAM_CTRL_CAM_UPDATE(1)
	return nil
}

// probe watches VSYNC for vsyncProbe to find its pulse level; false when it never pulses (no sensor streaming).
func (l *lcdcam) probe() bool {
	active, pulses := vsyncLevel(l.pins.VSYNC, vsyncProbe)
	l.vsyncActive = active
	return pulses != 0
}

// waitFrameStart waits for a whole VSYNC pulse so that arming starts right after it. The wait for the pulse to begin, up to a frame period,
// yields to other goroutines between polls (runtime.Gosched: with none ready it returns at once); the wait for the pulse to end is tight,
// because arming latency starts there. A yield can cost a pulse shorter than the other goroutines' longest run, which then waits one more frame:
// the board run must show the frame rate unchanged (ER-ESP32I2S-OVERRUN-1).
func (l *lcdcam) waitFrameStart(deadline time.Time) bool {
	return waitLevel(l.pins.VSYNC, l.vsyncActive, runtime.Gosched, time.Now, deadline) &&
		waitLevel(l.pins.VSYNC, !l.vsyncActive, nil, time.Now, deadline)
}

// prepare resets LCD_CAM and its asynchronous FIFO for one frame, and sets the record length the descriptors' node size needs.
func (l *lcdcam) prepare() {
	cam := esp.LCD_CAM
	cam.LC_DMA_INT_CLR.Set(lcdCamIntAll)
	cam.SetCAM_CTRL1_CAM_START(0)
	cam.SetCAM_CTRL1_CAM_RESET(1)
	cam.SetCAM_CTRL1_CAM_RESET(0)
	cam.SetCAM_CTRL1_CAM_AFIFO_RESET(1)
	cam.SetCAM_CTRL1_CAM_AFIFO_RESET(0)
	cam.SetCAM_CTRL1_CAM_REC_DATA_BYTELEN(nodeBytes - 1)
}

func (l *lcdcam) start() {
	esp.LCD_CAM.SetCAM_CTRL_CAM_UPDATE(1)
	esp.LCD_CAM.SetCAM_CTRL1_CAM_START(1)
}

func (l *lcdcam) stop() { esp.LCD_CAM.SetCAM_CTRL1_CAM_START(0) }

// dmaCapable reports whether b lies in the DMA-capable internal SRAM.
func (l *lcdcam) dmaCapable(b []byte) bool {
	p := uintptr(unsafe.Pointer(unsafe.SliceData(b)))
	return p >= dmaLow && p+uintptr(len(b)) <= dmaHigh
}

// vsyncLevel samples VSYNC for d and returns the level during the pulse
// (the less frequent level) and the number of pulses.
func vsyncLevel(p machine.Pin, d time.Duration) (active bool, pulses int) {
	end := time.Now().Add(d)
	hi, total, edges := 0, 0, 0
	prev := p.Get()
	for time.Now().Before(end) {
		v := p.Get()
		if v {
			hi++
		}
		if v != prev {
			edges++
			prev = v
		}
		total++
	}
	return hi*2 < total, edges / 2
}
