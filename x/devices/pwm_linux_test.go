//go:build !tinygo && linux

package devices

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"testing"
	"time"
)

// fakeSysfs is a temporary directory laid out as /sys/class/pwm is before anything is exported, and a LinuxPWMDevice
// that works in it and sleeps without waiting. Like the kernel, the sleep hook is where an exported channel's directory
// appears: pwmchipN/pwmM with period, duty_cycle and enable files, for the channel written to pwmchipN/export.
type fakeSysfs struct {
	t      *testing.T
	root   string
	dev    *LinuxPWMDevice
	sleeps []time.Duration
}

func newFakeSysfs(t *testing.T, chips ...int) *fakeSysfs {
	t.Helper()
	f := &fakeSysfs{t: t, root: t.TempDir()}
	for _, chip := range chips {
		dir := filepath.Join(f.root, "pwmchip"+strconv.Itoa(chip))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		f.write(filepath.Join(dir, "export"), "")
		f.write(filepath.Join(dir, "unexport"), "")
	}
	f.use(NewPWMDevice())
	return f
}

// use works dev in the fake tree.
func (f *fakeSysfs) use(dev PWMDevice) {
	f.dev = dev.(*LinuxPWMDevice)
	f.dev.sysfsRoot = f.root
	f.dev.sleep = f.sleep
}

func (f *fakeSysfs) write(path, content string) {
	f.t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		f.t.Fatal(err)
	}
}

func (f *fakeSysfs) read(rel ...string) string {
	f.t.Helper()
	b, err := os.ReadFile(filepath.Join(append([]string{f.root}, rel...)...))
	if err != nil {
		f.t.Fatal(err)
	}
	return string(b)
}

func (f *fakeSysfs) sleep(d time.Duration) {
	f.sleeps = append(f.sleeps, d)
	for _, chip := range []int{0, 1} {
		dir := filepath.Join(f.root, "pwmchip"+strconv.Itoa(chip))
		b, err := os.ReadFile(filepath.Join(dir, "export"))
		if err != nil || len(b) == 0 {
			continue
		}
		pwm := filepath.Join(dir, "pwm"+string(b))
		if err := os.MkdirAll(pwm, 0o755); err != nil {
			f.t.Fatal(err)
		}
		for _, name := range []string{"period", "duty_cycle", "enable"} {
			f.write(filepath.Join(pwm, name), "")
		}
	}
}

func TestLinuxPWMDefaultsAreTheRealSysfsAndTheRealSleep(t *testing.T) {
	dev := NewPWMDevice().(*LinuxPWMDevice)
	if dev.sysfsRoot != "/sys/class/pwm" {
		t.Errorf("sysfsRoot = %q, want /sys/class/pwm", dev.sysfsRoot)
	}
	if dev.sleep == nil || reflect.ValueOf(dev.sleep).Pointer() != reflect.ValueOf(time.Sleep).Pointer() {
		t.Error("sleep is not time.Sleep")
	}
}

func TestLinuxPWMChannelExportsWaitsAndSetsPeriodDutyAndEnable(t *testing.T) {
	f := newFakeSysfs(t, 0)
	if err := f.dev.Configure(50); err != nil {
		t.Fatal(err)
	}
	pwm, err := f.dev.Channel(&LinuxPin{pinNum: 18})
	if err != nil {
		t.Fatal(err)
	}
	if got := f.read("pwmchip0", "export"); got != "0" {
		t.Errorf("export = %q, want the channel 0", got)
	}
	if len(f.sleeps) != 1 || f.sleeps[0] != 100*time.Millisecond {
		t.Errorf("sleeps = %v, want one of 100ms after the export", f.sleeps)
	}
	if got := f.read("pwmchip0", "pwm0", "period"); got != "20000000" {
		t.Errorf("period = %q, want 20000000 ns for 50 Hz", got)
	}

	if err := pwm.Set(0.25); err != nil {
		t.Fatal(err)
	}
	if got := f.read("pwmchip0", "pwm0", "duty_cycle"); got != "5000000" {
		t.Errorf("duty_cycle = %q, want 5000000", got)
	}
	if got := f.read("pwmchip0", "pwm0", "enable"); got != "1" {
		t.Errorf("enable = %q, want 1", got)
	}

	if err := pwm.SetMicroseconds(1500); err != nil {
		t.Fatal(err)
	}
	if got := f.read("pwmchip0", "pwm0", "duty_cycle"); got != "1500000" {
		t.Errorf("duty_cycle = %q, want 1500000", got)
	}

	if err := pwm.Stop(); err != nil {
		t.Fatal(err)
	}
	if got := f.read("pwmchip0", "pwm0", "enable"); got != "0" {
		t.Errorf("enable = %q after Stop, want 0", got)
	}

	if err := pwm.(*LinuxPWMChannel).Close(); err != nil {
		t.Fatal(err)
	}
	if got := f.read("pwmchip0", "unexport"); got != "0" {
		t.Errorf("unexport = %q, want the channel 0", got)
	}
	if len(f.sleeps) != 1 {
		t.Errorf("sleeps = %v, want only the one after the export", f.sleeps)
	}
}

func TestLinuxPWMConfigureRewritesThePeriodOfOpenChannels(t *testing.T) {
	f := newFakeSysfs(t, 0)
	f.dev.Configure(50)
	pwm, err := f.dev.Channel(&LinuxPin{pinNum: 19})
	if err != nil {
		t.Fatal(err)
	}
	if got := f.read("pwmchip0", "export"); got != "1" {
		t.Errorf("export = %q, want the channel 1 for GPIO 19", got)
	}
	if err := f.dev.SetFrequency(100); err != nil {
		t.Fatal(err)
	}
	if got := f.read("pwmchip0", "pwm1", "period"); got != "10000000" {
		t.Errorf("period = %q, want 10000000 ns for 100 Hz", got)
	}
	// The duty cycle is a share of the new period.
	if err := pwm.Set(0.5); err != nil {
		t.Fatal(err)
	}
	if got := f.read("pwmchip0", "pwm1", "duty_cycle"); got != "5000000" {
		t.Errorf("duty_cycle = %q, want 5000000 (half of 10 ms)", got)
	}
}

// A channel the kernel already exports is neither exported again nor waited for.
func TestLinuxPWMChannelAlreadyExportedIsNotExportedAgain(t *testing.T) {
	f := newFakeSysfs(t, 0)
	pwm := filepath.Join(f.root, "pwmchip0", "pwm0")
	if err := os.MkdirAll(pwm, 0o755); err != nil {
		t.Fatal(err)
	}
	f.write(filepath.Join(pwm, "period"), "")
	f.dev.Configure(1000)
	if _, err := f.dev.Channel(&LinuxPin{pinNum: 12}); err != nil {
		t.Fatal(err)
	}
	if got := f.read("pwmchip0", "export"); got != "" {
		t.Errorf("export = %q, want nothing written", got)
	}
	if len(f.sleeps) != 0 {
		t.Errorf("sleeps = %v, want none", f.sleeps)
	}
	if got := f.read("pwmchip0", "pwm0", "period"); got != "1000000" {
		t.Errorf("period = %q, want 1000000 ns for 1 kHz", got)
	}
}

func TestLinuxPWMPinWithoutHardwarePWMIsRefusedBeforeAnythingIsWritten(t *testing.T) {
	f := newFakeSysfs(t, 0)
	f.dev.Configure(50)
	_, err := f.dev.Channel(&LinuxPin{pinNum: 5})
	if !errors.Is(err, ErrPinNotSupported) {
		t.Errorf("err = %v, want ErrPinNotSupported", err)
	}
	if got := f.read("pwmchip0", "export"); got != "" || len(f.sleeps) != 0 {
		t.Errorf("export = %q, sleeps = %v: want nothing done", got, f.sleeps)
	}
}

// The table says which PWM controller and channel a pin is on, so a board whose pins differ gives its own.
func TestNewPWMDeviceWithPinsUsesTheGivenTable(t *testing.T) {
	f := newFakeSysfs(t, 0, 1)
	table := map[int]PWMRoute{7: {Chip: 1, Channel: 3}}
	f.use(NewPWMDeviceWithPins(table))
	f.dev.Configure(50)

	if _, err := f.dev.Channel(&LinuxPin{pinNum: 7}); err != nil {
		t.Fatal(err)
	}
	if got := f.read("pwmchip1", "export"); got != "3" {
		t.Errorf("pwmchip1/export = %q, want channel 3", got)
	}
	if got := f.read("pwmchip1", "pwm3", "period"); got != "20000000" {
		t.Errorf("pwmchip1/pwm3/period = %q, want 20000000", got)
	}
	if got := f.read("pwmchip0", "export"); got != "" {
		t.Errorf("pwmchip0/export = %q, want nothing", got)
	}

	// Raspberry Pi's pins are not on this board.
	if _, err := f.dev.Channel(&LinuxPin{pinNum: 18}); !errors.Is(err, ErrPinNotSupported) {
		t.Errorf("GPIO 18 with a table without it: err = %v, want ErrPinNotSupported", err)
	}

	// The device keeps its own copy.
	table[9] = PWMRoute{Chip: 0, Channel: 0}
	if _, err := f.dev.Channel(&LinuxPin{pinNum: 9}); !errors.Is(err, ErrPinNotSupported) {
		t.Errorf("a pin added to the table afterwards: err = %v, want ErrPinNotSupported", err)
	}
}

func TestNewPWMDeviceWithPinsWithoutPinsSupportsNone(t *testing.T) {
	f := newFakeSysfs(t, 0)
	f.use(NewPWMDeviceWithPins(nil))
	f.dev.Configure(50)
	if _, err := f.dev.Channel(&LinuxPin{pinNum: 18}); !errors.Is(err, ErrPinNotSupported) {
		t.Errorf("err = %v, want ErrPinNotSupported", err)
	}
}

// NewPWMDevice is the constructor with the Raspberry Pi's table.
func TestNewPWMDeviceKeepsTheRaspberryPiPins(t *testing.T) {
	for pin, channel := range map[int]string{12: "0", 18: "0", 13: "1", 19: "1"} {
		f := newFakeSysfs(t, 0)
		f.dev.Configure(50)
		if _, err := f.dev.Channel(&LinuxPin{pinNum: pin}); err != nil {
			t.Errorf("GPIO %d: %v", pin, err)
			continue
		}
		if got := f.read("pwmchip0", "export"); got != channel {
			t.Errorf("GPIO %d: export = %q, want channel %s", pin, got, channel)
		}
	}
}

// Paths are the kernel's, as before the root was a field.
func TestLinuxPWMChannelPathsUnderTheDefaultRoot(t *testing.T) {
	ch := &LinuxPWMChannel{device: NewPWMDevice().(*LinuxPWMDevice), chip: 0, channel: 1}
	for got, want := range map[string]string{
		ch.chipPath("export"):        "/sys/class/pwm/pwmchip0/export",
		ch.chipPath("unexport"):      "/sys/class/pwm/pwmchip0/unexport",
		ch.channelPath("period"):     "/sys/class/pwm/pwmchip0/pwm1/period",
		ch.channelPath("duty_cycle"): "/sys/class/pwm/pwmchip0/pwm1/duty_cycle",
		ch.channelPath("enable"):     "/sys/class/pwm/pwmchip0/pwm1/enable",
	} {
		if got != want {
			t.Errorf("path = %q, want %q", got, want)
		}
	}
}
