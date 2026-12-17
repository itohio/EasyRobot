# XIAO Device Package

This package provides XIAO-specific device implementations for the Seeed Studio XIAO board (SAM D21 microcontroller).

## PWM Device

The XIAO PWM device provides PWM (Pulse Width Modulation) functionality using the SAM D21's TCC (Timer/Counter Controller) peripherals.

### Features

- **Multiple PWM Channels**: PWM on eight pins using the TCC0 and TCC1 peripherals
- **Frequency Control**: Configurable PWM frequency (default: 50Hz for servos)
- **Duty Cycle Control**: Set duty cycle as a fraction (0.0 to 1.0)
- **Servo Support**: Direct pulse width control in microseconds (500-2500 µs for servos)
- **Pin Mapping**: The device holds which TCC drives each pin; the compare channel comes from `TCC.Channel(pin)`

### Supported PWM Pins

`getXIAOTCCMapping` in `xiao_pwm.go` is the table (these are its entries):

```go
machine.D1:  {machine.TCC0},
machine.D9:  {machine.TCC0},
machine.D2:  {machine.TCC0},
machine.D3:  {machine.TCC0},
machine.D10: {machine.TCC1},
machine.D8:  {machine.TCC1},
machine.D4:  {machine.TCC1},
machine.D5:  {machine.TCC1},
```

| pin | SAM D21 port pin | TCC | compare channel |
|---|---|---|---|
| D1 | PA04 | TCC0 | 0 |
| D9 | PA05 | TCC0 | 1 |
| D2 | PA10 | TCC0 | 2 |
| D3 | PA11 | TCC0 | 3 |
| D10 | PA06 | TCC1 | 0 |
| D8 | PA07 | TCC1 | 1 |
| D4 | PA08 | TCC1 | 2 |
| D5 | PA09 | TCC1 | 3 |

The channel is not stored in the table: `Channel(pin)` asks `TCC.Channel(pin)` (TinyGo), which muxes the pin to the TCC and returns the pin's compare channel, and refuses a pin that is not on that TCC. The channel column above is what TinyGo's table gives for these pins.

- **No TCC output:** D0 (PA02) and D6, D7 (PB08, PB09) are not in the table; `Channel` returns `ErrPinNotSupported` for them.
- **A0 to A2** are the same pins as D0, D1 and D2 (PA02, PA04, PA10); use the D names.
- D2 and D3 are also on TCC1 (function E) and D4, D5 on TCC0; the table picks one TCC per pin so that no two pins share a compare channel (a shared channel has one duty cycle).
- D8, D9 and D10 are the pins `drivers/manipulator` drives.

**Source of the pin facts:** TinyGo 0.43.0's own files read on the machine: `src/machine/board_xiao.go` (which port pin each D name is) and `src/machine/machine_atsamd21.go` (`pinTimerMapping`, citing the Atmel SAM D21 datasheet, pages 21 to 23). No Seeed page or datasheet was fetched, and **none of this has been checked on a board**: the pins are not "verified" in the sense of a measured output.

### Usage

```go
import (
    "machine"
    "github.com/itohio/EasyRobot/x/devices"
    xiao "github.com/itohio/EasyRobot/x/devices/xiao"
)

// Create PWM device
pwm := xiao.NewPWMDevice()

// Configure for 50Hz (servo frequency)
pwm.Configure(50)

// Get PWM channel for a pin
pin := devices.NewTinyGoPin(machine.D8)
channel, err := pwm.Channel(pin)
if err != nil {
    // Handle error
}

// Set duty cycle (0.0 to 1.0)
channel.Set(0.5) // 50% duty cycle

// Or set pulse width for servos (500-2500 microseconds)
channel.SetMicroseconds(1500) // 1.5ms = center position

// Stop PWM
channel.Stop()
```

### Implementation Details

- Uses SAM D21 TCC peripherals (TCC0, TCC1)
- Automatic TCC configuration and management
- Shared TCC peripherals: Multiple pins can share the same TCC (different channels)
- Thread-safe: Uses mutex to protect channel management
- Frequency shared: All channels on the same TCC share the same frequency

### Build Tags

- `sam && xiao`: the SAMD21 implementation (TCC, above)
- `xiao_rp2040` (the `xiao-rp2040` target's tag): `xiao_pwm_rp2040.go`, the RP2040 servo PWM device on TinyGo's `machine.PWM0..7`. D8 and D10 share PWM slice 1 (channels A and B), which is fine at one 50 Hz period; the pulse-width → counts math is `PulseCounts` (`pwmcounts.go`), which has host tests.
- everything else: stub implementation (returns errors)

`pads.go` holds each board's pad → chip-pin table (`PadsSAMD21`, `PadsRP2040`); the arm's host config names pads and the firmware resolves them through it.

