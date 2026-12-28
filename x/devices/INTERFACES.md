# Device Interfaces

This package provides platform-agnostic interfaces for hardware communication that work with both TinyGo and standard Go (Linux/Raspberry Pi).

## Interfaces

All interfaces are defined in `x/devices` directly (not in subpackages), following the pattern from `tinygo.org/x/drivers`.

### I2C Interface

```go
type I2C interface {
    ReadRegister(addr uint8, r uint8, buf []byte) error
    WriteRegister(addr uint8, r uint8, buf []byte) error
    Tx(addr uint16, w, r []byte) error
}
```

**Implementations:**
- `TinyGoI2C` - Wraps `machine.I2C` (TinyGo)
- `LinuxI2C` - Uses Linux `/dev/i2c-*` (Raspberry Pi); controller mode only, so it is an `I2C` and not an `I2CTarget`
- `StubI2C` - Stub for unsupported platforms

**Usage:**
```go
// TinyGo
machineI2C := machine.I2C0
machineI2C.Configure(machine.I2CConfig{})
bus := devices.NewTinyGoI2C(machineI2C)

// Linux (Raspberry Pi)
bus, err := devices.NewLinuxI2C("/dev/i2c-1")
```

### SPI Interface

```go
type SPI interface {
    Tx(w, r []byte) error
    Transfer(b byte) (byte, error)
}
```

**Implementations:**
- `TinyGoSPI` - Wraps `machine.SPI` (TinyGo)
- `LinuxSPI` - Uses Linux `/dev/spidev*` (Raspberry Pi)
- `StubSPI` - Stub for unsupported platforms: `NewSPI(device string)` takes the Linux parameter and returns `nil, ErrNotSupported`

**Usage:**
```go
// TinyGo
machineSPI := machine.SPI0
machineSPI.Configure(machine.SPIConfig{})
bus := devices.NewTinyGoSPI(machineSPI)

// Linux (Raspberry Pi)
bus, err := devices.NewLinuxSPI("/dev/spidev0.0")
```

### Serial (UART) Interface

```go
type Serial interface {
    io.Reader
    io.Writer
    Buffered() int
}
```

**Implementations:**
- `TinyGoSerial` - Wraps `machine.UART` (TinyGo)
- `LinuxSerial` - Uses Linux serial ports (Raspberry Pi)
- `StubSerial` - Stub for unsupported platforms

**Usage:**
```go
// TinyGo
machineUART := machine.UART0
machineUART.Configure(machine.UARTConfig{})
serial := devices.NewTinyGoSerial(machineUART)

// Linux (Raspberry Pi)
serial, err := devices.NewLinuxSerial("/dev/ttyAMA0")
```

### Pin Interface

```go
type PinIn interface {
    Get() bool
}

type PinOut interface {
    Set(value bool)
    High()
    Low()
}

type PinInterrupt interface {
    SetInterrupt(change PinChange, callback func(Pin)) error
}

// Pin is both halves and the interrupt.
type Pin interface {
    PinIn
    PinOut
    PinInterrupt
}
```

A driver that only reads a line takes a `PinIn`, one that only drives it a `PinOut`; any `Pin` is both.

**Implementations:**
- `TinyGoPin` - Wraps `machine.Pin` (TinyGo)
- `LinuxPin` - Uses Linux sysfs GPIO (Raspberry Pi)
- `StubPin` - Stub for unsupported platforms: `NewPin(pinNum int)` takes the Linux parameter and returns `nil, ErrNotSupported`

**Usage:**
```go
// TinyGo
machinePin := machine.D2
machinePin.Configure(machine.PinConfig{Mode: machine.PinOutput})
pin := devices.NewTinyGoPin(machinePin)

// Linux (Raspberry Pi)
// Note: GPIO must be exported first: echo 18 > /sys/class/gpio/export
pin, err := devices.NewPin(18)
```

### PWM Interface

```go
type PWM interface {
    Set(duty float32) error          // duty cycle 0.0 to 1.0
    SetMicroseconds(us uint32) error // pulse width in microseconds
    Stop() error                      // stop PWM output
}

type PWMDevice interface {
    Channel(pin Pin) (PWM, error)
    Configure(frequency uint32) error
    SetFrequency(frequency uint32) error
}
```

**Implementations:**
- `xiao.NewPWMDevice()` - XIAO board using TCC peripherals (TinyGo, SAM D21)
- Other platform-specific implementations can be added

**Usage:**
```go
// XIAO board
import "github.com/itohio/EasyRobot/x/devices/xiao"

pwm := xiao.NewPWMDevice()
pwm.Configure(50) // 50Hz for servos

pin := devices.NewTinyGoPin(machine.D8)
channel, err := pwm.Channel(pin)
if err != nil {
    // Handle error
}

// Set duty cycle (0.0 to 1.0)
channel.Set(0.5) // 50% duty cycle

// Or set pulse width for servos (500-2500 microseconds)
channel.SetMicroseconds(1500) // 1.5ms = center position
```

### I2S: peripheral and converter devices

Full-duplex stereo audio in blocks. Three kinds of package, each with one job:

- `x/devices/i2s`: the peripheral. PIO + DMA on the RP2040 (`rp2040` tag), no chip knowledge: it makes MCLK (256 fs), BCK (64 fs) and LRCK from one integer divider of the system clock, and moves 32-bit slot words (a 24-bit sample in the top 24 bits, left then right) in blocks through two receive and two transmit buffers it owns.
- `x/devices/pcm1802`: the PCM1802 ADC as a receiver (slave, 24-bit, 256 fs master clock). It owns its data pin, declares its framing (`Config.Format`: left-justified for FMT1:0 = 00, Philips for FMT0 high) and states the straps it expects (`Straps()`).
- `x/devices/pcm5102a`: the PCM5102A DAC as a transmitter (no master clock; SCK low). It owns its data pin, declares its framing (`Config.Format`: Philips for FMT low, left-justified for FMT high) and states its straps.

A chip declares its line on the peripheral (`i2s.Lines`: `SetRX`, `SetTX`) before `Configure`; the peripheral does the framing in PIO, for Philips I2S and left-justified alike, so no software realignment exists. The RX and TX data pins may be the same pin: the port then reads back what it sends (the digital loop).

```go
txDMA, _ := dma.Chip.ClaimPair()                                                // the DMA device's channels, claimed by the program: transmit pair (0,1) first,
rxDMA, _ := dma.Chip.ClaimPair()                                                // then receive (2,3); the port configures them only through the DMA device
prog, _ := pio.PIO0.Claim(i2s.PIOStateMachines, i2s.PIOSlots)                  // the PIO device's state machines 0,1 and instruction slots from 0, claimed by the program
port, _ := i2s.New(i2s.ClockPins{BCK: 10}, txDMA, rxDMA, prog)                  // the bus's pins: BCK, LRCK = BCK+1; the port touches only what it was handed
pcm1802.New(port, pcm1802.Config{DOUT: 13, MCLK: 14, Format: i2s.LeftJustified}) // the ADC's data pin, master clock pin and format
pcm5102a.New(port, pcm5102a.Config{DIN: 12})                           // the DAC's data pin; Philips
sysclock.Set(sysclock.MHz196_8)                                        // once, first, by the program: the system clock is x/devices/sysclock's
port.Configure(i2s.DefaultConfig())                                    // 48 kHz asked, 64-frame blocks: reads the clock, divider 8, 48,046.875 Hz
port.Start()
var s [i2s.MaxBlockFrames * 2]int32
for {
    b, err := port.Take()   // one half: b.RX received, b.TX to fill; yours until Release
    if err != nil { continue }
    n := i2s.Unpack(s[:], b.RX)
    i2s.Pack(b.TX, s[:n])
    port.Release(b)
}
```

**Hand-out.** `Take` gives one half at a time, `Release` gives it back. A second `Take` while a block is out is `ErrBlockHeld`; releasing a block that is not out is `ErrNotHeld`. The port allocates nothing after `New`. A block taken late is the newest one, the blocks skipped are counted (`Stats.Skips`), and a block released after the DMA has started on its halves again is counted (`Stats.LateReleases`): the transmit half is read by the DMA 124 word times (1.29 ms at 48,046.875 Hz, 64 frames) after the block completes, the receive half is overwritten 1.33 ms after it.

**RAM and polling.** `Ready` (polled port: services the DMA, then reports whether a block is waiting), `Take` and `Release`, with `service`, `rearm`, `health`, `i2sReadProgress`, `firstLowByteWord`, `handOut` and the block book (`take`, `release`), are RAM-resident (`//go:section .ramfuncs`) and call nothing that lives in flash: no runtime panic (every nil, bounds and slice check is written so that the compiler emits none: an explicit `p == nil` test, an unsigned loop index, an index masked to the array, a length clamped to the array), no `runtime.Gosched` (`Take` spins; a caller that shares its core with goroutines waits with its own `for !port.Ready() { runtime.Gosched() }`), no `memclr` or `memmove`. An audio core that polls `Ready` and runs its DSP from RAM fetches nothing from flash, so the other core's use of the flash cache cannot slow it, and it keeps running while core 0 erases or programs the flash. What must not run on that core during a flash write is everything else of the port: `Configure`, `Start`, `Stop`, `Stats`, `NewWindow`, `Clock`, `SampleRate`. The one flash address in the RAM code is an error's type word, which `Take` and `Release` return and never read; the memory-mapped registers are not flash. `scripts/check-ramfuncs.sh <image dir>` builds an image, disassembles every `//go:section .ramfuncs` function of the module in it and fails when one is linked outside RAM, calls anything but another checked function (through a bl, blx, a tail branch or a register), or loads an address inside the image's flash sections from its literal pool (a typecode excepted). A cycle count that starts at the poll that finds the block (`t0` before `Ready`) and stops after `Release` covers the port's own work as well as the caller's; `Clock.CyclesPerBlock(frames)` is its budget in system clock cycles (a core cycle is a system clock cycle).

**Health.** `Stats` (`x/devices/i2s/stats.go`) says for each figure what it counts, where, and whether it can be heard. `Stats.Hazards()` is the one to watch: it adds the events in which the DMA or the state machines handled audio the CPU had not handed over, or the stream broke, each audible as a click, and it reads 0 on a healthy port for as long as it runs. Its parts: `Skips` (the core noticed a finished block more than a block late: the blocks it never took repeat, because their transmit halves are played again as they were), `BusyHits` (a re-arm was refused, the channel was still running: a block repeats), `LateReleases` (a block was released after the DMA had started on its halves again: a half played or overwritten while the CPU held it), `TXStall` (the state machine ran out of transmit words: an underrun) and `RXStall` (the receive FIFO was full: an overrun). A missed block is repeated, never zeroed: the hand-out writes no buffer (`handOut`, held to it by `TestAMissedBlockRepeatsAndHandOutNeverWritesABuffer`). Also 0 on a healthy port: `SkewOdd` (channels swapped by an odd word offset). `Drops` is `Skips` plus the blocks given up after a refused re-arm, `Resyncs` the recoveries. `Stats.NoticeLagMax` (it was `LateMax`) is a window extreme (restart it with `NewWindow`): the most words the next receive channel had moved when `Take` noticed a finished block. A word is 10.4 µs at 48,046.875 Hz and a block 128 words, so 1 to 5 is 10 to 52 µs of the 1.33 ms before that channel finishes; it is how late the audio core is, not an error, and nothing in it can be heard. `Stats.RXBad` counts blocks in which a received word has bits set in the 8 bits under the 24-bit sample (zero on the wire); `RXBadWord` and `RXBadIndex` are the first such word of the latest such block. The 8 bits themselves are 144 dB or more below full scale, but the check cannot see a wrong bit anywhere else in a word, so a non-zero `RXBad` is a reason to look at the line, not proof that the audio is clean, and it is not part of `Hazards`.

**Clocks.** The system clock is not the port's: `x/devices/sysclock` owns it (`sysclock.Set(plan)` re-programs the PLL, once, from the program, and reads the clock back to check it) and `x/devices/sysfreq` reads it (`sysfreq.Hz()`: read-only register reads, decoded by `sysfreq.Decode`, an error for a clock it does not know; it holds no writer, and `x/devices/i2s` imports it and not `sysclock`). `i2s.Config` asks for a rate (`SampleRate`, with `MaxErrorPPM`); `Configure` reads `sysfreq.Hz()` and `Config.Resolve` derives the integer PIO divider (the state machines take 2 cycles per master clock period and 8 per bit clock period), or refuses with `ErrInvalidValue` when the nearest divider makes a rate further than `MaxErrorPPM` from the one asked for (`TestResolveRefusesASystemClockNoDividerFits`): no fallback, and the port has no way to change the clock (it imports no package with a clock writer: `go list -deps ./x/devices/i2s` lists `x/devices` and `x/devices/sysfreq` among EasyRobot's; `scripts/check-clock-owner.sh` is the land gate: it fails when `x/devices/i2s` (host or TinyGo build) depends on `x/devices/sysclock`, when any file of the package, tests included, names `CLOCKS`, `PLL_SYS` or `sysclock` outside a comment, or when `x/devices/sysfreq` calls a register write; it does not prove that no other route exists). The sample rate is what the divider makes, not what was asked: `port.SampleRate()` (and `Clock.FSHz()`) is exact, and every filter, tone or time in seconds is designed from it. `DefaultConfig` asks for 48 kHz within 2,000 ppm; at the owner's clock, `sysclock.MHz196_8` (12 MHz x 82 = 984 MHz, divided by 5 and by 1), that is one integer divider of 8, fs 48,046.875 Hz (+0.098 % on 48 kHz, +976 ppm), MCLK 12.3 MHz, BCK 3.075 MHz, a cycle budget per frame of 196.8 MHz / 48,046.875 Hz = 4,096; at TinyGo's own 200 MHz (`sysclock.MHz200`) divider 8 makes 48,828.125 Hz, 17,000 ppm off, and `Configure` refuses. The other plans are for comparison: `MHz196_5` (47,973.633 Hz at divider 8), `MHz172` (divider 7, 47,991.071 Hz) and `MHz61_44` (exactly 48,000 Hz, the only system clock that makes it with MCLK 256 fs, but with a 20-cycle bit clock the port's programs do not run, so `Configure` refuses it at 48 kHz). The I2C, SPI, UART and PWM dividers TinyGo computes from `machine.CPUFrequency()` run slow by sys/200 after `sysclock.Set` of a PLL plan (1.6 % at 196.8 MHz; see below); the runtime tick and USB do not depend on the system clock; the PLL switch is not tested on the board. `TestResolveMakesAnIntegerDividerOf256fsMCLKAnd64fsBCK` pins the dividers and rates; `TestDecodeReadsTheClockTheRegistersMake` and `TestWhatSetWritesIsWhatSysfreqReads` (in `sysfreq` and `sysclock`) pin the register decoding, which has not been read on a board. `port.Clock()` gives the plan, for the boot banner.

**TinyGo's peripherals after a PLL plan** (`x/devices/sysclock`). TinyGo derives the dividers of UART, I2C, SPI and PWM from `machine.CPUFrequency()`, a compile-time 200 MHz (`machine_rp2_2040.go:12`, `machine_rp2_clocks.go:12-13`) that a plan with a PLL (`sysclock.MHz196_8`) does not change, so they run slow by `Hz/200 MHz` (1.6 % at 196.8 MHz; the SPI and UART clock is `clk_peri`, which TinyGo sets to `clk_sys`, `machine_rp2_clocks.go:230-233`). `Plan.TinyGoFreq(want, machine.CPUFrequency())` is the frequency to hand `Configure` for the peripheral to run at `want` (400 kHz I2C at 196.8 MHz: ask 406,504 Hz), `Plan.TinyGoPeriod` the same for a PWM period; this is the one place the correction is made, and `TestTinyGoFreqKeepsI2CAndUARTOnRateAfterThePLLMoves` (in `x/devices/sysclock`) runs TinyGo's own formulas against it. Unaffected by a system clock change, from TinyGo 0.43.0's source: the runtime tick and `time` (the 1 MHz system timer is fed by the watchdog tick from the crystal: `Watchdog.startTick(xoscFreq)`, `machine_rp2_clocks.go:163`, `machine_rp2_2040.go:233-235`; `clk_ref` is the crystal, `machine_rp2_clocks.go:190`), USB (`pllUSB.init(1, 40, 5, 2)`, `machine_rp2_clocks.go:185`, `clkUSB` from it, `:211-216`) and the ADC clock (PLL_USB, `:218-221`). There is no cycle-counted delay in TinyGo's RP2040 code after start-up (the only `nop` loop waits for the core voltage, before the PLL is changed, `machine_rp2_clocks.go:195-200`). The PLL switch itself has not been run on a board with USB serial up.

**Helpers (any platform):** `i2s.Unpack`/`i2s.Pack` (slot words ↔ `int32` samples, saturating), `i2s.Split`/`i2s.Join` (interleaved ↔ left and right).

Checks run so far: the PIO programs, for both framings and the digital loop, on a host interpreter (waveform and data alignment); the hand-out, clock and chip declarations on the host; the RAM loop's functions against the flash-free rule; TinyGo builds for the Pico (`drivers/i2sloop`, `drivers/i2spass`). Not run on a board.

## Device Usage

Devices should accept these interfaces instead of `machine.*` types directly:

```go
// Device example
type Device struct {
    bus devices.I2C
    address uint8
}

func New(bus devices.I2C, address uint8) *Device {
    return &Device{bus: bus, address: address}
}
```

This allows the same device to work with:
- TinyGo microcontrollers (using `NewTinyGoI2C(machine.I2C0)`)
- Raspberry Pi Linux (using `NewLinuxI2C("/dev/i2c-1")`)
- Other platforms (with appropriate implementations)

## Build Tags

The implementations use build tags to select the correct code:

- `tinygo` - TinyGo implementations
- `!tinygo && linux` - Linux implementations
- `!tinygo && !linux` - Stub implementations

## Compatibility

These interfaces are compatible with `tinygo.org/x/drivers` patterns:
- `devices.I2C` matches `drivers.I2C` interface
- `devices.SPI` matches `drivers.SPI` interface
- `devices.Serial` matches `drivers.UART` interface

This means devices can work with both `tinygo.org/x/drivers` and this package's implementations.

### Spectrometer Interface

```go
type Spectrometer interface {
    NumWavelengths() int
    Wavelengths(dst vecTypes.Vector) vecTypes.Vector
    Measure(ctx context.Context, dst matTypes.Matrix) error
    WaitMeasurement(ctx context.Context, dst matTypes.Matrix) error
}
```

**Implementations:**
- `cr30.Device` - CR30 colorimeter/spectrometer (via serial port)

**Usage:**
```go
import (
    "github.com/itohio/EasyRobot/x/devices"
    "github.com/itohio/EasyRobot/x/devices/cr30"
    "github.com/itohio/EasyRobot/x/math/mat"
    "github.com/itohio/EasyRobot/x/math/vec"
)

// Create serial connection
serial, err := devices.NewSerialWithConfig("/dev/ttyUSB0", config)
if err != nil {
    // Handle error
}

// Create spectrometer device
dev := cr30.New(serial)
if err := dev.Connect(); err != nil {
    // Handle error
}

// Get number of wavelengths
numWl := dev.NumWavelengths()

// Get wavelengths
wlVec := vec.New(numWl)
dev.Wavelengths(wlVec)

// Measure with 1-row matrix (SPD values only)
dst := mat.New(1, numWl)
err := dev.Measure(ctx, dst)
spd := dst.Row(0).(vec.Vector)

// Measure with 2-row matrix (wavelengths + SPD)
dst2 := mat.New(2, numWl)
err = dev.Measure(ctx, dst2)
wavelengths := dst2.Row(0).(vec.Vector)
spd := dst2.Row(1).(vec.Vector)

// Wait for user-initiated measurement
err = dev.WaitMeasurement(ctx, dst)
```

