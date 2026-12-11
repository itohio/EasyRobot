# Devices: rules for agents

A device is code that makes one piece of hardware work and be used. It is not a firmware program. Firmware is in `drivers/`.

Code citations are to commit 0ee98cdb (origin/main) as `path:line`, with the symbol named so the line can be found again.

## Scope

1. A device never changes shared chip state unless it is that device. It reads that state and refuses what it cannot use. A device configures another device only when it was handed that device, through that device's API, never its registers, and never a device it reached itself. This is dependency injection, the way SOLID's D (dependency inversion) is met here.
   Source: owner desk `desk/2026-12-11-er-driver-rules.md` answer 2 (15:00 EET), for the refusal; owner, `desk/2026-12-11-er-device-rules.md` answer 3 (23:54 EET): "I hand a device A a device B and device A configures device B so that device A can function ... device A never configures device B without being handed over. and never does it directly. is it called dependency injection by any chance?"; Leader's restatement in ER-DEVICE-RULES-3.
2. Only `x/devices/sysclock` sets the system clock. Every other device reads the clock and checks its own rate against it.
   Source: owner `decisions.md` 15:50 entry; `x/devices/sysclock/set_rp2040.go:24` `Set`; I2S-DRIVER.md C1.
3. A device handles only its own bus or peripheral, according to its config. Servo and motor configuring the PWM they are handed is the correct pattern: a device configures a device it was handed, through that device's API.
   Source: owner, `desk/2026-12-11-er-device-rules.md` answer 3 (23:54 EET): "servo and motor reconfigure the PWM they're handed. - well, that is what is intended!"; owner desk answer 1 (15:00 EET).
4. A chip device takes a bus or port interface and never a `machine.*` type.
   Source: `x/devices/pcm1802/pcm1802.go:55` `New(port i2s.Lines, cfg Config)`.
5. Only the peripheral that owns a bus imports `machine`.
   Source: `git grep '"machine"' 3ef6848b -- x/devices/i2s`: `rp2040.go` only.

## Construction and configuration

6. A constructor only records its arguments. It touches no hardware.
   Source: `x/devices/i2s/rp2040.go:176` `New` ("Nothing is touched until Configure"); TinyGo drivers `ds3231/ds3231.go:28` (v0.36.0).
7. Configure or Start sets the hardware. Nothing before them touches it.
   Source: `x/devices/i2s/rp2040.go:239` `Configure`; as rule 6.
8. Declare every hardware choice on the bus before Configure. A call after Start returns `ErrInvalidState`.
   Source: `x/devices/i2s/rp2040.go:187` `SetRX`, `:189` "declare a line while running: ErrInvalidState".
9. A config is a struct, and its zero value is a documented choice.
   Source: `x/devices/pcm1802/pcm1802.go:18` `Config`, `:23` "The zero value is Philips".
10. A chip device states the straps its board must give its pins.
    Source: `x/devices/pcm1802/pcm1802.go:72` `Straps()`.
11. Stop releases what Start claimed, so the same port can be configured again.
    Source: commit 24659c11 [LOFI-CLEAN-2]; `x/devices/i2s/rp2040.go:398` `Stop`.
12. Register bits are named constants, never magic numbers.
    Source: commit ef72f02b [LOFI-CLEAN-2].

## Errors and refusals

13. Invalid input returns an error that wraps the devices sentinel and names the device.
    Source: `x/devices/pcm1802/pcm1802.go:57` (`devices.ErrInvalidValue`).
14. Never substitute a default for an invalid setting.
    Source: owner `decisions.md` entry "no silent fallbacks" (15:45 entry); `pcm1802.go:57`.
15. Refuse a setting you cannot make exact. Never approximate it.
    Source: `x/devices/i2s/clock.go:102` `Clock.Validate` (integer divider and whole cycle counts); I2S-DRIVER.md F1.
16. A doc comment names only what exists.
    Source: I2S-DRIVER.md F12; fix `773d210c`.

## Clocks and rates

17. Take rates and timings from the clock plan, never from a TinyGo constant. When the program sets a system clock other than TinyGo's compile-time constant, request UART baud, I2C and SPI rates through the clock plan's correction.
    Source: `x/devices/sysclock/sysclock.go:85` `Plan.TinyGoFreq`, `:91` `TinyGoPeriod`; I2S-DRIVER.md T1; draft rules 10 and 20.
18. A rate is a float64 read from the plan. Never truncate it to an integer.
    Source: `x/devices/i2s/rp2040.go:233` `SampleRate()`; I2S-DRIVER.md T4.

## Bus interfaces

19. I2C is `Tx(addr uint16, w, r []byte) error`, the same signature as the tinygo.org/x/drivers I2C interface.
    Source: TinyGo drivers `i2c.go:16` (v0.36.0); `x/devices/INTERFACES.md` "I2C Interface".
20. SPI is `Tx(w, r []byte) error` and `Transfer(b byte) (byte, error)`. A single-byte transfer moves one byte only.
    Source: TinyGo drivers `spi.go:8`, `spi.go:12` (v0.36.0); `x/devices/INTERFACES.md` "SPI Interface".

## I2S and PIO

21. A PIO program does the framing. Software does not realign words after the DMA.
    Source: I2S-DRIVER.md F6; fix `773d210c`; test `TestPIOReceivesLeftJustifiedFramesWholeWithAnyConverterDelay`.
22. When RX and TX share a pin, set the TX direction last, or the pin ends as an input.
    Source: I2S-DRIVER.md F5; fix `773d210c`; test `TestPIODigitalLoopReturnsTheWordsSent` (`x/devices/i2s/pio_test.go`).
23. Every PIO state machine of one port shares one integer clock divider, so their clocks stay synchronous.
    Source: I2S-DRIVER.md F1; `x/devices/i2s/clock.go` `Clock.Validate` (integer divider).
24. Block words are `uint32` slot words with the sample in the top 24 bits. `Pack` and `Unpack` convert to and from saturating `int32` samples. The path uses no float.
    Source: `x/devices/i2s/i2s.go:125` `RX, TX []uint32`; `i2s.go:9` (Pack, Unpack); `INTERFACES.md` "Helpers".
25. A block's length is `Config.BlockFrames`, from 1 to `MaxBlockFrames`, fixed at Configure.
    Source: `x/devices/i2s/i2s.go:37` `MaxBlockFrames = 128`; `i2s.go:103` `BlockFrames int`.
26. A half-buffer is a slice of the port's own array, handed out by Take and not kept after Release.
    Source: `x/devices/i2s/book.go:79` `handOut`; I2S-DRIVER.md F9; `INTERFACES.md` "Hand-out".
27. Hot-path functions call no flash code, no `runtime.Gosched`, and no `memclr`. Each nil, bounds and slice check is written so the compiler emits none.
    Source: `x/devices/i2s/rp2040.go:438` `Take` comment ("never yields to the scheduler"); I2S-DRIVER.md L8c.
28. A closure or interface value on the audio path does not allocate. A function there takes its state as a parameter.
    Source: commit cf1693a7 [LOFI-PASS-1].
29. A word whose pad bits are not zero is counted and never passed on silently.
    Source: `x/devices/i2s/stats.go:35-38` `RXBad`; I2S-DRIVER.md R1; commit 72632198 (reverted the concealment).
30. Block bookkeeping (complete, take, restart) is pure logic with no hardware, and it is host-tested for alignment under any schedule.
    Source: commit 6d355346 [LOFI-CLEAN-1B]; `x/devices/i2s/book.go`.
31. A DMA half is handed out only between Take and Release. A second Take while one is out is an error, and so is releasing a half that is not out.
    Source: `x/devices/i2s/book.go:49` `ErrBlockHeld`, `:81` `ErrNotHeld`; `rp2040.go:452` `Take`; I2S-DRIVER.md F9.
32. A half the CPU has not handed over is never written. A missed block repeats and is counted.
    Source: `x/devices/i2s/book.go:79` `handOut` (writes nothing); I2S-DRIVER.md F10; fix `677542fa`.
33. A DMA channel is re-armed only when idle. A re-arm on a running channel is refused and counted.
    Source: commit 8f0b1818 (untagged); I2S-DRIVER.md F8.
34. The CPU releases a block within the DMA window: the transmit half is read 124 word times (1.29 ms at 48,046.875 Hz, 64 frames) after the block completes. A late release is counted, not silent.
    Source: I2S-DRIVER.md F9; `INTERFACES.md` "Hand-out".
35. The re-arm path runs from RAM and completes within one block (1.33 ms) of the completion it serves. Any late re-arm is a defect until it is counted and fixed.
    Source: I2S-DRIVER.md F11; `INTERFACES.md` "Hand-out".

## Health and testing

36. An audible failure is counted, and the count is visible through a Stats value the caller can read.
    Source: `x/devices/i2s/rp2040.go:562` `Stats()`; I2S-DRIVER.md F9; fix `685c9258`; commit e77c484b [LOFI-CORRUPT-1].
37. `Stats.Hazards()` reads 0 on a healthy port. Any non-zero value is a defect to fix, not a number to report.
    Source: `x/devices/i2s/stats.go:75` `Hazards()`, `:8` ("0 for as long as it runs").
38. Counters only grow. A counter has no reset flag, and `Stats()` takes no argument.
    Source: commit 8603b18c [LOFI-CLEAN-2]; `x/devices/i2s/rp2040.go:562` `Stats()`.
39. Logic that needs no hardware is host-tested in the same package before a device uses it.
    Source: owner `decisions.md` entry "first build i2s devices, then ensure they actually work" (12:08); commit 6d355346 [LOFI-CLEAN-1B].

## DMA (target: not yet built; a device of its own, not yet a package)

40. DMA is its own device, and it owns every DMA register, including the channel interrupt-enable bits and the chip-wide DMA IRQ. The program allocates the DMA channels and hands them to i2s; i2s configures them only through the DMA device's API, with zero DMA register access (owner 18:35).
    Source: owner decisions 18:35, "so, if i2s owns dma, then we must pass it dma device which it configures. i2s shouldn't configure dma itself directly."
41. A device that uses DMA (i2s, spi, ...) configures its transfers only through the DMA device's API, through an adapter, and never reads or writes a DMA register. It is handed the channel, and it does not configure DMA itself (owner 18:35).
    Source: owner decisions 18:35; owner desk answer 1 (15:00 EET): "dma can be used by anyone ... with a proper adapter".
42. DMA and its adapter never change the system clock or the device that uses them.
    Source: owner desk answer 1 (15:00 EET): "dma does not change system clock or i2s".
43. The landing gate checks that no package outside the DMA device touches a DMA register (owner 18:35). The handed-in rule of rule 1 is not a gate check; it is checked in review (owner desk answer 3, 23:54 EET).
    Source: owner decisions 18:35 (Leader's gate design); owner desk answer 3 (23:54 EET) for the review check.
