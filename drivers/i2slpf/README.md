# i2slpf: I2S passthrough with a low-pass filter you turn

An RP2040 passes audio from a PCM1802 ADC board to a PCM5102A DAC board through EasyRobot's IIR low-pass (`x/math/filter/iir`, a 2nd-order
Butterworth). The rotary encoder sets the cutoff (100 Hz to 20 kHz, 64 log-spaced steps, one step a detent), a click switches the filter on
and off, and a 128x64 OLED shows the output's waveform, standing still, with the cutoff, ON/OFF and the trace's gain. It tests the I2S port's
buffers and block DSP on the second core together.

Pins are the lofi pedal's:

| what | pins |
|---|---|
| I2S | BCK GP10, LRCK GP11, DOUT GP12 (to the DAC), DIN GP13 (from the ADC), MCLK GP14 (256 fs, for the ADC); 64-frame blocks; the ADC board's FMT0 pad open, so the PIO frames left-justified data. The clock is `sysclock.MHz196_8`: the program sets the PLL to 196.8 MHz (`sysclock.Set`), the port is asked for 48 kHz and derives the divider, 8, fs = 48,046.875 Hz (0.098 % over 48 kHz), MCLK 12.3 MHz, BCK 3.075 MHz. The filter is designed for that rate (`port.SampleRate()`) and the boot banner prints the clock |
| OLED | SSD1306 128x64 on I2C0, SDA GP4, SCL GP5, address 0x3C, 400 kHz (`x/devices/ssd1306.New`: no frame buffer, the screen is painted a page at a time through one 141-byte buffer that is the page's whole I2C transaction (window commands, then the 128 columns), no allocation after start; `NewWithBuffer` takes a 1 KB frame instead; tinygo-drivers' ssd1306 allocates about 1 KB per frame). TinyGo computes the I2C divider from a 200 MHz `machine.CPUFrequency()`, so the clock is asked for 406,504 Hz (`sysclock.Plan.TinyGoFreq`) to run at 400 kHz |
| encoder | A GP6, B GP7, push GP8, each with its pull-up; common to ground. 4 counts a detent. The knob's clockwise turn leads with B (lofi-pedal), the opposite of `x/devices/encoder`'s standard convention (A leads B counts up), so the firmware passes `i2slpf.EncoderConfig()` (`Reverse: true`): the pins stay as wired and clockwise raises the cutoff |

Build and flash:

    tinygo build -target=waveshare-rp2040-zero -o i2slpf.uf2 ./drivers/i2slpf

It starts with the filter on at 20 kHz (nearly transparent).

## How it is split

- **Core 1** (the port's blocks, `core1.Start`): `i2slpf.Filter.Block` runs EasyRobot's low-pass on both channels every block (filter on or
  off: off, the sections follow the signal, so switching on has no start-up transient and the cost is the same either way), sends the
  filtered words when on and the received words unchanged when off, feeds the scope ring, measures levels (`i2sloop.Meter`) and the cycles of
  the whole block. It reads one control word per block and applies a new step at the start of a block. Nothing on core 1 allocates.
- **Core 0**: encoder, button, serial commands, display, REPORT, and the one allocation step, copying the 64-step coefficient bank into the heap, before core 1 starts (no design runs at boot: the bank is a generated table).
- **The filter is EasyRobot's, in integers.** The design is a 2nd-order Butterworth state-variable section, `iir.DesignSVF(fc, iir.ButterworthQ, fs)`
  (float, soft-float 37 ms a step on this chip, so run on the host: `go generate ./x/devices/i2slpf` writes `bank_table.go` and a test requires it equal to the design); `iir.SVF` runs it: a TPT section in 32-bit integers (six multiplies, no 64-bit product, no call), the
  state with 5 extra fraction bits and the rounding remainders carried to the next sample (without that, a 100 Hz cutoff sticks in a limit cycle), the DC
  gain exactly 1. It replaced the Q30 biquad (`iir.Q30`, about 310 cycles a sample, 43k a block) at about 110 cycles a sample, 17k a block; its response
  is the Q30's within 0.01 dB. The float32 `iir.IIR` costs about 2700 cycles a sample on this chip (no FPU; measured: 349,469 cycles a block average
  against 266,666 budget at 200 MHz), so it cannot run on core 1.
- **RAM-resident core 1** (audio on core 1 only, the UI on core 0 only): `audio` itself, the port's `Ready`, `Take` and `Release` with the
  functions they call (`service`, `rearm`, `health`, `handOut`, the block book, `i2sReadProgress`), `Filter.Block` and `Filter.set`,
  `Scope.Feed`, `SVF.Process`, `SVF.Follow`, `SVF.Set`, `Meter.Block`, `Meter.add`, `Meter.Reset`, `Meter.CopyFrom` and `square` are in RAM
  (`//go:section .ramfuncs`), and the scope's counter is `runtime/volatile` (no `__atomic` libcall), so the audio core fetches no
  instruction from flash in its loop while core 0 draws, talks I2C or prints: the 16 KB flash cache is core 0's. None of them calls into
  flash: no runtime panic (the bounds and nil checks are written so that none is emitted), no `Gosched`, no `memclr` (the REPORT window is
  reset and copied with volatile word stores), no `memmove`; the only flash address left is an error's type word, which `Take` returns and
  never reads. Check: `scripts/check-ramfuncs.sh drivers/i2slpf` builds the image and fails when a RAM function calls into flash.
- **Core 1 never waits on core 0**: no lock or channel; `ctl` and `req` are single-writer volatile words, the scope ring is lock-free, and its
  only wait is the poll of the DMA block counter in `Ready`. Core 0 can still slow it through the shared bus and SRAM; `display off` shows how much.

## The display

Header: cutoff in Hz, ON/OFF, the trace's gain `xN` (a power of two that scales the trace to at most full height, so a quiet input is not
a flat line; amplitude is therefore read from `xN`). Below it: 128 samples of the output's left channel at 12 kHz (every 4th frame, 10.7 ms
across), starting at a rising zero crossing so a steady tone stands still; with no crossing in the window (silence, a very low tone) the trace
free-runs from the middle of the window. The right channel is on the DAC and in REPORT, not on the display.

## REPORT, once a second

    REPORT hz=<cutoff> step=<0..63> on=<0|1> sweep=<0|1> disp=<0|1> in L rms=<dBFS> pk=<dBFS> R rms= pk= out L rms= pk= R rms= pk= | outeq=<n> | core1 avg=<cycles> max=<cycles> budget=<cycles> blocks=<n> | hazards= skips= drops= resyncs= skewodd= busy= rxbad= lag= txstall= rxstall= lrel= | i2cerr=<n> heap=<n>

- `rms` and `pk`: over the second, dBFS (`-inf` for silence).
- `outeq`: word pairs where the sent word differs from the received one. 0 for a whole second means the signal passed bit-exact; it is 0 with the filter off (on, it is of course not).
- `core1`: the cycles of one block's whole path (the poll that finds it, the port's `Take` and `Release`, the filter, scope and meter), counted with core 1's own SysTick, against `budget`, the system clock cycles of one block's time (64 frames at 196.8 MHz and 48,046.875 Hz: 262,144). Acceptance is `max` at most half of `budget`, over the whole run.
- `hazards`: the port's `Stats.Hazards` over the second: `skips` (blocks repeated because the core was a block late), `busy` (re-arms the DMA refused: a block repeats), `lrel` (blocks released after the DMA had restarted on them: a half played or overwritten while held), `txstall` (the state machine ran out of transmit words: an underrun) and `rxstall` (the receive FIFO was full: an overrun), added. All of them can be heard as a click and all must be 0, as must `skewodd` (channels swapped by an odd word offset). `drops` is `skips` plus blocks given up after a refused re-arm; `resyncs` the recoveries; `rxbad` blocks with bits set in the 8 bits under the 24-bit sample (below -144 dBFS; a reason to look at the line). `lag` is not an error and not audible: the most words the next receive channel had moved when a finished block was noticed (a word is 10.4 us), the core's lateness in noticing.
- `i2cerr`: failed OLED transfers since start. `heap`: heap allocations since start-up finished; REPORT and the display allocate nothing, so it stays 0.

## Serial commands (so the cutoff can be stepped without the knob)

One per line on the same serial port:

| line | does |
|---|---|
| `sweep` / `sweep on` | the cutoff steps every 100 ms up and down the 64 steps, turning at the ends, until stopped; `REPORT` shows `sweep=1`; a turn of the knob also stops it |
| `sweep off` | stops the sweep, the cutoff stays where it is |
| `filter on` / `filter off` | the filter in or out (the click does the same) |
| `step N` | the cutoff step, 0 to 63 |
| `display off` / `display on` | core 0 stops (starts) drawing and sending to the OLED: no I2C traffic while off, `REPORT` shows `disp=0`. Compare `core1 avg/max` over 30 s each way: a difference is the other core's use of the flash cache and bus |

An unknown line is answered with the list. A ten-minute acceptance run is `sweep`, then every `REPORT` line read for `hazards skips drops busy lrel txstall rxstall skewodd`, `i2cerr` and `heap` all 0 and `core1 max` at most `budget/2`; the bypass run is `sweep off`, `filter off`, then 60 s of `outeq=0`.
