# i2slpf: I2S passthrough with a low-pass filter you turn

An RP2040 passes audio from a PCM1802 ADC board to a PCM5102A DAC board through EasyRobot's IIR low-pass (`x/math/filter/iir`, a 2nd-order
Butterworth). The rotary encoder sets the cutoff (100 Hz to 20 kHz, 64 log-spaced steps, one step a detent), a click switches the filter on
and off, and a 128x64 OLED shows the output's waveform, standing still, with the cutoff, ON/OFF and the trace's gain. It tests the I2S port's
buffers and block DSP on the second core together.

Pins are the lofi pedal's:

| what | pins |
|---|---|
| I2S | BCK GP10, LRCK GP11, DOUT GP12 (to the DAC), DIN GP13 (from the ADC), MCLK GP14 (12.288 MHz = 256 fs, for the ADC); 48 kHz, 64-frame blocks; the ADC board's FMT0 pad open, so the port realigns left-justified data |
| OLED | SSD1306 128x64 on I2C0, SDA GP4, SCL GP5, address 0x3C, 400 kHz (`x/devices/ssd1306`: one frame buffer that is the bus transfer, no allocation after start; tinygo-drivers' ssd1306 allocates about 1 KB per frame) |
| encoder | A GP6, B GP7, push GP8, each with its pull-up; common to ground. 4 counts a detent |

Build and flash:

    tinygo build -target=waveshare-rp2040-zero -o i2slpf.uf2 ./drivers/i2slpf

It starts with the filter on at 20 kHz (nearly transparent).

## How it is split

- **Core 1** (the port's blocks, `core1.Start`): `i2slpf.Filter.Block` runs EasyRobot's `iir.IIR` on both channels every block (filter on or
  off, so switching on has no start-up transient and the cost is the same either way), sends the filtered words when on and the received
  words unchanged when off, feeds the scope ring, measures levels (`i2sloop.Meter`) and the cycles of the whole block. It reads one control
  word per block; a new step is applied at the start of a block with `iir.SetCoeffs` from coefficients `i2slpf.NewBank` designed beforehand on
  core 0 with `iir.NewButterworthLowPass`. Nothing on core 1 allocates.
- **Core 0**: encoder, button, display, REPORT, and the one allocation-heavy step, building the bank, before core 1 starts.
- The filter code is **not RAM-resident**: it is float32 (the RP2040 has no FPU, so soft-float library calls in flash) and core 0 never writes
  flash in this program, so nothing stops core 1 fetching from flash. The cost is in REPORT's `core1 avg/max` against `budget`.

## The display

Header: cutoff in Hz, ON/OFF, the trace's gain `xN` (a power of two that scales the trace to at most full height, so a quiet input is not
a flat line; amplitude is therefore read from `xN`). Below it: 128 samples of the output's left channel at 12 kHz (every 4th frame, 10.7 ms
across), starting at a rising zero crossing so a steady tone stands still; with no crossing in the window (silence, a very low tone) the trace
free-runs from the middle of the window. The right channel is on the DAC and in REPORT, not on the display.

## REPORT, once a second

    REPORT hz=<cutoff> step=<0..63> on=<0|1> sweep=<0|1> in L rms=<dBFS> pk=<dBFS> R rms= pk= out L rms= pk= R rms= pk= | outeq=<n> | core1 avg=<cycles> max=<cycles> budget=<cycles> blocks=<n> | skips= drops= resyncs= skewodd= busy= rxbad= late= | i2cerr=<n> heap=<n>

- `rms` and `pk`: over the second, dBFS (`-inf` for silence).
- `outeq`: word pairs where the sent word differs from the received one. 0 for a whole second means the signal passed bit-exact; it is 0 with the filter off (on, it is of course not).
- `core1`: the cycles of one block's whole work (filter, scope, meter), counted with core 1's own SysTick, against `budget`, the core cycles of one block's time (64 frames at 48 kHz, 125 MHz: 166,666). Acceptance is `max` at most half of `budget`, over the whole run.
- `skips drops resyncs skewodd busy rxbad late`: the port's counters over the second (`late` its worst lateness), as in i2spass. `busy` is block re-arms the DMA refused.
- `i2cerr`: failed OLED transfers since start. `heap`: heap allocations since start-up finished; REPORT and the display allocate nothing, so it stays 0.

## Serial commands (so the cutoff can be stepped without the knob)

One per line on the same serial port:

| line | does |
|---|---|
| `sweep` / `sweep on` | the cutoff steps every 100 ms up and down the 64 steps, turning at the ends, until stopped; `REPORT` shows `sweep=1`; a turn of the knob also stops it |
| `sweep off` | stops the sweep, the cutoff stays where it is |
| `filter on` / `filter off` | the filter in or out (the click does the same) |
| `step N` | the cutoff step, 0 to 63 |

An unknown line is answered with the list. A ten-minute acceptance run is `sweep`, then every `REPORT` line read for `skips drops resyncs skewodd busy rxbad`, `i2cerr` and `heap` all 0 and `core1 max` at most `budget/2`; the bypass run is `sweep off`, `filter off`, then 60 s of `outeq=0`.
