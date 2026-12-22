# i2sloop: I2S loopback test

Article: [I2S out on an RP2040 with a PCM5102A](https://itohi.com/blog/i2s-out-tinygo-rp2040-pcm5102a/).

An RP2040 sends L and R sines at -6 dBFS (48 and 24 samples a period: 1 kHz and 2 kHz at 48,000 Hz, 1,017.25 Hz and 2,034.51 Hz at the 48,828.125 Hz the port really runs at; the banner prints them) through its I2S port (no marker: it is a click; the `lat` command sends one, once), receives them back, and prints a
`REPORT` line a second with what the loop did: latency, levels, gain, THD+N, DC, channel swap, sign errors, glitches, lost or repeated
blocks. It uses only the I2S peripheral (`x/devices/i2s`) with the `pcm1802` and `pcm5102a` chip devices and the USB serial port; the signal and the analysis are `x/devices/i2sloop`, which
has host tests.

Pins and settings are the lofi pedal's: PCM1802 ADC (left-justified, 24-bit) on GP13, PCM5102A DAC (I2S, FMT low) on GP12, BCK GP10, LRCK GP11, MCLK GP14
(256 fs), 64-frame blocks, the port polled on core 1. The clock is the owner's (`sysclock.MHz196_8`: the system clock set to 196.8 MHz from the PLL by `sysclock.Set`, 48 kHz asked of the port: divider 8, 48,046.875 Hz, MCLK 12.3 MHz); the banner prints the system clock, the divider, fs, BCK and MCLK, and the straps each chip expects.

Run it: build and flash, patch the DAC board's L and R outputs into the ADC board's L and R inputs (common ground; a series capacitor per channel
if the ADC board has none), open the serial port, read `REPORT`.

    tinygo build -target=waveshare-rp2040-zero -o i2sloop.uf2 ./drivers/i2sloop

With `-tags digitalloop` the port reads its own data pin (GP12) back, in I2S framing, with no converter and no cable. The report then shows what the port alone does to a signal on both channels: it should be bit for bit (`thdn` very low, `sign` 0, `glitch` 0, and in a capture the received words equal the sent ones). A noise floor that is still there with this build is in the port; one that is gone is in the converter board or its input.

    tinygo build -target=waveshare-rp2040-zero -tags digitalloop -o i2sloop-digital.uf2 ./drivers/i2sloop

`REPORT lat=<frames>f/<µs>us|none wordoff=<words> swap=<0|1> L <fields> R <fields> | skips= drops= skewodd= rxbad= lag= late= busy= txstall= rxstall= hazards=`, per channel:
`tx`/`rx` the tone's peak in dBFS, `gain` dB, `shift` the nearest whole bits of gain, `thdn` dB (everything but the tone against it; about -90 is a
clean pair), `dc` 24-bit counts, `sign` samples with the wrong sign against the sent sine (`n/a` when there is no `lat`: it is compared at the latency), `glitch` sample steps beyond the tone's slope,
`step` block-to-block phase jumps (a block lost or repeated). `skips drops skewodd rxbad late busy txstall rxstall hazards` are the port's own counters over the second (`hazards` is their audible sum, 0 on a healthy loop), `lag` its window's worst lateness in words.
`lat` (send it over the serial port) makes the next capture a latency measurement: it sends the marker, one click, in its first frame, and the REPORT after it has `lat=`; the others say `lat=none`.
`swap=1` with an odd `wordoff` is the received stream one word late.

`dump N` (send it over the serial port) prints the first N frames of the last capture, raw: `D <frame> <txL> <txR> <rxL> <rxR>`, the slot
words in hex (after `lat`, frame 0 is the marker's), then `DUMP end`.
