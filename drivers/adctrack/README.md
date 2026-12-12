# adctrack: an ADC tracker for the RP2040

Reads one ADC pin, ADC0 (GP26), at 30 Hz and prints, for every sample, the raw reading, an exponential moving average of it (alpha 0.1) and the Bayesian online changepoint filter's estimate (`x/math/filter/bocpd`), side by side as CSV over the USB serial port. It uses only the ADC and the serial port. The comment at the top of `main.go` says why each setting was chosen.

## Wiring (Waveshare RP2040-Zero)

A 10 k potentiometer as a voltage divider:

| pot | board pad |
|---|---|
| one outer end | `3V3` |
| the other outer end | `GND` |
| the wiper (middle pin) | `GP26` (ADC0) |

Hold the board with the USB-C port at the top and components up: on the left edge, from the top, the pads are `5V`, `GND`, `3V3`, `GP29`, `GP28`, `GP27`, `GP26`, `GP15`, `GP14` (the order and the pad names are taken from the lofi pedal's README, which marks them unconfirmed against a board in hand: read the silkscreen). Do not use `5V`: the ADC input must stay at or under 3.3 V.

## Build and flash

From the repository root, with TinyGo installed:

    tinygo flash -target=waveshare-rp2040-zero ./drivers/adctrack

If the board is not found, hold BOOT while plugging in the USB cable (or while tapping RESET), then run the same command; or build the image and copy it to the `RPI-RP2` drive that appears:

    tinygo build -target=waveshare-rp2040-zero -o adctrack.uf2 ./drivers/adctrack

## Read it

The image waits 2 seconds after it starts so that the serial port can be opened, then prints. Open the port (115200 baud; the USB port ignores the rate):

    screen /dev/cu.usbmodemXXXX 115200          # macOS; on Linux /dev/ttyACM0
    # or, to keep a file:  cat /dev/cu.usbmodemXXXX > adc.csv

Find the name with `ls /dev/cu.usbmodem*`. It prints two header lines and then one line about every 33 ms:

    # adctrack: ADC0 GP26 at 30 Hz; the first 64 samples learn the noise: hold the pot still
    raw,ema,mean,precent,runlength
    20011,20011.4,20011.4,0.000,1

| column | meaning |
|---|---|
| `raw` | the ADC reading, 16 bits: the 12-bit conversion shifted left by 4, 0 to 65520 |
| `ema` | exponential moving average of `raw`, alpha 0.1 (a time constant of about 9 samples, 0.3 s), same unit |
| `mean` | the changepoint filter's estimate of the level, same unit |
| `precent` | the probability of a change within the last 8 samples, 0 to 1 |
| `runlength` | samples since the most probable last change |

What to expect:

- **First 64 samples (about 2 s): hold the pot still.** The filter learns the noise from them; `precent` is 0 and `runlength` counts up.
- **Then `precent` stays 0 for the first 8 samples**, no start-up pulse, and stays near 0 while the pot is still.
- **Turn the pot a step and hold it.** `precent` goes to about 1 for a few samples and `runlength` drops back to a small number then counts up again. `mean` jumps to the new level within a sample or two while `ema` takes about a second to arrive; some tens of samples later both agree, and `mean` is the steadier of the two.
- **A small turn, no larger than the noise,** may not register as a change.

The numbers are from a host replay of the same filter on synthetic data, not from a board.

## Going back

When you are done, flash your own image again; this one stays running until you do.
