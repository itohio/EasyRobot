# i2sloop golden: a bit-exact capture of the i2s port

A separate image from `drivers/i2sloop`, so that the loopback test is untouched. The port's receive line is its own transmit pin (GP12, I2S framing
on both lines; `x/devices/i2s` accepts one pin for both, and `drivers/i2sloop -tags digitalloop` already uses it): no converter and no cable, so
what the DMA and the PIO sent comes back whole. There is no analog noise, and a capture can be compared bit for bit.

The audio core sends a pseudo-random word stream, a function of the word's index since the start (`gold.Word`, 24 random bits, low byte clear).
Blocks 16 to 79 (64 blocks, 4096 frames) are recorded, words sent and words received; when they are in, the core finds the lag (how many words late
the received stream is) and from then on counts every received word that is not the word sent that many words before (`bad`).

## Capture

    tinygo build -target=waveshare-rp2040-zero -o i2sloop-dl.uf2 ./drivers/i2sloop/golden
    # flash it, then on the serial port (115200, any):
    cat /dev/cu.usbmodemXXXX > run.txt &          # GOLD lines once a second: blocks, lag, checked, bad and the i2s counters, all cumulative
    printf 'dump\n' > /dev/cu.usbmodemXXXX         # within a second: GOLDEN header, 4096 'D i txL txR rxL rxR' lines, GOLDEN end, a GOLD line

## Check and compare (host)

    go run ./drivers/i2sloop/golden/goldcheck run.txt            # every word sent is the stream's; every word received is the word sent
                                                                 # lag words before; every counter in the last GOLD line is 0, except
                                                                 # late and hazards, which may be 1 (see below)
    go run ./drivers/i2sloop/golden/goldcheck before.txt after.txt   # both good, and the same window, lag and words, bit for bit, and every
                                                                 # counter (and the lag) equal to the other capture's

The allowance: the image's own lag search (`FindLag`, run once by the audio core at block 79, when the window is complete) takes about
330,000 cycles from flash, more than the 262,144 of a block, so that one block is released late: every capture of this image shows late=1 and
hazards=1, and nothing else. By construction it happens once per run. `go test ./drivers/i2sloop/golden/goldcheck` holds the rule to real
captures of the baseline and of a refactored step.

It prints `bit-identical` (exit 0), or the first word that differs (exit 1): its index, frame, channel, and the two values. A log that lost a line
or lacks the end line is refused, not compared. Host tests: `go test ./drivers/i2sloop/golden/...` (the synthetic pair: identical, and one word
flipped; the real captures; late=2, a flipped word and a lag change refused).
