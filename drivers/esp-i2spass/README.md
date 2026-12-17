# esp-i2spass

I2S pass-through on an ESP32-S3: a PCM1802 ADC board in, a PCM5102A DAC board out, 48 kHz, 64-frame blocks. What the ADC receives goes out to the
DAC unchanged. It is the ESP counterpart of `drivers/i2spass` (RP2040), with the same chip drivers.

Not run on a board yet: it builds, and the logic it uses is tested on the host.

## Wiring

GPIO numbers on the S3 (they avoid the strapping pins 0, 3, 45, 46, the USB pins 19 and 20, and the flash and PSRAM pins):

| Signal | S3 pin | Goes to |
|--------|--------|---------|
| BCK    | GPIO4  | both boards' BCK |
| LRCK   | GPIO5  | both boards' LRCK |
| MCLK   | GPIO6  | the PCM1802's SCKI (the I2S block's own 256 fs clock) |
| DOUT   | GPIO7  | the PCM1802's DOUT |
| DIN    | GPIO8  | the PCM5102A's DIN |

Straps, as `pcm1802.Straps()` and `pcm5102a.Straps()` give them: PCM1802 with FMT0 open (24-bit left-justified), the PCM5102A with SCK low (its PLL
locks to BCK, no master clock) and XSMT high. Both boards share ground.

## Build and flash

```
tinygo build -target=esp32s3-generic -o esp-i2spass.bin ./drivers/esp-i2spass
tinygo flash -target=esp32s3-generic ./drivers/esp-i2spass
```

The program prints a line on the USB serial port only when something fails (`esp-i2spass: <what>: <error>`, once a second); silence is a running
pass-through. The ESP32-C6 does not build this program: it is tagged `esp32s3`, asks for the S3's 240 MHz plan (the C6 has one plan, 160 MHz) and
uses pins chosen for the S3.

## Choosing the clock precision

Whether the sample clock must be exact is the program's choice, not the port's: `Config.MaxErrorPPM` is how far the rate the port makes may be from
`Config.SampleRate`, and `Configure` refuses a rate further off. The choices are `i2s.MaxErrorExact` (0), `i2s.MaxErrorAudio` (2,000 ppm, 3.46 cents,
the default) and `i2s.MaxErrorLoose` (20,000 ppm). `precision` in `main.go` is where this program picks one.

- **ESP32-S3 and C6:** TinyGo divides a fixed 160 MHz source by a fractional divider, so most rates come out exact. 48,000 Hz and 44,100 Hz are
  exact; 48,828 Hz comes out 2.56 ppm fast, so `MaxErrorExact` refuses it and `MaxErrorAudio` accepts it (`esp32i2s.ExampleCheck_precise` and
  `ExampleCheck_approximate`). 167 rates between 8 and 192 kHz are refused at any precision, because TinyGo's own arithmetic divides by zero on them
  (`esp32i2s.Rate`). `Port.SampleRate()` reports the rate actually made.
- **RP2040:** the rate is the system clock over an integer divider, so the clock decides: 48 kHz from 196.8 MHz is 48,046.875 Hz (976.6 ppm fast),
  which `MaxErrorAudio` takes and `MaxErrorExact` refuses; the exact rate needs a 196.608 MHz clock (`i2s.ExampleConfig_Resolve_approximate`).

The examples run with `go test ./x/devices/i2s/ ./x/devices/esp32i2s/ -run Example -v`.
