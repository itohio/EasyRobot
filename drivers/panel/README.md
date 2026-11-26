# CrowPanel 4.2" e-paper

Firmware for the Elecrow CrowPanel 4.2" (ESP32-S3-WROOM-1-N8R8, 400×300 black and white), built with TinyGo. The panel controller answers like a UC81xx-class part (BUSY low while busy, 0x04 power-on holding BUSY low about 300 ms); the driver type is still named `SSD1683`. The full update follows the vendor's global refresh (Elecrow 4.2" example 7, `lut_GC`).

## Serial protocol

UART0 through the on-board CH340 (USB 1A86:7523), 115200 8N1. CR or LF ends a line.

| Line | Effect | Answer |
|---|---|---|
| `pattern full` | powers the panel up from off as `boot` does, waits up to 1 s for BUSY high after the RES release (a command inside the reset busy is dropped), then sends `00 3F 4D`, `01 03 10 3F 3F 03`, `06 96 96 29`, `30 09`, `61 01 90 01 2C`, `82 05`, `50 97`, `60 22`, `E3 88`, 0x10 with an all-white old frame, 0x13 with the new frame (left 200 columns black, right 200 white, all 300 rows; bit 1 white), the five 42-byte GC tables on 0x20–0x24, and `17 A5` (auto sequence: power on, refresh, power off); waits up to 15 s for BUSY to go low and back high; then `07 A5` (deep sleep) | `ok full low_ms=<n>`, n = 1 ms samples BUSY read low after `17 A5`; `err busy low_ms=<n>` if BUSY stays low after the reset (nothing sent) or the refresh never pulls it low |
| `pattern partial` | calls 1 to 4 since the last full update: the same power-up and wait, then the same setup with `50 D7`, the window `44 00 31`, `45 00 00 27 00`, `4E 00`, `4F 00 00`, 0x13 with 2000 white bytes (the top 40 rows), the five 42-byte DU tables on 0x20–0x24 and `17 A5`; waits up to 15 s for BUSY low and back high; no deep sleep. Once the count is 4 or more, the call runs the `pattern full` body instead. An `ok partial` adds one to the count; an `ok full` (from any full-update command) sets it to 0; `err busy` leaves it unchanged | `ok partial low_ms=<n> count=<k>` (k = 1–4), `ok full low_ms=<n> count=0` on the full call, `err busy low_ms=<n> count=<k>` with the unchanged count |
| `pattern page` | the `pattern full` update with an all-white old plane and the example roster page as the new plane: nine lines black on white in font8x8 (8×8, glyph bytes LSB leftmost, mirrored into panel bit 7), left margin 8, glyph tops at y = 8, 24, 40, 72, 88, 104, 136, 152, 168; an `ok page` sets the partial count to 0, `err busy` leaves it | `ok page low_ms=<n>` or `err busy low_ms=<n>` |
| `pattern window` | the fast window: it moves the bar from x 160–239, y 96–103 (where the window before it left the bar) to the window x 40–119, y 184–223, drawn with tinygui's `examples/framebuffer` (white 80×40, black 80×8 at y 200), packed MSB left, bit 1 white, placed at frame bytes 5–14 of rows 184–223 in an otherwise white page. After the power-up and the wait for BUSY high: the partial setup (`50 D7`), 0x10 with the old glass (white page, bar at x 160–239, y 96–103) and 0x13 with the new page, both over the whole glass (after a power-up both planes hold whatever the RAM came up with); then partial mode on (`91`) for the box that holds both bars, `90 00 28 00 EF 00 60 00 DF 01` (x 40–239, y 96–223), the five DU tables, `17 A5`, a wait for the low pulse, partial mode off (`92`); no deep sleep. An `ok window` is a partial update and adds one to the count; `err busy` leaves it | `ok window low_ms=<n> count=<k>`; `err busy low_ms=<n> count=<k>` |
| `pattern march` | steps the bar `FillRectangle(x, 200, 80, 8)` through x 40, 160, 280 and back to 40 (the positions do not overlap; the first step starts from the bar `pattern window` left at x 40). Each step is the `pattern window` fast update: the power-up and the wait, the partial setup (`50 D7`), 0x10 with the white page and the bar it clears, 0x13 with the white page and the bar it draws (the 8-row band drawn with tinygui's `examples/framebuffer`), both over the whole glass, partial mode on (`91`) for the box that holds both bars (y 200–207: `90 00 28 00 EF 00 C8 00 CF 01` for 40→160, `90 00 A0 01 67 …` for 160→280, `90 00 28 01 67 …` for 280→40), the DU tables, `17 A5`, the wait, `92`; no full update. It answers after the first cycle of three steps, then keeps stepping until the next command line arrives; a failed step ends the march with an `err busy` line. Each ok step adds one to the count | `ok march low_ms=<slowest step> count=<k>`; `err busy low_ms=<n> count=<k>` |
| `pattern path` | one mark `FillRectangle(x, y, 40, 24)`, drawn with tinygui's `examples/framebuffer`, sliding with the controller kept powered. Opening clear (what the glass shows is unknown): the power-up and the wait, the partial setup (`50 D7`), 0x10 with the target page inverted and 0x13 with the white page and the mark at (40, 40), so every pixel is driven to its target; partial mode on over the whole glass (`90 00 00 01 8F 00 00 01 2B 01`), the vendor DU tables, power on (`04`), refresh (`12`), `92`; the supplies stay on. Each step, with no reset, setup or power cycle: 0x10 with the mark it clears, 0x13 with the mark it draws 1 across and 1 down (whole planes), `91`, `90 00 00 01 8F 00 00 01 2B 01` (the whole glass, the opening's box, not the box around the two marks), the DU tables on 0x20–0x24 with phase bytes `03`, `03`, `8C`, `43`, `03` (3 frames each, except 0x22, the black-to-white table: a pixel the mark leaves has old bit 0 (black) and new bit 1 (white), and its drive is level VDL for 12 frames), `12`, `92`. The position stays in x 40–320, y 40–240; an axis whose next step would leave that range reverses. No full update, no delay. It answers after four steps with the slowest step (not the opening), then keeps stepping until the next command line arrives; any command line or a failed step sends power off (`02`) first. The opening sets the count to 0, each ok step adds one | `ok path low_ms=<slowest step> count=<k>`; `err busy low_ms=<n> count=<k>` |
| `probe` | samples BUSY, pulses RES, waits up to 1 s; only if BUSY released, sends 0x12 and waits up to 1 s; no RAM write, no refresh | `probe before=<0\|1> after_res=<0\|1> res_wait=<ok\|timeout> after_swreset=<0\|1\|skipped> swreset_wait=<ok\|timeout\|skipped>` |
| `rail` | samples BUSY as a plain input, 1 ms after its pull-down goes on, 200 ms after GPIO7 goes low, and 200 ms after GPIO7 goes high again; no RES, no SPI; leaves GPIO7 high | `rail before=<0\|1> pulldown=<0\|1> power_off=<0\|1> power_on=<0\|1> off_ms=200` |
| `hiz` | samples BUSY; releases SCK, MOSI, CS, D/C and RES to inputs with no pull; samples 200 ms after GPIO7 goes low; restores the lines; samples 200 ms after GPIO7 goes high; no SPI, no RES pulse; leaves GPIO7 high | `hiz before=<0\|1> power_off=<0\|1> power_on=<0\|1> off_ms=200` |
| `pins` | drives GPIO7 low, then high (1 ms settle each), reading `GPIO.IN` and `GPIO.IN1` each time, then reads IO_MUX and FUNC_OUT_SEL of GPIO7 and GPIO48; leaves GPIO7 high; no other line touched | `pins 7=<low><high> inL=<hex> in1L=<hex> inH=<hex> in1H=<hex> mux7=<hex> sel7=<hex> mux48=<hex> sel48=<hex>` |
| `boot` | drives CS high and D/C, SCK, MOSI and RES low; GPIO7 low for 1 s, then high; samples GPIO32 at the end of each; after 20 ms holds RES low 20 ms, then high; samples BUSY at 0, 10, …, 2000 ms; restores the lines; no SPI | `boot g32_off=<0\|1> g32_on=<0\|1> low_at=<ms\|-1> last=<0\|1> off_ms=1000 step_ms=10 window_ms=2000` |
| `edge` | the same power-up as `boot` (without the GPIO32 samples), then samples BUSY at 0, 1, …, 2000 ms after RES goes high; restores the lines; no SPI | `edge low_at=<ms\|-1> high_at=<ms\|-1> edges=<n> last=<0\|1> off_ms=1000 step_ms=1 window_ms=2000` |
| `long` | the same power-up as `edge`, then samples BUSY at 10, 20, …, 30000 ms after RES goes high; restores the lines; no SPI | `long idle_at=<ms\|-1> edges=<n> last=<0\|1> off_ms=1000 step_ms=10 window_ms=30000` |
| `soft` | the same power-up as `edge`; samples BUSY at RES high (t=0); restores the lines (SPI routing back); at 1 ms sends the single byte 0x12 (D/C low); samples BUSY at 1, 2, …, 2000 ms | `soft low_at=<ms\|-1> high_at=<ms\|-1> edges=<n> last=<0\|1> cmd_ms=1 off_ms=1000 step_ms=1 window_ms=2000` |
| `soft0` | `soft` without the byte: the same power-up, the same restore at t=0, the same sampling | `soft0 low_at=<ms\|-1> high_at=<ms\|-1> edges=<n> last=<0\|1> cmd_ms=-1 off_ms=1000 step_ms=1 window_ms=2000` |
| `pon` | `soft` with the byte 0x04 instead of 0x12 | `pon low1=<ms\|-1> high1=<ms\|-1> low2=<ms\|-1> high2=<ms\|-1> last=<0\|1> cmd_ms=1 off_ms=1000 step_ms=1 window_ms=2000` |
| anything else | ignored | none |

A partial line waits for its terminator. Lines over 64 bytes are dropped.

## Pins

SCK GPIO12, MOSI GPIO11, CS GPIO45, D/C GPIO46, RES GPIO47, BUSY GPIO48 (high = busy), panel 3.3 V enable GPIO7 (high = on).

Buttons (`buttons.go`, host-tested, not yet wired into the firmware): menu GPIO2, exit GPIO1, rotary down GPIO4, confirm GPIO5, rotary up GPIO6, input with pull-up, pressed reads low. `Buttons.Poll(nowMs)` returns at most one debounced `Press` or `Release` per call (a level must hold 20 ms; a held key gives one `Press`); it does not allocate.

## Demo firmware

`cmd/demo` is the demo firmware (own binary; `cmd/crowpanel` is unchanged). `drivers/panel/demo` draws the scenes through tinygui's `examples/framebuffer` in 30-row bands. Scene 1 is the title plate with the common furniture (title band, 2 px rule, footer ticks and word, 2 px frame); scene 2 is Type: the sentence `Sphinx of black quartz, judge my vow` at 32, 16, 10 and 5 px letters (x 16, cap tops y 44, 96, 134, 166, size labels ending x 384; the 32 px line reads `Judge my vow` and the 16 px line `Sphinx of black quartz`, whole phrases, because the whole pangram does not fit those faces before the label; the 10 px and 5 px lines keep the whole pangram), a 1 px rule at y 186 and a three-line 5 px paragraph. `cmd/demo` loops scene 1 for 6 s and scene 2 for 10 s (`Show`, dwell counted from the end of the refresh); each scene enters with one full refresh (`Boot.FullFrame`, the `pattern full` path) and nothing redraws until the dwell ends; no serial. The keys (input with pull-up, pressed reads low) steer the loop: rotary down GPIO4 next scene and rotary up GPIO6 previous scene (both wrap, each with its full refresh at once), confirm GPIO5 pause or resume (paused, the dwell clock stops; down and up step a frame of an animated scene, and do nothing in the two static scenes), exit GPIO1 scene 1 running from any state; menu GPIO2 does nothing yet. A press acts at a step boundary, never during a refresh: the refresh's delays poll the keys, so a press that lands inside one is queued (one per key) and applied after it. A key already down at boot is ignored until it is let go once. Build: `tinygo build -target=drivers/panel/target/crowpanel42.json -ldflags "-X main.buildID=<id>" ./drivers/panel/cmd/demo`; flash it with the same flags as `crowpanel`.

Faces: tinyfont v0.6.0 (`go.mod`; its `tinygo.org/x/drivers v0.31.0` is listed as indirect) for FreeSans and Picopixel, and font8x8 for the small lines. Cap height is the glyph `H` at scale 1, measured from the font tables; ux's sizes map to the nearest face. The licences are the ones shipped with each face; check them before the demo is distributed.

| Role | ux size | Face | Cap px | Licence |
|---|---|---|---|---|
| Wordmark (`EasyRobot`) | about 56 | FreeSans Regular 18 pt, scale ×2 | 52 (ascenders 50) | GPLv3 (`freesans/gplv3.txt`, "made by GNUFreeFont"; no embedding exception is shipped) |
| Size32 | 32 | FreeSans Regular 24 pt | 34 | GPLv3, as above |
| Size16, subtitle | 16 | FreeSans Regular 12 pt | 18 | GPLv3, as above |
| Title band | 16 | FreeSans Bold 12 pt | 18 | GPLv3, as above |
| Size10 | 10 | FreeSans Regular 9 pt | 13 | GPLv3, as above |
| Small (footer, id line, size labels) | 8 | font8x8 (`demo/font8x8.go`), 8×8 cells | 7 | public domain (Daniel Hepper's font8x8, from the IBM VGA fonts; header of `font8x8_basic.h`); `·` and `×` added in the same style |
| Tiny | 5 | Picopixel (tinyfont, "by Sebastian Weber") | 5 | none shipped in the module for this font (the module's own code is BSD 3-clause) |

The FreeSans and Picopixel faces hold ASCII only. The wordmark `EasyRobot` at ×2 is 326 px wide (ink x 37–362, 31 px of air each side inside the frame; ux's mock has 302 px at 56 px letters) and 68 px tall (ink y 100–167, baseline y 150, capitals 52 px). Other fits: FreeSans Regular 12 pt ×3 is cap 54 and 333 px wide, Bold 12 pt ×3 is 369 px, Bold 18 pt ×2 is 354 px; Regular 24 pt ×2 is 434 px and does not fit. proggy 7 px, used for the small lines until `24c0eb35`, read as grey blobs on camera and is no longer in the build.

## Build and flash

```sh
go test ./drivers/panel/
tinygo build -target=drivers/panel/target/crowpanel42.json -size=short -o build/crowpanel.bin ./drivers/panel/cmd/crowpanel
tinygo flash -target=drivers/panel/target/crowpanel42.json -port "$(drivers/panel/findport.sh)" ./drivers/panel/cmd/crowpanel
```

`findport.sh` (macOS) finds the CH340 by USB identity and refuses unless exactly one is attached. Flashing erases the whole chip, including the factory firmware.

TinyGo's ESP32-S3 UART has no receive path, so `cmd/crowpanel` polls the UART0 receive FIFO directly. The target file selects UART0 as the serial port and leaves the radio out.

## Status

The firmware answers on the serial link. On the first board runs (2026-11-24):

- every `pattern full` answered `err busy` after 1.1 s while the full update waited for BUSY low; with the active-low waits it answered `ok full` after 16.25 s, which means BUSY showed no low pulse after the SSD1683 refresh command; with the UC81xx command set it answered `ok full low_ms=4` after 1.14 s; waiting for BUSY high before 0x04 made it `ok full low_ms=4` after 1.54 s; with the vendor full update it answered `ok full low_ms=1151` after 2.31 s;
- the first `pattern partial` answered `ok partial low_ms=558 count=1` after 1.64 s;
- the first `pattern page` answered `ok page low_ms=1151` after 2.40 s;
- the first `pattern window` (a DU partial after the power-up) answered `ok window low_ms=558 count=1` after 1.68 s and left speckle over the whole glass; with a white base before the DU window it answered `ok window low_ms=552 count=1` after 2.89 s and still left grey speckle; as one full update it answered `ok window low_ms=1152 count=0` after 2.35 s; as the fast window in partial mode over both written planes it answered `ok window low_ms=559 count=1` after 1.75 s; moving the bar to x 40–119, y 200–207 it answered `ok window low_ms=559 count=1` after 1.75 s;
- the first `pattern march` answered `ok march low_ms=559 count=3` after 5.04 s;
- the first `pattern path` answered `ok path low_ms=559 count=5` after 8.46 s; kept powered with 9-frame steps it answered `ok path low_ms=222 count=4` after 2.92 s, and with 7-frame steps `ok path low_ms=182 count=4` after 2.67 s, and with 6-frame steps it answered `ok path low_ms=162 count=4` after 2.57 s, and with 5-frame steps it answered `ok path low_ms=142 count=4` after 2.58 s, and with 4-frame steps it answered `ok path low_ms=123 count=4` after 2.49 s, and with 3-frame steps it answered `ok path low_ms=103 count=4` after 2.37 s, and with a 1-by-1 step on the 3-frame tables it answered `ok path low_ms=103 count=4` after 2.36 s, and with the clearing table at 6 frames `ok path low_ms=162 count=4` after 2.64 s;
- `probe` answered `probe before=1 after_res=1 res_wait=timeout after_swreset=skipped swreset_wait=skipped`;
- `rail` answered `rail before=1 pulldown=1 power_off=1 power_on=1 off_ms=200`;
- `hiz` answered `hiz before=1 power_off=1 power_on=1 off_ms=200`;
- `pins` answered `pins 7=01 inL=bc002c07 in1L=0001b980 inH=bc002c87 in1H=0001b981 mux7=00001a00 sel7=00000100 mux48=00001a00 sel48=00000100`;
- `boot` answered `boot g32_off=1 g32_on=1 low_at=0 last=1 off_ms=1000 step_ms=10 window_ms=2000`;
- `edge` answered `edge low_at=0 high_at=1 edges=1 last=1 off_ms=1000 step_ms=1 window_ms=2000`;
- `long` answered `long idle_at=-1 edges=0 last=1 off_ms=1000 step_ms=10 window_ms=30000`;
- `soft` answered `soft low_at=0 high_at=5 edges=1 last=1 cmd_ms=1 off_ms=1000 step_ms=1 window_ms=2000`, three more times identically;
- `soft0` answered `soft0 low_at=0 high_at=1 edges=1 last=1 cmd_ms=-1 off_ms=1000 step_ms=1 window_ms=2000`, three times identically;
- `pon` answered `pon low1=0 high1=325 low2=-1 high2=-1 last=1 …`, then `high1=307`, then `high1=306`.

Until `boot`, BUSY read high throughout: with the pull-down on, and with GPIO7 low, including while the panel lines were released. The GPIO7 pad follows its drive, and GPIO48 is set up as a GPIO input (MCU_SEL 1, FUN_IE on). After the power-up from off with RES held low, BUSY reads low at the instant RES goes high, then high from 1 ms on, and stays high for at least 30 s. The byte 0x12 at 1 ms keeps BUSY low until 5 ms every time; without it BUSY rises at 1 ms every time. The byte 0x04 at 1 ms keeps BUSY low for about 300 ms. With the vendor full update the auto sequence holds BUSY low for 1151 ms, which is a refresh-length busy. Whether the glass changed has not been checked.
