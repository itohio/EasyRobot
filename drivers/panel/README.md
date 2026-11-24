# CrowPanel 4.2" e-paper

Firmware for the Elecrow CrowPanel 4.2" (ESP32-S3-WROOM-1-N8R8, SSD1683, 400×300 black and white), built with TinyGo.

## Serial protocol

UART0 through the on-board CH340 (USB 1A86:7523), 115200 8N1. CR or LF ends a line.

| Line | Effect | Answer |
|---|---|---|
| `pattern full` | left 200 columns black, right 200 white, all 300 rows, full update; the controller then sleeps and the picture stays | `ok full`, or `err busy` if the controller's BUSY line never released |
| anything else | ignored | none |

A partial line waits for its terminator. Lines over 64 bytes are dropped.

## Pins

SCK GPIO12, MOSI GPIO11, CS GPIO45, D/C GPIO46, RES GPIO47, BUSY GPIO48 (high = busy), panel 3.3 V enable GPIO7 (high = on).

## Build and flash

```sh
go test ./drivers/panel/
tinygo build -target=drivers/panel/target/crowpanel42.json -size=short -o build/crowpanel.bin ./drivers/panel/cmd/crowpanel
tinygo flash -target=drivers/panel/target/crowpanel42.json -port "$(drivers/panel/findport.sh)" ./drivers/panel/cmd/crowpanel
```

`findport.sh` (macOS) finds the CH340 by USB identity and refuses unless exactly one is attached. Flashing erases the whole chip, including the factory firmware.

TinyGo's ESP32-S3 UART has no receive path, so `cmd/crowpanel` polls the UART0 receive FIFO directly. The target file selects UART0 as the serial port and leaves the radio out.

## Status

The firmware answers on the serial link. On the first board run (2026-11-24) every `pattern full` answered `err busy` after 1.1 s: BUSY did not release within 1 s of the reset. The picture has not been seen.
