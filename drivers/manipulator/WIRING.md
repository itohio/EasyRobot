# Wiring the arm to a XIAO RP2040

Three servos, one board, USB-C to the host. Wire it once; the firmware and the host both name pads, so the same wiring works on a XIAO SAMD21.

| Servo | Signal pad | XIAO RP2040 GPIO | XIAO SAMD21 pin |
|---|---|---|---|
| 1 | **D8** | GPIO2 | PA07 |
| 2 | **D9** | GPIO4 | PA05 |
| 3 | **D10** | GPIO3 | PA06 |

The pad → pin tables are `x/devices/xiao/pads.go`; each board file (`board_rp2040.go`, `board_samd21.go`) fails to compile if its table disagrees with TinyGo's `machine.D8..D10` (TinyGo 0.43.0 `board_xiao-rp2040.go:20-22`, `board_xiao.go:18-20`).

## Top view

USB-C at the top. Pad positions are the XIAO footprint Seeed publishes (https://wiki.seeedstudio.com/XIAO-RP2040/, "Pin Map"; `ux/easyrobot/motion/ARM-RP2040-PINOUT.md` §2 read it and the TinyGo board file, and they agree). Check them against the silk screen on your board before you solder.

```
          ┌─ USB-C ─┐
   D0  ●  │         │  ●  5V
   D1  ●  │         │  ●  GND   ← servo power ground meets here
   D2  ●  │         │  ●  3V3
   D3  ●  │         │  ●  D10   ← servo 3 signal
   D4  ●  │         │  ●  D9    ← servo 2 signal
   D5  ●  │         │  ●  D8    ← servo 1 signal
   D6  ●  │         │  ●  D7
          └─────────┘
```

## Power

- **Servos on their own 5–6 V supply, never the XIAO's 5V pad.** Three servos can pull far more at stall than USB gives (a typical hobby servo draws hundreds of milliamps stalled; USB's budget is 500 mA) and a sag resets the board. [INFERENCE: the stall figure is general knowledge, not read from your servos' datasheet.]
- **One common ground.** Join the supply's ground, the XIAO's GND pad and every servo's ground. Without it the signal has no reference and the servos jitter or do nothing.
- Each servo's red wire goes to the supply, its brown or black to ground, its yellow or white to the signal pad.

## Signal level

The pads are 3.3 V (Seeed's specification for both boards). Most hobby servos read 3.3 V as a high. If one twitches or ignores the signal, put a level shifter or a 5 V buffer (for example one gate of a 74AHCT125) between the pad and that servo; do not feed 5 V into a pad.

## Pads to avoid

- **The 5V pad as a servo supply** (above).
- **D0, D6 and D7** have no timer output on the SAMD21 (`x/devices/xiao/xiao_pwm.go:73`), so a servo there would work on an RP2040 and not on a SAMD21. D6 and D7 are also the UART pads; the link to the host is USB, so the arm uses no UART.
- Anything the table above does not list is still a valid config: the host's config names the pads and the firmware opens PWM outputs on them, up to 12 servos. It refuses a pad name the board lacks, a pad named twice, and a pad with no PWM output (D0, D6, D7 on the SAMD21), each with its own error. A XIAO has 11 pads (D0 to D10), so 12 servos need another board.

## Host and firmware

- Host: `cmd/manipulator` sends pads `D8`, `D9`, `D10`. A raw `pin` number is refused: 8, 9, 10 would be pads D4, D5, D2 on a SAMD21 and no pad on an RP2040.
- Firmware: `tinygo flash -target=xiao-rp2040 ./drivers/manipulator` (add `-tags planar` or `-tags dh` for the kinematics modes).
