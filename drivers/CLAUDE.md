# Firmware: rules for agents

Firmware is a program. It uses devices (`x/devices/`), algorithms and other code, and it composes them. A device is not firmware. The device rules are in `x/devices/CLAUDE.md`.

Code citations are to commit 0ee98cdb (origin/main) unless a lofi-pedal commit is named.

1. Firmware composes devices through their interfaces. It hands each device the devices it needs (dependency injection), and it never reaches into another device's internals or registers.
   Source: owner desk answer 1 (15:00 EET): "driver is a program, it is a firmware that uses device, algorithms and other stuff"; owner desk answer 3 (23:54 EET): "is it called dependency injection by any chance?".
2. Firmware sets shared chip state, such as the system clock, only through that state's own device, once at start-up, before it configures any other device.
   Source: owner `decisions.md` 15:50 entry; `x/devices/sysclock/set_rp2040.go:24` `Set`; `x/devices/i2s/rp2040.go:236` ("it with sysclock.Set before this").
3. Core 1 makes no call into flash while it streams audio. The firmware images rely on this. A flash write runs only after core 1 has parked in RAM through `ServeInRAM`, which keeps the stream running. The pedal's flash path does this: `lofi-pedal` commit 34d8ada, `cmd/play/audio.go:99-100` calls `boot.I2SServeParked` (which calls `port.ServeInRAM`), and `cmd/play/flash.go:41` requests the park.
   Source: `x/devices/i2s/ram_rp2040.go:20` (park hand-shake), `:57` and `:67` `ServeInRAM`; I2S-DRIVER.md L8 and L8c; lofi-pedal 34d8ada `cmd/play/audio.go:99-100`, `cmd/play/flash.go:41`.
4. Core 1 runs the port, the filter and the taps. Core 0 never holds a buffer that core 1 waits on, and core 1 never waits on core 0.
   Source: I2S-DRIVER.md L10 (core split at `dc193ba2`).
5. The program allocates the DMA channels and hands them to i2s, which configures them only through the DMA device's API, with zero DMA register access (owner 18:35).
   Source: owner decisions 18:35.
