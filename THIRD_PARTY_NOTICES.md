# Third-party notices

EasyRobot's own code is under the repository's [LICENSE](LICENSE) (MIT, Copyright (c) 2021 Andrius Mikonis). This file lists the outside material
that the repository carries, with where it is, where it comes from, its licence and its copyright. Each file named in the first table opens
with the upstream notice, as comment lines, and says what was changed. The licence text of Apache-2.0 is in
[LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt); [NOTICE](NOTICE) holds the older attribution list and the data notes.

## Copied or derived (the file carries the notice)

| Path (under the repository root) | Upstream | Licence | Copyright | What is taken |
|---|---|---|---|---|
| `x/devices/camera/sensor/ov2640/ov2640.go` | espressif/esp32-camera v2.1.9, `sensors/private_include/ov2640_settings.h` (https://github.com/espressif/esp32-camera) | Apache-2.0 | 2015-2016 Espressif Systems (Shanghai) PTE LTD | the SVGA and UXGA mode tables and the register tables |
| `x/devices/camera/sensor/ov3660/ov3660.go`, `x/devices/camera/sensor/ov3660/tables.go` | espressif/esp32-camera v2.1.9, `sensors/private_include/ov3660_settings.h` | Apache-2.0 | none in the file or in the repository's LICENSE | default registers, format tables, ratio table |
| `x/devices/camera/esp32s3cam/lcdcam_esp32s3.go` | espressif/esp32-camera v2.1.9, `target/esp32s3/ll_cam.c` | Apache-2.0 | 2010-2020 Espressif Systems (Shanghai) PTE LTD | the LCD_CAM and GDMA register sequence |
| `x/devices/camera/sensor/ov2640/ov2640.go`, `x/devices/camera/sensor/ov2640/controls.go` | OpenMV, `ov2640.c` and `ov2640_regs.h` (https://github.com/openmv/openmv), as shipped in esp32-camera v2.1.9 | MIT | 2013/2014 Ibrahim Abdelkader | register names, the window, clock and format sequence, the white-balance gain scale |
| `x/devices/camera/sensor/ov3660/ov3660.go`, `x/devices/camera/sensor/ov3660/controls.go` | OpenMV, `ov3660.c`, as shipped in esp32-camera v2.1.9 (`sensors/ov3660.c`) | MIT | 2013/2014 Ibrahim Abdelkader | the reset, format, PLL, quality and control sequences |
| `x/devices/esp32s3/psram/psram.go`, `x/devices/esp32s3/psram/psram_esp32s3.go` | espressif/esp-idf v5.3.1, `components/esp_psram/system_layer/esp_psram_impl_octal.c`, `components/esp_rom/patches` (https://github.com/espressif/esp-idf) | Apache-2.0 | 2019-2024 Espressif Systems (Shanghai) CO LTD | the octal PSRAM start-up, MMU mapping, cache maintenance sequences |
| `x/devices/esp32s3/psram/rom_esp32s3.go` | espressif/esp-idf v5.3.1, `components/esp_rom/esp32s3/ld/esp32s3.rom.ld` | Apache-2.0 | none in the (generated) file | ROM function addresses |
| `x/devices/esp32i2s/rate.go` | espressif/esp-idf v5.3.1, `components/hal/i2s_hal.c`, through TinyGo's `src/machine/machine_esp32xx_i2s.go` | Apache-2.0 (ESP-IDF); BSD 3-Clause (TinyGo) | 2020-2023 Espressif Systems (Shanghai) CO LTD; 2018-2026 The TinyGo Authors | the fractional divider search |
| `x/devices/vl53l0x/tuning.go`, `x/devices/vl53l0x/testdata/tuning_default.txt`, package doc in `x/devices/vl53l0x/vl53l0x.go` | pololu/vl53l0x-arduino, `VL53L0X.cpp` (https://github.com/pololu/vl53l0x-arduino), after the STMicroelectronics VL53L0X API (STSW-IMG005) | MIT (Pololu); BSD 3-Clause (STMicroelectronics) | 2017-2022 Pololu Corporation; 2016 STMicroelectronics International N.V. | the 80 default-tuning register writes; the initialisation sequence follows Pololu's `init` |
| `x/devices/as734x/smux.go`, `x/devices/as734x/as734x_test.go`, package doc in `x/devices/as734x/device.go` | adafruit/Adafruit_AS7341, `Adafruit_AS7341.cpp` (https://github.com/adafruit/Adafruit_AS7341) | BSD (3 clauses) | 2019 Bryan Siepert for Adafruit Industries | the two 20-byte SMUX tables `setup_F1F4_Clear_NIR`, `setup_F5F8_Clear_NIR` |
| `x/math/colorscience/data/CIE_xyz_1964_10deg.csv` | CIE dataset "CIE 1964 colour-matching functions, 10 degree observer", DOI 10.25039/CIE.DS.sqksu2n5 (https://files.cie.co.at/Publications-datasets/CIE_xyz_1964_10deg.csv; original source ISO/CIE 11664-1:2019, Table 2) | CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/), as the dataset's metadata states | CIE 2019, International Commission on Illumination (CIE), Vienna, AT | the whole file; only the line endings differ (CRLF in the CIE file, LF here). The CSV cannot carry comment lines, so the notice is here and in [x/math/colorscience/data/README.md](x/math/colorscience/data/README.md). ShareAlike: the file stays under CC BY-SA 4.0 whatever the licence of the rest of the repository |
| `x/math/dsp/noise/bank_scratch_data.go` | Freesound, four CC0 recordings (the list is in [NOTICE](NOTICE)) | CC0 1.0 | none required | eight short excerpts |

The files above are the ones whose notice was added in the licence sweep ER-LICENCE-SWEEP-1, plus those of ER-VL53-NOTICE, ER-AS734X-NOTICE and
ER-AS734X-TEST-NOTICE. The OpenMV text in the files is the MIT permission text with the copyright line the OpenMV file headers give; OpenMV's own
LICENSE file could not be fetched when this was written (404 at the repository root), so the text is the standard MIT text and not a copy of that file.

The other data files in `x/math/colorscience/data` (`CIE_xyz_1931_2deg.csv`, `CIE_std_illum_A_1nm.csv`, `CIE_std_illum_D50.csv`,
`CIE_std_illum_D65.csv`) have not been checked against a source or a licence yet (ER-READ-CODE-16 could check only the 1964 file).

## Named for reading only (no notice carried; judged from the comments)

| Path | Mentions | Why it carries no notice |
|---|---|---|
| `x/devices/sysclock/plan_esp.go`, `plan_esp_test.go` | ESP-IDF `clk_tree_defs.h:143` | one descriptive sentence of a constant is quoted, with its source; nothing is transcribed |
| `x/devices/esp32s3/psram/psram_test.go` | ESP-IDF `spi_timing_set_pin_drive_strength`, read from a disassembly of the Arduino-ESP32 SDK's `libspi_flash.a` | a drive-strength value read from a compiled object; no source text is copied |
| `x/devices/vl53l0x/vl53l0x_test.go` | Pololu `VL53L0X::init` | the expected init traffic is the driver's own sequence, whose notice is in `tuning.go` |
| `x/devices/epd/uc8179/ladder/ladder.go`, `vendor_licence_test.go` | a vendor's tables | already handled in the repository: the tables are sent over the serial line and never compiled in |
