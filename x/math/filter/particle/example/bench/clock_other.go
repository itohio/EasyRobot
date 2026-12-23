//go:build !rp2040

package main

// cpuHz is the core clock. It is ASSUMED, not read: the ESP32-S3's TinyGo runtime does not export it for the xiao-esp32s3 target, and 240 MHz is the
// default it runs at. cycles/update is only as true as this number.
const cpuHz uint32 = 240_000_000

// cpuNote says where cpuHz came from.
const cpuNote = "(assumed)"
