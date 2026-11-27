//go:build k210

package kpu

import newkpu "github.com/itohio/EasyRobot/x/devices/k210/kpu"

// ClockHz is kpu.ClockHz (K210 only).
func ClockHz() uint32 { return newkpu.ClockHz() }
