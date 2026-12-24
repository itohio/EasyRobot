//go:build tinygo

package devices

import "machine"

// machine.I2C is used directly as I2C (and, where the port has target mode,
// I2CTarget).

// I2CTargetEvent is an I2C target-mode event.
type I2CTargetEvent = machine.I2CTargetEvent

const (
	// I2CReceive is the I2CTargetEvent for data written to this target by the controller.
	I2CReceive = machine.I2CReceive
	// I2CRequest is the I2CTargetEvent for the controller requesting data from this target.
	I2CRequest = machine.I2CRequest
	// I2CFinish is the I2CTargetEvent for the end of a transaction (stop or restart).
	I2CFinish = machine.I2CFinish
)
