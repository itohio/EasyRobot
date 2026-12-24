package eskf_test

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/nav/eskf"
)

// The tilt update learns the gyro's bias by default: a sensor at rest that reads 10 mrad/s on x has it
// as GyroBias[0] after half a minute. With HoldGyroBias the update leaves the bias at the calibration's
// (Prior; zero without one), which is how a filter that estimates motion from the calibration alone is
// configured: the covariance then says the bias is not corrected, instead of a bias put back after the
// fact.
func Example_gyroBias() {
	for _, hold := range []bool{false, true} {
		c := eskf.DefaultConfig()
		c.HoldGyroBias = hold
		var f eskf.Filter
		if err := eskf.Init(&f, c); err != nil {
			panic(err)
		}
		for range 3000 {
			f.Update(0.01, [3]float32{0, 0, eskf.StandardGravity}, [3]float32{0.010, 0, 0})
		}
		fmt.Printf("HoldGyroBias %-5v: gyro bias x %.4f rad/s\n", hold, f.GyroBias[0])
	}
	// Output:
	// HoldGyroBias false: gyro bias x 0.0100 rad/s
	// HoldGyroBias true : gyro bias x 0.0000 rad/s
}
