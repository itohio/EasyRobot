package bocpd

// This file holds only constants, so the package's names can be read (and vetted) without the filter.
// Every value says which application it is for and where its number comes from. A value with no source is not here.

// Hazard is the chance of a change at any one sample: 1 / (sample rate x seconds between real changes).
//
// A LARGER hazard believes a change sooner: it detects faster and false-alarms more.
// A SMALLER hazard trusts long calm runs: it is slower to believe a change and false-alarms less.
// The assumed rates and intervals below are application assumptions of this package, not measurements.
const (
	// HazardBursty is 1/50: a signal that switches state about every half second at about 100 Hz,
	// 1 / (100 Hz x 0.5 s). For the MPU-6050 gyro or accelerometer at its 100 Hz setting (x/devices/mpu6050,
	// Config.SampleRate) following a motion class, a gait phase or a gesture. Move it up for a
	// jerkier signal, down if every short change it reports is noise.
	HazardBursty float32 = 1.0 / 50

	// HazardSensor is 1/250, the default: a level that changes about every 8 s at about 30 Hz,
	// 1 / (30 Hz x 8 s) = 1/240, rounded. For the VL53L0X distance read at its 33 ms timing budget
	// (x/devices/vl53l0x; a distance to a wall or an obstacle that moves every few seconds). The
	// same value suits any 10 to 100 Hz sensor whose level holds for several seconds.
	HazardSensor float32 = 1.0 / 250

	// HazardSlow is 1/1000: a level that changes about every 100 s at about 10 Hz,
	// 1 / (10 Hz x 100 s). For the MPU-6050's die temperature (Config.Scale gives deg C, x/devices/mpu6050)
	// and any drift-like quantity (a supply or battery voltage, if one is wired up) polled at a few Hz.
	// Move it down for a quantity that is flat for hours; up if you need to catch a change within seconds.
	HazardSlow float32 = 1.0 / 1000
)

// Beta is Prior.Beta, the squared noise scale of the signal in its own unit, with Prior.Alpha = 1: Beta = Alpha x sigma^2.
// If the noise is bigger than Beta the filter sees changes that are not there; if it is much smaller it misses real steps.
// The figures are datasheet values for the sensor alone: a robot with motors and vibration is noisier, so a
// measured value or the filter's own learning (Prior.Beta = 0) is preferred where one can be had.
const (
	// BetaNormalised is 1: the signal has been scaled to unit noise (sigma = 1).
	BetaNormalised float32 = 1

	// BetaVL53L0XIndoor33ms is 2401 mm^2 (sigma 49 mm): the VL53L0X (x/devices/vl53l0x, millimetres) indoors with
	// no infrared, 33 ms timing budget, gray 17 % target at 70 cm: standard deviation 7 % of distance =
	// 49 mm. ST datasheet DS11555 Rev 6, section 6.3.1, Table 13 (the sigma grows with distance: nearer is quieter).
	BetaVL53L0XIndoor33ms float32 = 2401

	// BetaVL53L0XIndoor66ms is 1764 mm^2 (sigma 42 mm): as above with a 66 ms timing budget, gray target at 70 cm,
	// 6 % of 700 mm. DS11555 Rev 6, Table 13.
	BetaVL53L0XIndoor66ms float32 = 1764

	// BetaVL53L0XOutdoor33ms is 2304 mm^2 (sigma 48 mm): 5 klx sunlight, 33 ms, gray target at 40 cm,
	// 12 % of 400 mm. DS11555 Rev 6, Table 13.
	BetaVL53L0XOutdoor33ms float32 = 2304

	// BetaVL53L0XOutdoor66ms is 1296 mm^2 (sigma 36 mm): 5 klx sunlight, 66 ms, gray target at 40 cm,
	// 9 % of 400 mm. DS11555 Rev 6, Table 13.
	BetaVL53L0XOutdoor66ms float32 = 1296

	// BetaMPU6050Accel94Hz is 1.4464e-3 (m/s^2)^2 (sigma 0.0380 m/s^2): the accelerometer (x/devices/mpu6050 gives
	// m/s^2) with the DLPF at 94 Hz (DLPF94Hz). The datasheet's noise density is 400 ug/sqrt(Hz) (+-2 g range,
	// 1 kHz output rate, PS-MPU-6000A-00 Rev 3.4, accelerometer specifications); sigma = 400e-6 x sqrt(94) x 9.80665.
	// The bandwidth is taken as the DLPF corner (an approximation: the true noise bandwidth is a little larger).
	BetaMPU6050Accel94Hz float32 = 1.4464e-3

	// BetaMPU6050Accel21Hz is 3.2313e-4 (m/s^2)^2 (sigma 0.0180 m/s^2): as above with the DLPF at 21 Hz (DLPF21Hz),
	// 400e-6 x sqrt(21) x 9.80665.
	BetaMPU6050Accel21Hz float32 = 3.2313e-4

	// BetaMPU6050Gyro98Hz is 7.6154e-7 (rad/s)^2 (sigma 8.727e-4 rad/s = 0.05 deg/s): the gyroscope (x/devices/mpu6050
	// gives rad/s) with the DLPF at 94 Hz (gyro bandwidth 98 Hz, DLPF94Hz). The datasheet gives the total RMS noise
	// 0.05 deg/s for DLPF_CFG = 2 (the table words it 100 Hz; the gyro bandwidth is 98 Hz), +-250 deg/s range (PS-MPU-6000A-00 Rev 3.4, gyroscope specifications),
	// converted to rad/s.
	BetaMPU6050Gyro98Hz float32 = 7.6154e-7

	// BetaMPU6050Gyro20Hz is 1.5231e-7 (rad/s)^2 (sigma 3.903e-4 rad/s = 0.0224 deg/s): as above with the DLPF at
	// 21 Hz (gyro bandwidth 20 Hz, DLPF21Hz); from the datasheet's noise density 0.005 deg/s/sqrt(Hz) at 10 Hz:
	// 0.005 x sqrt(20) deg/s, converted to rad/s (the same density gives 0.0495 deg/s at 98 Hz, matching the datasheet's 0.05).
	BetaMPU6050Gyro20Hz float32 = 1.5231e-7
)

// Recent is Config.Recent: PRecent is the probability of a change within the last Recent samples, so it is a pulse
// Recent samples wide after a change. A larger value makes a wider, longer-lasting pulse and a slower reaction to
// a second change inside it.
const (
	// RecentFast is 4: 40 ms at 100 Hz. For a control loop that has to react within a few samples of a step.
	RecentFast = 4

	// RecentDefault is 8: 80 ms at 100 Hz, 270 ms at 30 Hz. The default; long enough to see on a poll every few samples.
	RecentDefault = 8

	// RecentSlow is 16: 1.6 s at 10 Hz. For slow signals read by a task that looks at the filter a few times a second.
	RecentSlow = 16
)

const (
	// LearnSamples is 64: the samples used to learn Beta when Prior.Beta is 0 (the least that meets SPEC.md's tolerance).
	LearnSamples = 64

	// DefaultK is 32: the run lengths kept.
	DefaultK = 32
)

// KappaNewRun is 0.01: the samples' worth of belief in the level that a run born from a change starts with
// (Config.KappaNew = 0 means this; it is never larger than Prior.Kappa, which is the first run's). A run born from a
// change starts at the level the filter was reporting just before (not at Prior.Mu) and, after n samples at the new level
// L, is off by KappaNew (L - start) / (KappaNew + n): a belief of one sample (Kappa 1) leaves, for the ADC
// example's 667-sigma step, 223 sigma at +1 and 55 sigma at +10; at 0.01 the same run is
// off by 3.2 sigma at +1 (the step's first sample is a surprise by nature), 0.23 sigma at +10 (the noise floor is 0.22)
// and 0.076 sigma at +100 (floor 0.072), in sigma units, median of 200 seeds (SPEC.md "Bias and start-up", AFTER).
//
// What a smaller value costs: the fresh run's prediction is wider, so a small step is believed later and a flicker is
// believed less. The share of 1-sigma steps detected within 200 samples is 93/200 at 0.1, 81 at 0.03, 69 at 0.01 (75 before
// this change), 46 at 0.003 and 34 at 0.001; the median delay stays 7 down to 0.001; false alarms per 10,000 fall from 3.3 to
// 2.1 at 0.01. The 4-sigma and 2-sigma figures do not move down to 0.003. 0.01 is the smallest value whose +10 error is
// within 10 percent of the zero-Kappa floor while keeping the 1-sigma detection above the existing bound (>= 30 percent,
// 60 of 200); raise it toward 0.03 to detect small steps more, lower it for a signal whose steps are hundreds of sigma.
const KappaNewRun float32 = 0.01
