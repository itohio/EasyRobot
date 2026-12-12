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

// Kappa for the runs born from a change (Config.KappaNew; 0 means KappaNewDefault; never above Prior.Kappa). A run born from a
// change starts at the level the filter was reporting and believes in it for this many samples' worth, so after a step it is
// off by about KappaNew (new level - old level) / (KappaNew + n) at n samples: a smaller value settles cleaner after a big
// step, a larger one makes the fresh run's prediction narrower so a SMALL step is believed sooner. The figures are medians
// over 200 seeds (SPEC.md "Bias and start-up"): the bias at +1 and +10 samples is for the ADC example's 667-sigma step in
// sigma units (the noise floor of the Mean at +10 is 0.216 sigma; at +100 every value here is 0.072 to 0.084 sigma, half the
// error of an EMA with alpha 0.1), "1-sigma steps" is how many of 200 one-sigma steps are detected within 200 samples
// (unit scale / ADC scale; 75 / 76 before the Kappa change), and "spike test" is SPEC.md item 5, which a default must pass
// (190 of 200 seeds needed): a 10-sigma outlier leaves the Mean within 1 sigma from +10 to +100 samples after it. H = 1/250.
const (
	// KappaNewDefault is 0.01, the default: the smallest value that keeps the whole contract. Right after a 667-sigma step the
	// Mean is 3.2 sigma off at +1 and 0.23 sigma at +10 (an EMA 540 and 209 sigma); the spike test passes (190 of 200); 69 / 62
	// of 200 one-sigma steps are detected (a little fewer than the 75 / 76 before the change, median delay 7 either way) and
	// false alarms are 2.1 per 10,000. Do not go lower: 0.003 detects 46 / 46 of 200 and 0.001 only 34 / 34 (the filter's own
	// bound is 60).
	KappaNewDefault float32 = 0.01

	// KappaNewBalanced is 0.03: better small-step detection (81 / 80 of 200 one-sigma steps, 188 / 186 of 200 two-sigma steps)
	// for a slightly larger error right after a big step (9.8 sigma at +1, 0.24 sigma at +10, 10 percent above the noise
	// floor) and false alarms of 3.2 per 10,000. It does NOT meet the spike test: a 10-sigma outlier leaves the Mean within
	// 1 sigma in 187 of 200 seeds against the 190 required (a spike-free signal fails the same window in 14 of 200). For a
	// signal without outliers whose steps are small compared with its noise.
	KappaNewBalanced float32 = 0.03

	// KappaNewSensitive is 0.1: the best small-step detection (93 / 95 of 200 one-sigma steps, 189 / 189 of 200 two-sigma
	// steps) at the cost of the error right after a big step (32 sigma at +1, 0.35 sigma at +10, 61 percent above the
	// 0.216-sigma floor), more false alarms (4.2 per 10,000) and the spike test (186 of 200). For a signal whose steps are
	// about its noise (a slow level that drifts in small jumps) where the first ten samples after a big step are not read.
	KappaNewSensitive float32 = 0.1
)
