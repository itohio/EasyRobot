//go:build rp2040

// Command adctrack is a simple ADC tracker for an RP2040: it reads one ADC pin at a fixed rate and prints, for every sample, the raw
// reading, an exponential moving average of it, and what the Bayesian online changepoint filter (x/math/filter/bocpd) makes of it. It uses
// only machine.ADC and the USB serial port: no DMA, PIO, I2S or clock change.
//
// The pin is ADC0, GP26 (adcPin): an edge pad of the RP2040-Zero that the lofi pedal's pin map leaves free (its signals are GP4 to GP8 and
// GP10 to GP15). The pedal has no pot, so wire a 10 k pot as a divider: one end to 3V3, the other to GND, the wiper to GP26. Turn it and
// watch Mean follow, RunLength fall to 0 at each turn and PRecent pulse.
//
// The rate is 30 Hz (period), the rate bocpd.HazardSensor assumes: 1/250 is "a level that changes about every 8 s at about 30 Hz". The
// filter is bocpd.Config{Hazard: HazardSensor, Recent: RecentDefault, K: DefaultK, Prior: {Kappa 1, Alpha 1, Beta 0}}: Beta, the squared
// noise of the signal, is learned from the first bocpd.LearnSamples = 64 samples (2.1 s: hold the pot still; the lines of that time show the
// running mean, the run length counts up, and PRecent is 0). The learning window also sets the level the first run starts at (Prior.Mu is
// left 0: it is the mean of the window), and a run born from a later change starts at the Mean reported just before it, so Mean does not
// carry the level of the start. No Beta constant fits a raw ADC count (they are in the units of the VL53L0X and the MPU-6050), and the noise
// of the RP2040's ADC with a pot's wiring is not a datasheet number, so it is measured. Hazard and Recent are the package's defaults for a
// level that holds for seconds (RecentDefault is 8 samples, 270 ms at 30 Hz). PRecent reads 0 for the first Recent samples after the
// learning window: no change has happened yet, so there is no pulse at start-up.
//
// KappaNew, the belief of a run born from a change in its start level, is left at its default (0 means bocpd.KappaNewDefault, 0.01): it
// settles the Mean at the level within a few noise sigmas by 10 samples after a step of any size, and passes the package's spike test (a
// 10-sigma outlier leaves the Mean within a sigma). For a pot moved in small steps (about as large as its noise), set KappaNew:
// bocpd.KappaNewBalanced (0.03) to detect more of them; it costs a larger error in the first samples after a big step and it does not meet
// the spike test (187 of 200 seeds against 190), so a noise spike can pull the Mean.
//
// The EMA is ma.Exponential with alpha 0.1 (emaAlpha): a time constant of about 9 samples, 0.3 s at 30 Hz, so that it is plainly smoother
// than the raw reading and plainly slower than Mean after a step: the reason to compare them.
//
// Serial, 115200 baud (any). One header line, then one line a sample, comma separated:
//
//	raw,ema,mean,precent,runlength
//
// raw is machine.ADC.Get, 16 bits (the 12-bit conversion shifted left by 4: 0 to 65520); ema and mean are in the same unit, precent is the
// probability of a change within the last Recent samples (0 to 1), runlength the samples since the most probable last change.
//
// Build: tinygo build -target=waveshare-rp2040-zero -o adctrack.uf2 ./drivers/adctrack
package main

import (
	"machine"
	"strconv"
	"time"

	"github.com/itohio/EasyRobot/x/math/filter/bocpd"
	"github.com/itohio/EasyRobot/x/math/filter/ma"
)

const (
	adcPin   = machine.ADC0 // GP26
	period   = time.Second / 30
	emaAlpha = 0.1
)

func main() {
	machine.InitADC()
	adc := machine.ADC{Pin: adcPin}
	if err := adc.Configure(machine.ADCConfig{}); err != nil {
		for {
			println("adctrack: ADC configure:", err.Error())
			time.Sleep(time.Second)
		}
	}

	f := bocpd.New(bocpd.Config{
		Hazard: bocpd.HazardSensor,
		Prior:  bocpd.Prior{Kappa: 1, Alpha: 1, Beta: 0}, // Beta 0: Beta and the first run's level Mu are learned from the first LearnN samples
		K:      bocpd.DefaultK,
		Recent: bocpd.RecentDefault,
		LearnN: bocpd.LearnSamples,
	})
	ema := ma.NewEMA(emaAlpha)

	time.Sleep(2 * time.Second) // let the USB serial port be opened
	say("# adctrack: ADC0 GP26 at 30 Hz; the first 64 samples learn the noise: hold the pot still")
	say("raw,ema,mean,precent,runlength")

	buf := make([]byte, 0, 64)
	next := time.Now()
	for {
		raw := adc.Get()
		x := float32(raw)
		e := ema.Process(x)
		f.Update(0, x)
		o := f.Output()

		buf = strconv.AppendUint(buf[:0], uint64(raw), 10)
		buf = append(buf, ',')
		buf = strconv.AppendFloat(buf, float64(e), 'f', 1, 32)
		buf = append(buf, ',')
		buf = strconv.AppendFloat(buf, float64(o.Mean), 'f', 1, 32)
		buf = append(buf, ',')
		buf = strconv.AppendFloat(buf, float64(o.PRecent), 'f', 3, 32)
		buf = append(buf, ',')
		buf = strconv.AppendInt(buf, int64(o.RunLength), 10)
		buf = append(buf, '\n')
		machine.Serial.Write(buf)

		next = next.Add(period)
		time.Sleep(time.Until(next))
	}
}

func say(s string) { machine.Serial.Write([]byte(s + "\n")) }
