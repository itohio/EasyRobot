package nmea

import (
	"math"
	"testing"
)

// The example of the NMEA 0183 GGA sentence: 4807.038,N is 48 degrees 07.038 minutes = 48.1173 degrees and
// 01131.000,E is 11 degrees 31.000 minutes = 11.516667 degrees.
func TestParseDMM(t *testing.T) {
	for _, c := range []struct {
		dmm, hemi string
		want      float64
	}{
		{"4807.038", "N", 48.1173},
		{"4807.038", "S", -48.1173},
		{"01131.000", "E", 11.516667},
		{"01131.000", "W", -11.516667},
		{"0000.000", "N", 0},
	} {
		got, err := parseDMM(c.dmm, c.hemi)
		if err != nil || math.Abs(float64(got)-c.want) > 1e-5 {
			t.Errorf("parseDMM(%q, %q) = %v, %v; want %v", c.dmm, c.hemi, got, err, c.want)
		}
	}
}

// A field with fewer than the two minute digits before the point must be refused, not panic.
func TestParseDMMShortFieldIsAnError(t *testing.T) {
	for _, in := range []string{".5", "5.0", "0.5", "x.00", "."} {
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("parseDMM(%q) panicked: %v", in, r)
				}
			}()
			if v, err := parseDMM(in, "N"); err == nil {
				t.Errorf("parseDMM(%q) = %v, nil; want an error", in, v)
			}
		}()
	}
}
