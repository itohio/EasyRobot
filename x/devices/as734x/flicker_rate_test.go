package as734x

import (
	"testing"
	"time"
)

// A sample rate of 0 or less has no sampling interval; it used to divide by zero (0) or give a negative interval.
func TestMeasureFlickerFrequencyRefusesANonPositiveRate(t *testing.T) {
	for _, rate := range []int{0, -1000} {
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("rate %d panicked: %v", rate, r)
				}
			}()
			d := New(new7341(), 0)
			d.variant = VariantAS7341
			if _, err := d.MeasureFlickerFrequency(time.Second, rate); err == nil {
				t.Errorf("rate %d: want an error", rate)
			}
		}()
	}
}
