package esp32s3cam

import "testing"

func TestExtLenRoundsJPEGDownAndRawUp(t *testing.T) {
	for _, tt := range []struct {
		jpeg bool
		n, w int
	}{{true, 1000, 992}, {true, 1024, 1024}, {false, 1000, 1024}, {false, 1024, 1024}, {false, 1, 32}} {
		if got := extLen(tt.jpeg, tt.n); got != tt.w {
			t.Errorf("extLen(%v, %d) = %d, want %d", tt.jpeg, tt.n, got, tt.w)
		}
	}
}
