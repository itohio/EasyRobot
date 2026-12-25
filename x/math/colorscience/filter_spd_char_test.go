package colorscience

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// filterCases are (name, channel) pairs that reach every branch of FilterSPDFromChannel.
func filterCases() (names []string, channels []SensorChannel) {
	add := func(name string, c SensorChannel) {
		names = append(names, name)
		channels = append(channels, c)
	}
	base := SensorChannel{CenterWL: 550, FWHM: 40}
	for _, shape := range []int{0, 1, 2, 3, 7, -1} {
		for _, asym := range []float32{0, 0.5, -1, 1, 1.5, -1.5, 3, -3} {
			c := base
			c.FilterShape, c.Asymmetry = shape, asym
			add(fmt.Sprintf("shape %d asymmetry %g", shape, asym), c)
		}
	}
	for _, fwhm := range []float32{0, -10} {
		for _, shape := range []int{0, 3} {
			c := base
			c.FWHM, c.FilterShape = fwhm, shape
			add(fmt.Sprintf("shape %d FWHM %g", shape, fwhm), c)
		}
	}
	return names, channels
}

func filterGolden() string {
	wl := vec.NewFrom(430, 470, 500, 520, 530, 540, 545, 550, 555, 560, 570, 580, 600, 640, 700)
	names, channels := filterCases()
	var b strings.Builder
	for i, c := range channels {
		spd := FilterSPDFromChannel(c, wl)
		fmt.Fprintf(&b, "%s: wl %d", names[i], len(spd.Wavelengths()))
		for _, v := range spd.Values() {
			fmt.Fprintf(&b, " %.5g", v)
		}
		b.WriteByte('\n')
	}
	return b.String()
}

// TestFilterSPDFromChannelCharacterisation pins the response of every filter shape (an unknown shape is a Gaussian) for
// symmetric, shifted and clamped asymmetries and for an invalid FWHM, against testdata/filter_spd.golden (set
// FILTER_GOLDEN_UPDATE=1 to rewrite it after an intended change). Pinned oddities, not endorsed: the Gaussian shape (and an
// unknown one) ignores Asymmetry, the others shift their centre by Asymmetry·σ/10.
func TestFilterSPDFromChannelCharacterisation(t *testing.T) {
	got := filterGolden()
	if os.Getenv("FILTER_GOLDEN_UPDATE") != "" {
		if err := os.WriteFile("testdata/filter_spd.golden", []byte(got), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile("testdata/filter_spd.golden")
	if err != nil {
		t.Fatal(err)
	}
	if g, w := strings.Split(got, "\n"), strings.Split(string(want), "\n"); !slices.Equal(g, w) {
		t.Errorf("responses differ from testdata/filter_spd.golden:\n--- got ---\n%s--- want ---\n%s", got, want)
	}
}

// An empty wavelength vector gives an empty 2-row SPD.
func TestFilterSPDFromChannelWithoutWavelengths(t *testing.T) {
	spd := FilterSPDFromChannel(SensorChannel{CenterWL: 550, FWHM: 40}, vec.NewFrom())
	if spd.Len() != 0 {
		t.Errorf("Len = %d, want 0", spd.Len())
	}
}
