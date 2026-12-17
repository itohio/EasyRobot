package demo

import ui "github.com/itohio/tinygui"

// Scene 2, Type (ux/PANEL-DEMO.md): four specimens at 32, 16, 10 and 5 px
// letters, each with its size in the Small face at the right margin, a 1 px
// rule, and a 5 px paragraph of three lines. The 32 px and 16 px faces cannot
// carry the whole pangram in the 330 px before the label, so those two lines
// carry a whole phrase of it ("Judge my vow", "Sphinx of black quartz"); no
// line is ever cut mid-phrase and the faces are not shrunk.
const (
	typeX      = 16  // left margin of every line
	typeRight  = 384 // right margin: the size labels end here
	typeRuleY  = 186 // the 1 px rule above the paragraph
	paraBase   = 200 // baseline of the paragraph's first line
	paraLineDy = 7   // Picopixel's line advance
)

// specimens are the four lines, top is the y of the cap line (ux's y), so the
// baseline is top plus the face's cap rise (see capRise).
var specimens = [...]struct {
	face  *ui.Face
	top   int
	text  string
	label string
}{
	{&Size32, 44, "Judge my vow", "32 px"},
	{&Size16, 96, "Sphinx of black quartz", "16 px"},
	{&Size10, 134, "Sphinx of black quartz, judge my vow", "10 px"},
	{&Tiny, 166, "Sphinx of black quartz, judge my vow", "5 px"},
}

// paragraph is set in Tiny, each line already broken to fit x 16–384.
var paragraph = [...]string{
	"Text on e-paper is ink on paper: it keeps its sharp edge at every size, and it needs no power to stay lit.",
	"This paragraph is 5 px type in Picopixel: three lines across the content area, from x 16 to x 384, set",
	"to show a real block of small text. Every line above is the same pangram, or a phrase of it, in a larger face.",
}

// capHeight is the face's cap height in px: the glyph H at the face's scale.
func capHeight(f *ui.Face) int {
	return int(f.Font.GetGlyph('H').Info().Height) * f.Scale
}

// capRise is how far the glyph H's top row stands above the baseline: its
// YOffset, not its height (the two differ by 1 px in most faces), so a line's
// baseline set at top + capRise puts the cap tops on y = top.
func capRise(f *ui.Face) int {
	return -int(f.Font.GetGlyph('H').Info().YOffset) * f.Scale
}

// drawType draws scene 2.
func (r *Renderer) drawType() {
	r.drawFurniture("Type", SceneType, footerWord)
	for i := range specimens {
		s := &specimens[i]
		base := s.top + capRise(s.face)
		s.face.Draw(r.band, typeX, int16(base), s.text, black)
		Small.Draw(r.band, Small.RightX(s.label, typeRight), int16(base), s.label, black)
	}
	_ = r.band.FillRectangle(typeX, typeRuleY, typeRight-typeX, 1, black)
	for i, line := range paragraph {
		Tiny.Draw(r.band, typeX, int16(paraBase+paraLineDy*i), line, black)
	}
}
