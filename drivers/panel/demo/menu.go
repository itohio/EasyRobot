package demo

import (
	ui "github.com/itohio/tinygui"
	"github.com/itohio/tinygui/list"
)

// The Scenes page is tinygui's list.List in the boxed look: a row a scene,
// the cursor row filled black with white text, the others outlined, the cursor
// wrapping at the ends. The rotary keys move it (ui.NEXT, ui.PREV) and confirm
// runs the row (ui.ENTER). It is drawn through the banded renderer like the
// other scenes.
const (
	menuX, menuW = 16, 368
	menuTop      = 44 // y of the first row
	menuGap      = 8  // between rows: a pitch of 40
	menuH        = 32
	menuTextX    = 16 // the label's offset from the row's left edge
	menuTextBase = 25 // the label's baseline below the row's top: the 18 px caps centred in 32
)

// menuLabels are the rows' texts, one per scene in run order, by run number.
var menuLabels = [Scenes]string{"1  Title", "2  Type", "3  Picture", "4  Widgets", "5  Life", "6  Boids"}

// newMenu builds the page. It allocates; it runs once, at Init. A row's Do
// only says it was handled: the row it ran on is the cursor, which is the
// scene (see Show.actMenu).
func newMenu() *list.List {
	rows := make([]*list.Row, Scenes)
	for i := range rows {
		rows[i] = &list.Row{Label: menuLabels[i], Do: func() bool { return true }}
	}
	th := &ui.Theme{Font: Size16.Font, FG: black, BG: white, Border: black, Accent: black, Dim: white, Ok: black, Warn: black, Bad: black}
	return list.New(th, list.Metrics{
		Row: list.RowBoxed, RowH: menuH, Gap: menuGap, Window: Scenes, Wrap: true,
		Pad: menuTextX, TextBase: menuTextBase,
	}, list.Title{}, rows...)
}

// drawMenuList draws the page into the band with row selected, at the page's
// place on the glass.
func (r *Renderer) drawMenuList(row int) {
	r.menu.SetIndex(row) // the view says which row is selected: old and new planes differ in it
	r.ctx = ui.NewContext(r.band, menuW, uint16(Scenes*(menuH+menuGap)), menuX, menuTop)
	r.menu.Draw(&r.ctx)
}
