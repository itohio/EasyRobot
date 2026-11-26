package demo

import (
	ui "github.com/itohio/tinygui"
	"github.com/itohio/tinygui/container"
	"github.com/itohio/tinygui/layout"
	"github.com/itohio/tinygui/widget"
)

// The Scenes page is tinygui's: a container of one row widget a scene, a
// ui.Navigator over it that the rotary keys move (Next, Prev) and confirm
// activates (Enter), and a widget.Label for each row's text. It is drawn
// through the banded renderer like the other scenes. The current row is
// inverted (white on black), the others outlined.
const (
	menuRowX, menuRowW = 16, 368
	menuRowTop         = 44 // y of the first row
	menuRowGap         = 8  // between rows: a pitch of 40
	menuRowH           = 32
	menuTextX          = 16 // the label's offset from the row's left edge
	menuTextBase       = 25 // the label's baseline below the row's top: the 18 px caps centred in 32
)

// menuLabels are the rows' texts, one per scene in run order, by run number.
var menuLabels = [Scenes]string{"1  Title", "2  Type", "3  Picture", "4  Widgets", "5  Life", "6  Boids"}

// menuRow is one row of the page: a label in a box, which the Navigator
// activates with Enter.
type menuRow struct {
	ui.WidgetBase
	label *widget.Label
	scene int
	menu  *menuPage
}

// Draw draws the box and the label: the selected row filled black with white
// text, the others outlined with black text.
func (m *menuRow) Draw(ctx ui.Context) {
	x, y := ctx.DisplayPos()
	d, ok := ctx.D().(ui.RectangleDisplayer)
	if !ok {
		return
	}
	w, h := int16(m.Width), int16(m.Height)
	text := black
	if m.Selected() {
		_ = d.FillRectangle(x, y, w, h, black)
		text = white
	} else {
		_ = d.FillRectangle(x, y, w, 1, black)
		_ = d.FillRectangle(x, y+h-1, w, 1, black)
		_ = d.FillRectangle(x, y, 1, h, black)
		_ = d.FillRectangle(x+w-1, y, 1, h, black)
	}
	m.label.SetColor(text)
	ctx.AddPos(menuTextX, 0)
	m.label.Draw(ctx)
	ctx.AddPos(-menuTextX, 0)
}

// Activate is what Enter does to a row: it acts at once, by telling the page
// which scene was picked.
func (m *menuRow) Activate() bool {
	m.menu.picked = m.scene
	return true
}

// menuPage is the page: the rows, their container and the Navigator.
type menuPage struct {
	rows   [Scenes]menuRow
	list   *container.Base[ui.Widget]
	nav    *ui.Navigator
	ctx    ui.ContextImpl // the page's drawing context, kept so a band's draw allocates nothing
	picked int            // the scene the last Enter picked, or -1
}

// newMenuPage builds the page. It allocates; it runs once, at Init.
func newMenuPage() *menuPage {
	p := &menuPage{picked: -1}
	items := make([]ui.Widget, Scenes)
	for i := range p.rows {
		label := widget.NewLabel(menuRowW-menuTextX, menuTextBase, Size16.Font, nil, black)
		label.SetText(menuLabels[i])
		p.rows[i] = menuRow{WidgetBase: ui.NewWidgetBase(menuRowW, menuRowH), label: label, scene: i, menu: p}
		items[i] = &p.rows[i]
	}
	p.list = container.New(menuRowW, Scenes*(menuRowH+menuRowGap),
		container.WithLayout[ui.Widget](layout.VList(menuRowGap)),
		container.WithChildren(items...))
	p.nav = ui.NewNavigator(p.list)
	return p
}

// Row is the selected row, or -1.
func (p *menuPage) Row() int { return p.list.Index() }

// Focus selects row i through the Navigator.
func (p *menuPage) Focus(i int) { p.nav.Focus(i) }

// Move moves the selection one row, wrapping at the ends: down is +1, up -1.
// The Navigator stops at the ends, so a move it refuses goes to the other end.
func (p *menuPage) Move(dir int) {
	var moved bool
	if dir < 0 {
		moved = p.nav.Prev()
	} else {
		moved = p.nav.Next()
	}
	if moved {
		return
	}
	if dir < 0 {
		p.nav.Focus(Scenes - 1)
	} else {
		p.nav.Focus(0)
	}
}

// Pick activates the selected row through the Navigator and returns the scene
// it picked, or -1 if nothing was selected.
func (p *menuPage) Pick() int {
	p.picked = -1
	p.nav.Enter()
	return p.picked
}

// draw draws the page into the band with row selected, at the page's place on
// the glass.
func (p *menuPage) draw(d ui.Displayer, row int) {
	p.nav.Focus(row) // the view says which row is selected: old and new planes differ in it
	p.ctx = ui.NewContext(d, menuRowW, uint16(Scenes*(menuRowH+menuRowGap)), menuRowX, menuRowTop)
	p.list.Draw(&p.ctx)
}
