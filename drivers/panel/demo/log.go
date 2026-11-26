package demo

import (
	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/tinygui/gesture"
)

// The serial log of the keys: one ASCII line per fact, newline ended, built
// into a fixed buffer (no fmt, no allocation).
//
//	keys t=<ms> id=<build> mode=pullup in=<GPIO.IN hex> menu2=<0|1> exit1=<0|1> down4=<0|1> confirm5=<0|1> up6=<0|1> mux2=<hex> mux1=<hex> mux4=<hex> mux5=<hex> mux6=<hex>
//	pin <gpio> <0|1> t=<ms>          a raw level change of a key pin
//	btn <name> press|release         a debounced event
//	ignored <name> boot-held|queued  a press that was not acted on: the key was down at boot, or its one queue slot was taken
//	act gesture <button> <short|long>   a gesture about to be acted on
//	act gesture-unmapped <button> <kind>       a long that does nothing
//	act clean scene=<n>                        a long exit: a clean refresh of the scene on the glass
//	act <next|prev|pause|resume|step|exit|menu-open|menu-pick|menu-close> scene=<n>   an action, n counting from 1
//	act menu-move row=<n>            the menu selection moved
//	partial pause|resume|menu|life|boids t=<ms> ms=<ms>   a whole-window partial update, when it began and how long it took
//	refresh scene=<n> t=<ms>         a full refresh begins
//	grey clear_ms=<n> grey_ms=<n>    a four-grey call's BUSY low times: the white clear, then the greys

// ButtonGPIO is each key's GPIO number (Elecrow's wiki, "3.7-inch Display Port"
// table, which also lists the 4.2-inch board: menu IO2, exit IO1, rotary down
// IO4, up IO6, confirm IO5).
var ButtonGPIO = [panel.ButtonCount]int{panel.Menu: 2, panel.Exit: 1, panel.Down: 4, panel.Confirm: 5, panel.Up: 6}

var buttonName = [panel.ButtonCount]string{panel.Menu: "menu", panel.Exit: "exit", panel.Down: "down", panel.Confirm: "confirm", panel.Up: "up"}

// KeyReport is what the firmware reads from the chip for the keys line: the
// GPIO.IN word (bit n is GPIO n) and each key's IO_MUX word, indexed by Button.
type KeyReport struct {
	In  uint32
	Mux [panel.ButtonCount]uint32
}

// AppendKeys appends the keys line.
func AppendKeys(dst []byte, id string, t uint32, r KeyReport) []byte {
	dst = append(dst, "keys t="...)
	dst = appendUint(dst, t)
	dst = append(dst, " id="...)
	dst = append(dst, id...)
	dst = append(dst, " mode=pullup in="...)
	dst = appendHex32(dst, r.In)
	for b := panel.Button(0); b < panel.ButtonCount; b++ {
		dst = append(dst, ' ')
		dst = append(dst, buttonName[b]...)
		dst = appendUint(dst, uint32(ButtonGPIO[b]))
		dst = append(dst, '=')
		dst = appendBit(dst, r.In&(1<<ButtonGPIO[b]) != 0)
	}
	for b := panel.Button(0); b < panel.ButtonCount; b++ {
		dst = append(dst, " mux"...)
		dst = appendUint(dst, uint32(ButtonGPIO[b]))
		dst = append(dst, '=')
		dst = appendHex32(dst, r.Mux[b])
	}
	return append(dst, '\n')
}

// AppendPin appends a raw level change.
func AppendPin(dst []byte, gpio int, high bool, t uint32) []byte {
	dst = append(dst, "pin "...)
	dst = appendUint(dst, uint32(gpio))
	dst = append(dst, ' ')
	dst = appendBit(dst, high)
	dst = append(dst, " t="...)
	dst = appendUint(dst, t)
	return append(dst, '\n')
}

// AppendBtn appends a debounced event.
func AppendBtn(dst []byte, b panel.Button, kind panel.EventKind) []byte {
	dst = append(dst, "btn "...)
	dst = append(dst, buttonName[b]...)
	if kind == panel.Press {
		return append(dst, " press\n"...)
	}
	return append(dst, " release\n"...)
}

// AppendIgnored appends a press that was not acted on, with the reason.
func AppendIgnored(dst []byte, b panel.Button, reason string) []byte {
	dst = append(dst, "ignored "...)
	dst = append(dst, buttonName[b]...)
	dst = append(dst, ' ')
	dst = append(dst, reason...)
	return append(dst, '\n')
}

// AppendAct appends an action; scene is the scene it leaves on the glass,
// printed as its run number (Title 1, Type 2, Picture 3, Life 5, Boids 6).
func AppendAct(dst []byte, act string, scene int) []byte {
	dst = append(dst, "act "...)
	dst = append(dst, act...)
	if scene == SceneMenu {
		return append(dst, " menu\n"...)
	}
	dst = append(dst, " scene="...)
	dst = appendUint(dst, uint32(sceneTick[scene]+1))
	return append(dst, '\n')
}

// AppendRefresh appends the start of a full refresh of scene.
func AppendRefresh(dst []byte, scene int, t uint32) []byte {
	if scene == SceneMenu {
		dst = append(dst, "refresh menu"...)
	} else {
		dst = append(dst, "refresh scene="...)
		dst = appendUint(dst, uint32(sceneTick[scene]+1))
	}
	dst = append(dst, " t="...)
	dst = appendUint(dst, t)
	return append(dst, '\n')
}

// AppendGesture appends a gesture the show is about to act on, or, with what
// "gesture-unmapped", one it does nothing for: `act gesture <button> <kind>`.
func AppendGesture(dst []byte, what string, b panel.Button, k gesture.Kind) []byte {
	dst = append(dst, "act "...)
	dst = append(dst, what...)
	dst = append(dst, ' ')
	dst = append(dst, buttonName[b]...)
	dst = append(dst, ' ')
	dst = append(dst, k.String()...)
	return append(dst, '\n')
}

// AppendMove appends a menu selection move to row (counted from 0, printed
// from 1).
func AppendMove(dst []byte, row int) []byte {
	dst = append(dst, "act menu-move row="...)
	dst = appendUint(dst, uint32(row+1))
	return append(dst, '\n')
}

// AppendPartial appends a finished whole-window partial update: what is pause,
// resume, menu, life or boids; t is the clock when it began and took how many
// ms it ran.
func AppendPartial(dst []byte, what string, t, took uint32) []byte {
	dst = append(dst, "partial "...)
	dst = append(dst, what...)
	dst = append(dst, " t="...)
	dst = appendUint(dst, t)
	dst = append(dst, " ms="...)
	dst = appendUint(dst, took)
	return append(dst, '\n')
}

// AppendGrey appends the times of one four-grey call, newline included:
// `grey clear_ms=<n> grey_ms=<n>`, the BUSY low time of the white clear and of
// the four-grey drive.
func AppendGrey(dst []byte, clearMs, greyMs int) []byte {
	dst = append(dst, "grey clear_ms="...)
	dst = appendUint(dst, uint32(clearMs))
	dst = append(dst, " grey_ms="...)
	dst = appendUint(dst, uint32(greyMs))
	return append(dst, '\n')
}

func appendBit(dst []byte, v bool) []byte {
	if v {
		return append(dst, '1')
	}
	return append(dst, '0')
}

func appendUint(dst []byte, v uint32) []byte {
	var tmp [10]byte
	i := len(tmp)
	for {
		i--
		tmp[i] = byte('0' + v%10)
		v /= 10
		if v == 0 {
			break
		}
	}
	return append(dst, tmp[i:]...)
}

func appendHex32(dst []byte, v uint32) []byte {
	const digits = "0123456789abcdef"
	for shift := 28; shift >= 0; shift -= 4 {
		dst = append(dst, digits[v>>uint(shift)&0xF])
	}
	return dst
}
