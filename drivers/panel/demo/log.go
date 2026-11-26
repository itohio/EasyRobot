package demo

import "github.com/itohio/EasyRobot/drivers/panel"

// The serial log of the keys: one ASCII line per fact, newline ended, built
// into a fixed buffer (no fmt, no allocation).
//
//	keys t=<ms> id=<build> mode=pullup in=<GPIO.IN hex> menu2=<0|1> exit1=<0|1> down4=<0|1> confirm5=<0|1> up6=<0|1> mux2=<hex> mux1=<hex> mux4=<hex> mux5=<hex> mux6=<hex>
//	pin <gpio> <0|1> t=<ms>          a raw level change of a key pin
//	btn <name> press|release         a debounced event
//	ignored <name> boot-held         a press of a key that was down at boot
//	act <next|prev|pause|resume|step|exit|menu-open|menu-pick|menu-close> scene=<n>   an action, n counting from 1
//	act menu-move row=<n>            the menu selection moved
//	partial pause|resume|menu t=<ms> a whole-window partial update begins
//	refresh scene=<n> t=<ms>         a full refresh begins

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

// AppendAct appends an action; scene is the 0-based scene it leaves on the
// glass, printed from 1.
func AppendAct(dst []byte, act string, scene int) []byte {
	dst = append(dst, "act "...)
	dst = append(dst, act...)
	dst = append(dst, " scene="...)
	dst = appendUint(dst, uint32(scene+1))
	return append(dst, '\n')
}

// AppendRefresh appends the start of a full refresh of scene.
func AppendRefresh(dst []byte, scene int, t uint32) []byte {
	if scene == SceneMenu {
		dst = append(dst, "refresh menu"...)
	} else {
		dst = append(dst, "refresh scene="...)
		dst = appendUint(dst, uint32(scene+1))
	}
	dst = append(dst, " t="...)
	dst = appendUint(dst, t)
	return append(dst, '\n')
}

// AppendMove appends a menu selection move to row (counted from 0, printed
// from 1).
func AppendMove(dst []byte, row int) []byte {
	dst = append(dst, "act menu-move row="...)
	dst = appendUint(dst, uint32(row+1))
	return append(dst, '\n')
}

// AppendPartial appends the start of a whole-window partial update; what is
// pause, resume or menu.
func AppendPartial(dst []byte, what string, t uint32) []byte {
	dst = append(dst, "partial "...)
	dst = append(dst, what...)
	dst = append(dst, " t="...)
	dst = appendUint(dst, t)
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
