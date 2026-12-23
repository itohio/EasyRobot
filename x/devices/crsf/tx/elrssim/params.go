package elrssim

import "github.com/itohio/EasyRobot/x/devices/crsf"

// commandTimeoutField is the timeout (10 ms units) a command entry reports.
const commandTimeoutField = 200

type param struct {
	parent   uint8
	typ      crsf.ParamType
	name     string
	value    string // info value or command status text
	children []uint8
	step     uint8 // command state
	onClick  func(p *param)
	// onConfirm runs when the handset confirms; a command without one is
	// never asked for confirmation.
	onConfirm func(p *param)
	nextChunk uint8 // next chunk of a multi-chunk command answer
}

func defaultParams() []param {
	run := func(text string) func(*param) {
		return func(p *param) { p.step, p.value = crsf.CommandStepExecuting, text }
	}
	ask := func(text string) func(*param) {
		return func(p *param) { p.step, p.value = crsf.CommandStepAskConfirm, text }
	}
	return []param{
		{typ: crsf.ParamCommand, name: CommandBind, onClick: run("Binding...")},
		{typ: crsf.ParamInfo, name: "Notes", value: "This simulated module accepts every receiver; the text is long enough to need two chunks (sim)"},
		{typ: crsf.ParamFolder, name: "Settings", children: []uint8{4, 5}},
		{parent: 3, typ: crsf.ParamCommand, name: CommandReboot, onClick: run("Rebooting...")},
		{parent: 3, typ: crsf.ParamCommand, name: CommandUpdate, onClick: ask("Enter update mode?"), onConfirm: run("Update mode running...")},
		{typ: crsf.ParamInfo, name: "Version", value: "3.5.6 (sim)"},
		{typ: crsf.ParamCommand, name: CommandLongConfirm, onClick: ask(longConfirmText), onConfirm: run("Done")},
	}
}

// entryData renders a parameter entry the way ExpressLRS does:
// [parent][type][name NUL] then the type-specific bytes.
func entryData(p *param) []byte {
	d := append([]byte(nil), p.parent, byte(p.typ))
	d = append(d, p.name...)
	d = append(d, 0)
	switch p.typ {
	case crsf.ParamCommand:
		d = append(d, p.step, commandTimeoutField)
		d = append(d, p.value...)
		d = append(d, 0)
	case crsf.ParamFolder:
		d = append(d, p.children...)
		d = append(d, 0xFF)
	default:
		d = append(d, p.value...)
		d = append(d, 0)
	}
	return d
}

func (m *Module) param(field uint8) *param {
	if field == 0 || int(field) > len(m.params) {
		return nil
	}
	return &m.params[field-1]
}

// sendChunk sends chunk k of the entry and returns the chunks remaining.
func (m *Module) sendChunk(dest, field uint8, p *param, k uint8) (uint8, error) {
	data := entryData(p)
	total := (len(data) + crsf.ParamChunkMax - 1) / crsf.ParamChunkMax
	if int(k) >= total {
		return 0, nil
	}
	start := int(k) * crsf.ParamChunkMax
	end := min(start+crsf.ParamChunkMax, len(data))
	remaining := uint8(total - int(k) - 1)
	payload := append([]byte{dest, byte(crsf.AddrTransmitter), field, remaining}, data[start:end]...)
	return remaining, m.SendFrame(crsf.SyncByte, &crsf.Frame{Type: crsf.TypeParamEntry, Payload: payload})
}

func (m *Module) readParam(dest, field, chunk uint8) error {
	m.pmu.Lock()
	defer m.pmu.Unlock()
	m.paramReads = append(m.paramReads, ParamRead{Field: field, Chunk: chunk})
	p := m.param(field)
	if p == nil || m.paramsMuted {
		return nil
	}
	if p.typ == crsf.ParamCommand && chunk == 0 {
		p.step, p.value = crsf.CommandStepIdle, ""
	}
	_, err := m.sendChunk(dest, field, p, chunk)
	return err
}

func (m *Module) writeParam(dest, field, value uint8) error {
	m.pmu.Lock()
	defer m.pmu.Unlock()
	p := m.param(field)
	if p == nil || p.typ != crsf.ParamCommand || m.paramsMuted {
		return nil
	}
	switch value {
	case crsf.CommandStepClick:
		m.clicks[p.name]++
		if p.onClick != nil {
			p.onClick(p)
		}
	case crsf.CommandStepConfirmed:
		m.confirms[p.name]++
		if p.onConfirm != nil {
			p.onConfirm(p)
		}
	case crsf.CommandStepCancel:
		p.step, p.value = crsf.CommandStepIdle, ""
	case crsf.CommandStepQuery:
		if p.nextChunk != 0 {
			rem, err := m.sendChunk(dest, field, p, p.nextChunk)
			p.nextChunk++
			if rem == 0 {
				p.nextChunk = 0
			}
			return err
		}
	}
	rem, err := m.sendChunk(dest, field, p, 0)
	p.nextChunk = 0
	if rem > 0 {
		p.nextChunk = 1
	}
	return err
}
