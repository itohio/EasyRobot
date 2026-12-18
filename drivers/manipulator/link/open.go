package link

import (
	"io"

	"github.com/itohio/dndm/edge"

	types "github.com/itohio/EasyRobot/types/control"
)

// Arm is the arm's side of its dndm link: the edge node and the three routes the arm uses.
type Arm struct {
	// Node is the link; Run it, Close it.
	Node *edge.Node
	// State is the arm's state, sent to the host.
	State *edge.Out[*types.ManipulatorState]
	// Config is the host's configuration of the arm.
	Config *edge.In[*types.ManipulatorConfig]
	// Target is the host's target for the arm.
	Target *edge.In[*types.ManipulatorTarget]
}

// Open connects the arm named self to the host over link and registers its routes under path.
func Open(link io.ReadWriter, self, path string) (*Arm, error) {
	n := edge.New(link, self)
	state, err := edge.Publish[*types.ManipulatorState](n, path)
	if err != nil {
		return nil, err
	}
	config, err := edge.Subscribe[*types.ManipulatorConfig](n, path+".config")
	if err != nil {
		return nil, err
	}
	target, err := edge.Subscribe[*types.ManipulatorTarget](n, path+".target")
	if err != nil {
		return nil, err
	}
	return &Arm{Node: n, State: state, Config: config, Target: target}, nil
}
