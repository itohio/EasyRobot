package link

import (
	"errors"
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
	return nil, errors.New("link.Open: not implemented")
}
