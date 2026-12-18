// Package link is the arm's side of its dndm link, on dndm/edge.
//
// Open connects the arm to the host over any io.ReadWriter and registers the arm's three routes: the state it sends and
// the config and target it receives. It depends on io.ReadWriter and dndm's edge, not on machine.Serial, so the host can
// test it with an in-memory line. The arm starts no Router and no Container: its goroutines are the link reader, the
// registration renewal and one for each route the host registers.
package link
