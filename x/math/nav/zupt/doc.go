// Package zupt is an estimator.Motion that wraps another one (eskf) and shows
// a body at rest as still: at rest its velocity is zero and its position is
// held; in motion it is the wrapped estimator's, less what the wrapped one
// drifted while the body rested. It only reads the wrapped estimator: nothing
// is ever written back into it. See SPEC.md.
package zupt
