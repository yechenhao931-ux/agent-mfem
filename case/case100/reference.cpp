// case100 and case9 have the same physical solution. Share the independent
// reference implementation to avoid maintaining two identical solvers.
// Run here with holes.msh; outputs ref.gf/ref.mesh/ref.meta at t=200 s.
// Geometry/self-check messages retain the name "case9" intentionally.
#include "../case9/reference.cpp"
