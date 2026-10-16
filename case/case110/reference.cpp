// Six-fin heat sink: fixed physical data and independent P2 MFEM assembly.
// Compile this entry point; pass -m <mesh> and optionally -o <FE order>.
// The shared implementation writes ref.mesh/ref.gf/ref.meta to the run directory.
#define ELECTRONICS_CASE 110
#include "../../tools/electronics_reference.cpp"
