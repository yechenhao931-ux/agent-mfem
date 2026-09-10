"""Named boundary faces ↔ MFEM Cartesian boundary attributes.

The DSL identifies boundaries by physical name (left/right/...). MFEM's
`Mesh::MakeCartesian2D/3D` assigns *numeric* boundary attributes by a fixed
convention. This module is the single place that knows that convention, so the
template stays free of magic attribute numbers and the DSL stays physical.

Convention (verified against mfem-4.8 mesh/mesh.cpp Make2D/Make3D):

    2D rectangle:  bottom=1  right=2  top=3  left=4
                   left  : x = 0      right : x = Lx
                   bottom: y = 0      top   : y = Ly

    3D box:        bottom=1  front=2  right=3  back=4  left=5  top=6
                   left  : x = 0      right : x = Lx
                   front : y = 0      back  : y = Ly
                   bottom: z = 0      top   : z = Lz
"""

from __future__ import annotations

# Canonical face order per dimension (used for deterministic codegen).
FACES_BY_DIM: dict[int, tuple[str, ...]] = {
    2: ("left", "right", "bottom", "top"),
    3: ("left", "right", "front", "back", "bottom", "top"),
}

# face name -> MFEM 1-based boundary attribute.
FACE_ATTR: dict[int, dict[str, int]] = {
    2: {"bottom": 1, "right": 2, "top": 3, "left": 4},
    3: {"bottom": 1, "front": 2, "right": 3, "back": 4, "left": 5, "top": 6},
}

# Human-readable location of each face, for generated-code comments.
FACE_LOC: dict[int, dict[str, str]] = {
    2: {"left": "x=0", "right": "x=Lx", "bottom": "y=0", "top": "y=Ly"},
    3: {
        "left": "x=0",
        "right": "x=Lx",
        "front": "y=0",
        "back": "y=Ly",
        "bottom": "z=0",
        "top": "z=Lz",
    },
}

# Global coordinate axes spanning each face, in the order used by surface-source
# center/velocity coordinates.  For example, a source on a 3D ``top`` face uses
# local coordinates [x, y], while one on ``right`` uses [y, z].
FACE_TANGENT_AXES: dict[int, dict[str, tuple[int, ...]]] = {
    2: {
        "left": (1,),
        "right": (1,),
        "bottom": (0,),
        "top": (0,),
    },
    3: {
        "left": (1, 2),
        "right": (1, 2),
        "front": (0, 2),
        "back": (0, 2),
        "bottom": (0, 1),
        "top": (0, 1),
    },
}
