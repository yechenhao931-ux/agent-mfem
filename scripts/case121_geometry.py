"""Offline case121 geometry and BC checks, using physical coordinates in metres."""
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


# Absolute bounds derived from the drawing, in mm. Labels are for diagnostics only.
BOXES_MM = {
    "plate": ([-30, 12, -6], [90, 92, 18]),
    "front_hole": ([-14, 28, -6], [-2, 36, 18]),
    "rear_hole": ([62, 68, -6], [74, 76, 18]),
    "left_lower": ([2, 52, -3], [22, 64, 3]),
    "left_upper": ([8, 55, 5], [28, 67, 13]),
    "right_upper": ([38, 40, 9], [58, 52, 15]),
    "right_lower": ([32, 37, -1], [52, 49, 7]),
}
OUTER = np.array(BOXES_MM["plate"]) / 1000
VOLUME = 219072e-9
TOP_AREA = .009408


def dsl_checks(raw):
    domain = raw["domain"]
    wanted = sorted(np.ravel(box).tolist() for key, box in BOXES_MM.items() if key != "plate")
    actual = sorted(v["min"] + v["max"] for v in domain.get("voids", []))
    geometry = (domain["dim"] == 3 and domain["shape"] == "box"
                and np.allclose(domain["origin"], OUTER[0], atol=1e-9, rtol=0)
                and np.allclose(domain["size"], OUTER[1] - OUTER[0], atol=1e-9, rtol=0)
                and len(actual) == len(wanted)
                and np.allclose(actual, np.array(wanted) / 1000, atol=1e-9, rtol=0))
    expected = {"left": {"type": "dirichlet", "temperature": 10},
                "right": {"type": "dirichlet", "temperature": 90},
                "top": {"type": "convection", "h": 160, "t_inf": 30}}
    expected.update({face: {"type": "neumann", "flux": 0} for face in ("bottom", "front", "back")})
    return {"geometry": bool(geometry), "boundary": raw["physics"]["boundary"] == expected}


def boundary_euler(faces):
    # Each connected closed triangular surface has Euler characteristic V-E+F.
    _, local = np.unique(faces, return_inverse=True)
    local = local.reshape(faces.shape)
    edges = local[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(local.max()+1,)*2)
    _, component = connected_components(graph, directed=False)
    chi = (np.bincount(component) - np.bincount(component[edges[:, 0]])
           + np.bincount(component[local[:, 0]]))
    return sorted(chi.tolist()), bool(np.all(counts == 2))


def audit_mesh(path: Path):
    lines = path.read_text().splitlines()
    if "nodes" in lines or lines[lines.index("dimension") + 1].strip() != "3":
        raise ValueError("Expected a straight-sided 3D MFEM tetrahedral mesh")

    def section(name, dtype, skip=0):
        i = lines.index(name) + 1
        n = int(lines[i])
        return np.loadtxt(lines[i+1+skip:i+1+skip+n], dtype=dtype, ndmin=2)

    elements = section("elements", int)
    boundary = section("boundary", int)
    xyz = section("vertices", float, skip=1)
    if (elements.shape[1] != 6 or not np.all(elements[:, 1] == 4)
            or boundary.shape[1] != 5 or not np.all(boundary[:, 1] == 2)
            or xyz.shape[1] != 3 or not np.isfinite(xyz).all()):
        raise ValueError("Expected finite vertices, tetrahedra and boundary triangles")
    tet = elements[:, 2:]
    declared = boundary[:, 2:]
    if min(tet.min(), declared.min()) < 0 or max(tet.max(), declared.max()) >= len(xyz):
        raise ValueError("Invalid vertex index")
    corners = xyz[tet]
    det = np.linalg.det(corners[:, 1:] - corners[:, :1])
    volume = float(np.abs(det).sum() / 6)
    # Extract the exterior from the volume elements; boundary tags are arbitrary.
    all_faces = tet[:, [[0,1,2], [0,1,3], [0,2,3], [1,2,3]]].reshape(-1, 3)
    unique, counts = np.unique(np.sort(all_faces, axis=1), axis=0, return_counts=True)
    faces = unique[counts == 1]
    labels = np.sort(declared, axis=1)
    chi, closed = boundary_euler(faces)
    tri = xyz[faces]
    areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    hits = np.zeros(len(tri), dtype=int)
    checks = {
        "positive_elements": bool(np.all(det > 0)),
        "solid_volume": abs(volume - VOLUME) < 2e-11,
        "boundary_matches_volume": bool(counts.max() <= 2 and len(labels) == len(faces)
                                        and np.array_equal(np.unique(labels, axis=0), faces)),
        "closed_shells": closed and chi == [-2, 2, 2, 2, 2],
    }
    tol = 1e-8
    for key, box in BOXES_MM.items():
        lo, hi = np.array(box) / 1000
        inside = np.all((tri >= lo - tol) & (tri <= hi + tol), axis=(1, 2))
        widths = hi - lo
        for axis in range(2 if key.endswith("_hole") else 3):
            expected = float(np.prod(np.delete(widths, axis)))
            if key == "plate" and axis == 2:
                expected = TOP_AREA
            for side, plane in (("min", lo[axis]), ("max", hi[axis])):
                mask = inside & np.all(abs(tri[:, :, axis] - plane) <= tol, axis=1)
                hits += mask
                checks[f"{key}_{'xyz'[axis]}_{side}"] = abs(areas[mask].sum() - expected) < 1e-9
    checks["all_faces_classified_once"] = bool(np.all(hits == 1))
    return {"pass": all(checks.values()), "solid_volume_m3": volume, "elements": len(tet),
            "boundary_shell_euler": chi, "failed_checks": [k for k, v in checks.items() if not v]}
