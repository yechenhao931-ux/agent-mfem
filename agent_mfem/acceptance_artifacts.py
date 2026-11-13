"""Read-only, bounded-path MFEM/ASCII VTK inspection for either experiment arm."""
from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from agent_mfem.probe import probe_field
from agent_mfem.runner import compile_cpp

ROOT = Path(__file__).resolve().parents[1]


class UnsupportedArtifact(ValueError):
    """A valid-looking representation outside this evaluator's supported scope."""


def local_file(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError('artifact path must be relative to the task directory')
    path = (root / name).resolve()
    if root.resolve() not in path.parents or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f'missing, empty or out-of-directory artifact: {name}')
    return path


def inspect_field(mesh, gf):
    source = ROOT / 'tools/inspect_field.cpp'
    binary = source.with_suffix('')
    if not binary.exists() or binary.stat().st_mtime < source.stat().st_mtime:
        ok, log, binary = compile_cpp(source)
        if not ok:
            raise RuntimeError(f'cannot build field inspector: {log}')
    result = subprocess.run([str(binary), str(mesh), str(gf)], capture_output=True,
                            text=True, timeout=60)
    if result.returncode:
        raise ValueError('MFEM reload/finite scalar/positive element volume check failed: ' + result.stderr[-1000:])
    return json.loads(result.stdout)


def read_vtu(path):
    tree = ET.parse(path).getroot()
    if tree.tag != 'VTKFile' or tree.get('type') != 'UnstructuredGrid':
        raise ValueError('expected VTK UnstructuredGrid')
    pieces = tree.findall('./UnstructuredGrid/Piece')
    if len(pieces) != 1:
        raise UnsupportedArtifact('only one Piece per VTU supported')
    piece = pieces[0]
    arrays = {}
    for group in ('Points', 'Cells', 'PointData'):
        arrays[group] = {}
        for item in piece.findall(f'./{group}/DataArray'):
            if item.get('format', 'ascii') != 'ascii':
                raise UnsupportedArtifact('only ASCII VTU arrays supported')
            values = [float(v) for v in (item.text or '').split()]
            if not all(math.isfinite(v) for v in values):
                raise ValueError('nonfinite VTU array')
            key = item.get('Name', 'coordinates')
            if key in arrays[group]:
                raise ValueError('duplicate VTU array name')
            arrays[group][key] = (int(item.get('NumberOfComponents', '1')), values)
    coords = list(arrays['Points'].values())
    if len(coords) != 1 or coords[0][0] != 3:
        raise ValueError('VTU points must have three coordinates')
    xyz = coords[0][1]
    n = int(piece.attrib['NumberOfPoints'])
    if n <= 0 or len(xyz) != 3*n:
        raise ValueError('VTU point count mismatch')
    temperatures = arrays['PointData'].get('temperature')
    if temperatures is None or temperatures[0] != 1 or len(temperatures[1]) != n:
        raise ValueError('missing/malformed scalar PointData temperature')
    cells = {}
    for key in ('connectivity', 'offsets', 'types'):
        components, values = arrays['Cells'][key]
        if components != 1 or any(int(v) != v for v in values):
            raise ValueError('invalid cell integer array')
        cells[key] = [int(v) for v in values]
    count = int(piece.attrib['NumberOfCells'])
    if count <= 0 or len(cells['offsets']) != count or len(cells['types']) != count:
        raise ValueError('VTU cell count mismatch')
    previous = 0
    for offset in cells['offsets']:
        if offset <= previous or offset > len(cells['connectivity']):
            raise ValueError('invalid VTU cell offsets')
        previous = offset
    if previous != len(cells['connectivity']) or any(i < 0 or i >= n for i in cells['connectivity']):
        raise ValueError('invalid VTU connectivity')
    return xyz, temperatures[1], cells


def read_series(root, pvd, fingerprints=None):
    tree = ET.parse(pvd).getroot()
    if tree.tag != 'VTKFile' or tree.get('type') != 'Collection':
        raise ValueError('expected VTK Collection')
    frames = []
    for item in tree.findall('./Collection/DataSet'):
        t = float(item.attrib['timestep'])
        if not math.isfinite(t) or (frames and t <= frames[-1][0]):
            raise ValueError('PVD times must be finite and strictly increasing')
        ref = item.attrib['file']
        if Path(ref).is_absolute():
            raise ValueError('absolute PVD reference')
        target = local_file(root, str(pvd.parent.relative_to(root) / ref))
        if fingerprints is not None:
            fingerprints[str(target.relative_to(root))] = hashlib.sha256(target.read_bytes()).hexdigest()
        if target.suffix == '.pvtu':
            parallel = ET.parse(target).getroot()
            if parallel.get('type') != 'PUnstructuredGrid':
                raise ValueError('expected PUnstructuredGrid')
            parts = []
            for piece in parallel.findall('./PUnstructuredGrid/Piece'):
                name = piece.attrib['Source']
                if Path(name).is_absolute():
                    raise ValueError('absolute PVTU reference')
                parts.append(local_file(root, str(target.parent.relative_to(root) / name)))
        elif target.suffix == '.vtu':
            parts = [target]
        else:
            raise ValueError('PVD must reference PVTU or VTU')
        if not parts or any(p.suffix != '.vtu' for p in parts):
            raise ValueError('missing VTU pieces')
        for part in parts:
            read_vtu(part)  # Inspect every frame, including frames not sampled below.
            if fingerprints is not None:
                fingerprints[str(part.relative_to(root))] = hashlib.sha256(part.read_bytes()).hexdigest()
        frames.append((t, parts))
    if not frames:
        raise ValueError('empty PVD series')
    return frames


def sample_vtu(parts, points, dim, offset=0.):
    """Convert linear VTK cells to temporary native P1 fields, then use MFEM.

    Uses actual connectivity, not a point-cloud triangulation. Higher-order VTK
    cells remain NOT_RUN; final native GF sampling supports arbitrary MFEM order.
    """
    # VTK type -> MFEM geometry, vertex count, dimension.
    geometry = {5: (2, 3, 2), 9: (3, 4, 2), 10: (4, 4, 3),
                12: (5, 8, 3), 13: (6, 6, 3), 14: (7, 5, 3)}
    combined = [None] * len(points)
    with tempfile.TemporaryDirectory(prefix='accept_vtu_') as tmp:
        for k, part in enumerate(parts):
            xyz, values, cells = read_vtu(part)
            if dim == 2 and any(abs(z) > 1e-12 for z in xyz[2::3]):
                raise ValueError('2D VTU must lie in the xy plane')
            elements, start = [], 0
            for kind, end in zip(cells['types'], cells['offsets']):
                if kind not in geometry:
                    raise UnsupportedArtifact(f'unsupported VTK cell type {kind}')
                code, count, d = geometry[kind]
                vertices = cells['connectivity'][start:end]
                if d != dim or len(vertices) != count:
                    raise ValueError('VTK cell dimension/vertex count mismatch')
                elements.append(f"1 {code} " + ' '.join(map(str, vertices)))
                start = end
            mesh, gf = Path(tmp)/f'p{k}.mesh', Path(tmp)/f'p{k}.gf'
            coords = [' '.join(map(repr, xyz[i:i+dim])) for i in range(0, len(xyz), 3)]
            mesh.write_text(f'MFEM mesh v1.0\n\ndimension\n{dim}\n\nelements\n{len(elements)}\n'
                            + '\n'.join(elements) + f'\n\nboundary\n0\n\nvertices\n{len(values)}\n{dim}\n'
                            + '\n'.join(coords) + '\n')
            gf.write_text(f'FiniteElementSpace\nFiniteElementCollection: H1_{dim}D_P1\nVDim: 1\nOrdering: 0\n\n'
                          + '\n'.join(repr(v + offset) for v in values) + '\n')
            sampled = probe_field(mesh, gf, points, timeout=60)
            for i, value in enumerate(sampled):
                if value is not None:
                    if not math.isfinite(value):
                        raise ValueError('nonfinite sampled VTK temperature')
                    if combined[i] is not None and abs(combined[i]-value) > 1e-6:
                        raise ValueError('overlapping VTK pieces disagree')
                    combined[i] = value
    if any(v is None for v in combined):
        raise ValueError('VTK series does not cover all benchmark sample points')
    return combined
