#!/usr/bin/env python3
"""Generate a standalone HTML viewer from MFEM ParaView output."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    from display.mfem_paraview_viewer import (
        Cells,
        FrameRef,
        MeshFrame,
        ViewerError,
        choose_field,
        discover_frames,
        read_frame,
        scalar_values,
    )
    from display.mfem_paraview_viewer import (
        _iter_cells,
        _linear_vertices,
        _surface_triangles,
        _triangles_for_2d,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mfem_paraview_viewer import (  # type: ignore[no-redef]
        Cells,
        FrameRef,
        MeshFrame,
        ViewerError,
        choose_field,
        discover_frames,
        read_frame,
        scalar_values,
    )
    from mfem_paraview_viewer import (  # type: ignore[no-redef]
        _iter_cells,
        _linear_vertices,
        _surface_triangles,
        _triangles_for_2d,
    )


@dataclass
class RenderGeometry:
    points: np.ndarray
    triangles: np.ndarray
    source_point_ids: np.ndarray
    dimension: int
    axes: tuple[int, int]
    bounds: tuple[float, float, float, float, float, float]
    original_point_count: int
    original_triangle_count: int


# Cap total embedded scalar values (points × frames) so the standalone HTML stays a
# reasonable size; larger cases are evenly decimated in time rather than dropped wholesale.
# Values ship as base64 uint16 (~2.7 bytes each), so this budget is roughly 16 MB of payload.
_VALUE_BUDGET = 6_000_000
_MIN_PLAYBACK_FRAMES = 2

# Scalar values are quantised into [0, _QUANT_MAX] over the global range; _QUANT_NAN marks
# points with no finite value.
_QUANT_MAX = 65534
_QUANT_NAN = 65535

# Reading a frame is pure CPU (XML parse plus ASCII-to-float), so frames are read in parallel
# processes. A worker peaks at roughly this multiple of the on-disk frame size, because the XML
# text and the parsed arrays are live at the same time; the pool is sized to stay inside a slice
# of RAM so large cases do not swap. Below _PARALLEL_MIN_BYTES of input, starting processes costs
# more than the parse it saves.
_WORKER_BYTES_PER_INPUT_BYTE = 7
_WORKER_MEMORY_FRACTION = 0.25
_PARALLEL_MIN_BYTES = 64 * 1024**2


def generate_html(
    input_path: str | Path,
    output_path: str | Path,
    *,
    field: str | None = None,
    title: str | None = None,
    stride: int = 1,
    max_frames: int | None = None,
    precision: int = 6,
    show_edges: bool = False,
    show_axes: bool = True,
    max_triangles: int | None = 300_000,
    workers: int | None = None,
) -> Path:
    """Read MFEM ParaView output and write a self-contained HTML viewer.

    ``workers`` sets how many processes read frames concurrently; ``None`` picks a count that
    fits the machine's cores and memory, and ``1`` keeps everything in this process.
    """

    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    frames = discover_frames(input_path)
    if not frames:
        raise ViewerError("No frames selected for HTML export.")

    # Build geometry from the first frame up front: its point count sets how many frames we
    # can afford to embed, so frame selection adapts to the finite-element data size.
    first_frame = read_frame(frames[0])
    field_name = choose_field(first_frame, field)
    base_geometry = _build_render_geometry(first_frame, max_triangles=max_triangles)
    effective_max_frames = _resolve_max_frames(max_frames, base_geometry, len(frames))
    selected_frames = _select_frames(frames, stride=stride, max_frames=effective_max_frames)
    if not selected_frames:
        raise ViewerError("No frames selected for HTML export.")

    frame_payloads: list[dict[str, object]] = []
    frame_values: list[np.ndarray] = []
    global_min = math.inf
    global_max = -math.inf
    shared_geometry = True

    work = {
        "field_name": field_name,
        "base_geometry": base_geometry,
        "mesh_fingerprint": _mesh_fingerprint(first_frame),
        "max_triangles": max_triangles,
        "precision": precision,
    }
    results = _read_frame_values(selected_frames, first_frame, work, workers=workers)

    for ref, result in zip(selected_frames, results):
        if result.geometry is not None:
            shared_geometry = False
        if result.minimum is not None:
            global_min = min(global_min, result.minimum)
        if result.maximum is not None:
            global_max = max(global_max, result.maximum)

        item: dict[str, object] = {
            "index": ref.index,
            "time": ref.time,
            "cycle": ref.cycle,
            "path": str(ref.path),
            "min": _clean_float(result.minimum, precision),
            "max": _clean_float(result.maximum, precision),
        }
        if result.geometry is not None:
            item["geometry"] = result.geometry
        frame_payloads.append(item)
        frame_values.append(result.values)

    if not math.isfinite(global_min) or not math.isfinite(global_max):
        global_min = 0.0
        global_max = 1.0

    # Quantisation needs the global range, so values are encoded once every frame is read.
    for item, values in zip(frame_payloads, frame_values):
        item["values"] = _encode_quantized(values, global_min, global_max)
    frame_values.clear()

    payload = {
        "title": title or input_path.name or "MFEM ParaView Result",
        "source": str(input_path),
        "field": field_name,
        "mode": "transient" if len(frames) > 1 else "steady",
        "frameCount": len(frames),
        "exportedFrameCount": len(selected_frames),
        "sharedGeometry": shared_geometry,
        "geometry": _geometry_payload(base_geometry, precision),
        "frames": frame_payloads,
        # Full precision: the viewer dequantises frame values against this exact range.
        "globalMin": global_min,
        "globalMax": global_max,
        "showEdges": show_edges,
        "showAxes": show_axes,
        "maxTriangles": max_triangles,
    }

    html = _render_html(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


@dataclass
class _FrameResult:
    """What one worker returns for one frame."""

    geometry: dict[str, object] | None
    values: np.ndarray
    minimum: float | None
    maximum: float | None


def _frame_result(
    frame: MeshFrame,
    *,
    field_name: str,
    base_geometry: RenderGeometry,
    mesh_fingerprint: tuple[object, ...],
    max_triangles: int | None,
    precision: int,
) -> _FrameResult:
    """One frame's render values, plus a geometry payload when its mesh differs from the base."""
    if _mesh_fingerprint(frame) == mesh_fingerprint:
        geometry = base_geometry
        payload = None
    else:
        geometry = _build_render_geometry(frame, max_triangles=max_triangles)
        payload = (
            None if _same_geometry(base_geometry, geometry) else _geometry_payload(geometry, precision)
        )
    values = _point_values_for_geometry(frame, field_name, geometry)
    # Range comes off the full-precision values; only the payload copy is narrowed to float32.
    finite = values[np.isfinite(values)]
    return _FrameResult(
        geometry=payload,
        values=values.astype(np.float32, copy=False),
        minimum=float(finite.min()) if finite.size else None,
        maximum=float(finite.max()) if finite.size else None,
    )


# Set once per worker process so each frame task ships only its own FrameRef.
_WORKER_WORK: dict[str, object] = {}


def _init_frame_worker(work: dict[str, object]) -> None:
    _WORKER_WORK.clear()
    _WORKER_WORK.update(work)


def _frame_worker_task(ref: FrameRef) -> _FrameResult:
    return _frame_result(read_frame(ref), **_WORKER_WORK)  # type: ignore[arg-type]


def _read_frame_values(
    refs: Sequence[FrameRef],
    first_frame: MeshFrame,
    work: dict[str, object],
    *,
    workers: int | None,
) -> list[_FrameResult]:
    """Read every selected frame, in order, using a process pool when it pays off."""
    resolved = _resolve_workers(workers, len(refs), _frame_bytes(refs[0]))
    if resolved <= 1:
        return [
            _frame_result(first_frame if index == 0 else read_frame(ref), **work)  # type: ignore[arg-type]
            for index, ref in enumerate(refs)
        ]

    # The first frame is already parsed for the base geometry, so only the rest is farmed out.
    head = _frame_result(first_frame, **work)  # type: ignore[arg-type]
    with ProcessPoolExecutor(
        max_workers=resolved,
        mp_context=_pool_context(),
        initializer=_init_frame_worker,
        initargs=(work,),
    ) as pool:
        tail = list(pool.map(_frame_worker_task, refs[1:], chunksize=1))
    return [head, *tail]


def _pool_context() -> multiprocessing.context.BaseContext:
    """Prefer fork: it skips re-importing the caller's module in every child."""
    methods = multiprocessing.get_all_start_methods()
    return multiprocessing.get_context("fork" if "fork" in methods else "spawn")


def _resolve_workers(workers: int | None, frame_count: int, frame_bytes: int) -> int:
    if workers is not None:
        return max(1, workers)
    if frame_count < 2 or frame_bytes * frame_count < _PARALLEL_MIN_BYTES:
        return 1
    memory_budget = int(_total_memory() * _WORKER_MEMORY_FRACTION)
    per_worker = max(frame_bytes * _WORKER_BYTES_PER_INPUT_BYTE, 1)
    return max(1, min(frame_count - 1, os.cpu_count() or 1, memory_budget // per_worker))


def _total_memory() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return 8 * 1024**3


def _frame_bytes(ref: FrameRef) -> int:
    """On-disk size of one frame, including the pieces a .pvtu collects."""
    if ref.path.suffix.lower() == ".pvtu":
        pieces = sum(piece.stat().st_size for piece in ref.path.parent.glob("*.vtu"))
        if pieces:
            return pieces
    return ref.path.stat().st_size


def _select_frames(frames: Sequence[FrameRef], *, stride: int, max_frames: int | None) -> list[FrameRef]:
    stride = max(1, stride)
    selected = list(frames[::stride])
    if frames and frames[-1] not in selected:
        selected.append(frames[-1])
    if max_frames is not None and max_frames > 0 and len(selected) > max_frames:
        indices = np.linspace(0, len(selected) - 1, max_frames)
        picked = sorted({int(round(i)) for i in indices})
        selected = [selected[i] for i in picked]
    return selected


def _resolve_max_frames(
    max_frames: int | None, geometry: RenderGeometry, total_frames: int
) -> int | None:
    """Effective frame cap for HTML export.

    An explicit ``max_frames`` wins; otherwise keep as many real frames as fit the embed
    budget (points × frames ≤ ``_VALUE_BUDGET``), evenly decimating only when the
    finite-element data is large. Small cases keep every saved frame.
    """
    if max_frames is not None and max_frames > 0:
        return max_frames
    points = max(int(geometry.points.shape[0]), 1)
    affordable = _VALUE_BUDGET // points
    return max(_MIN_PLAYBACK_FRAMES, min(total_frames, affordable))


def _weld_frame(frame: MeshFrame) -> tuple[MeshFrame, np.ndarray]:
    """Merge coincident mesh points so that shared cell faces cancel out.

    MFEM's ParaView output gives every element its own copy of its corner points, so no two
    cells share a face key and surface extraction returns the whole volume instead of the
    exterior. Welding by coordinate restores real face sharing. Returns the welded mesh plus,
    for each welded point, the index of the original point whose field value represents it.
    """
    points, representatives, inverse = np.unique(
        frame.points, axis=0, return_index=True, return_inverse=True
    )
    if points.shape[0] == frame.points.shape[0]:
        return frame, np.arange(frame.points.shape[0], dtype=np.int64)

    welded = MeshFrame(
        ref=frame.ref,
        points=points,
        cells=Cells(
            connectivity=inverse.reshape(-1)[frame.cells.connectivity].astype(np.int64, copy=False),
            offsets=frame.cells.offsets,
            types=frame.cells.types,
        ),
        point_data={},
        cell_data={},
    )
    return welded, representatives.astype(np.int64, copy=False)


def _build_render_geometry(frame: MeshFrame, *, max_triangles: int | None = None) -> RenderGeometry:
    mesh, representatives = _weld_frame(frame)
    if mesh.dimension <= 2:
        triangles = _triangles_for_2d(mesh)
    else:
        triangles = _surface_triangles(mesh)

    original_triangle_count = int(triangles.shape[0])
    original_point_count = int(mesh.points.shape[0])
    if max_triangles is not None and max_triangles > 0 and triangles.shape[0] > max_triangles:
        pick = np.linspace(0, triangles.shape[0] - 1, max_triangles, dtype=np.int64)
        triangles = triangles[np.unique(pick)]

    if triangles.size:
        used = np.unique(triangles.ravel())
        remap = np.full(mesh.points.shape[0], -1, dtype=np.int64)
        remap[used] = np.arange(used.shape[0], dtype=np.int64)
        triangles = remap[triangles].astype(np.int64, copy=False)
    else:
        used = np.arange(mesh.points.shape[0], dtype=np.int64)
        triangles = np.empty((0, 3), dtype=np.int64)

    points = mesh.points[used]
    axes = _active_axes(points)
    return RenderGeometry(
        points=points,
        triangles=triangles,
        source_point_ids=representatives[used],
        dimension=mesh.dimension,
        axes=axes,
        bounds=_bounds(points),
        original_point_count=original_point_count,
        original_triangle_count=original_triangle_count,
    )


def _point_values_for_geometry(frame: MeshFrame, field_name: str, geometry: RenderGeometry) -> np.ndarray:
    values, association = scalar_values(frame, field_name)
    if association == "point":
        if values.shape[0] != frame.points.shape[0]:
            raise ViewerError(
                f"Field '{field_name}' has {values.shape[0]} point values, "
                f"but the mesh has {frame.points.shape[0]} points."
            )
        return values[geometry.source_point_ids].astype(float, copy=False)

    point_values = _cell_values_to_point_values(frame, values.astype(float, copy=False))
    return point_values[geometry.source_point_ids]


def _cell_values_to_point_values(frame: MeshFrame, cell_values: np.ndarray) -> np.ndarray:
    sums = np.zeros(frame.points.shape[0], dtype=float)
    counts = np.zeros(frame.points.shape[0], dtype=float)
    for cell_index, (cell_type, conn) in enumerate(_iter_cells(frame.cells)):
        value = cell_values[cell_index]
        for point_id in _linear_vertices(cell_type, conn):
            sums[point_id] += value
            counts[point_id] += 1.0
    out = np.full(frame.points.shape[0], np.nan, dtype=float)
    mask = counts > 0
    out[mask] = sums[mask] / counts[mask]
    return out


def _same_geometry(a: RenderGeometry, b: RenderGeometry) -> bool:
    return (
        a.dimension == b.dimension
        and a.axes == b.axes
        and a.points.shape == b.points.shape
        and a.triangles.shape == b.triangles.shape
        and np.array_equal(a.points, b.points)
        and np.array_equal(a.triangles, b.triangles)
    )


def _mesh_fingerprint(frame: MeshFrame) -> tuple[object, ...]:
    """Identify a mesh by digest instead of by array comparison.

    Frames are read in worker processes that never see the reference frame, so mesh identity
    travels as a hash of the point and cell arrays rather than as the arrays themselves.
    """
    digest = hashlib.blake2b(digest_size=16)
    shapes: list[tuple[int, ...]] = []
    for array in (frame.points, frame.cells.connectivity, frame.cells.offsets, frame.cells.types):
        contiguous = np.ascontiguousarray(array)
        shapes.append(contiguous.shape)
        digest.update(contiguous.view(np.uint8).reshape(-1).data)
    return (tuple(shapes), digest.digest())


def _geometry_payload(geometry: RenderGeometry, precision: int) -> dict[str, object]:
    return {
        "dimension": geometry.dimension,
        "axes": list(geometry.axes),
        "axisLabels": ["x", "y", "z"],
        "bounds": _float_list(np.asarray(geometry.bounds, dtype=float), precision),
        "points": _encode_float32(geometry.points.reshape(-1)),
        "triangles": _encode_uint32(geometry.triangles.reshape(-1)),
        "pointCount": int(geometry.points.shape[0]),
        "triangleCount": int(geometry.triangles.shape[0]),
        "originalPointCount": geometry.original_point_count,
        "originalTriangleCount": geometry.original_triangle_count,
    }


def _bounds(points: np.ndarray) -> tuple[float, float, float, float, float, float]:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    return (
        float(mins[0]),
        float(maxs[0]),
        float(mins[1]),
        float(maxs[1]),
        float(mins[2]),
        float(maxs[2]),
    )


def _active_axes(points: np.ndarray) -> tuple[int, int]:
    ranges = np.ptp(points[:, :3], axis=0)
    order = np.argsort(ranges)[::-1]
    return int(order[0]), int(order[1])


def _clean_float(value: float | None, precision: int) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), precision)


def _float_list(values: np.ndarray, precision: int) -> list[float | None]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    rounded = np.round(arr, precision)
    finite = np.isfinite(rounded)
    if bool(finite.all()):
        return rounded.tolist()
    out = rounded.astype(object)
    out[~finite] = None
    return out.tolist()


def _encode_float32(values: np.ndarray) -> str:
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode("ascii")


def _encode_uint32(values: np.ndarray) -> str:
    return base64.b64encode(np.asarray(values, dtype="<u4").tobytes()).decode("ascii")


def _encode_quantized(values: np.ndarray, vmin: float, vmax: float) -> str:
    """Pack scalars as base64 uint16 steps over ``[vmin, vmax]``.

    ~2.7 bytes per value instead of ~9 for JSON floats, which is what lets a transient case
    embed every saved frame; the step is 1/65534 of the global range, far finer than the
    256-colour ramp the viewer draws with.
    """
    arr = np.asarray(values, dtype=float).reshape(-1)
    finite = np.isfinite(arr)
    span = max(float(vmax) - float(vmin), 1e-300)
    scaled = (np.where(finite, arr, vmin) - float(vmin)) / span * _QUANT_MAX
    quant = np.clip(np.rint(scaled), 0, _QUANT_MAX).astype("<u2")
    quant[~finite] = _QUANT_NAN
    return base64.b64encode(quant.tobytes()).decode("ascii")


def _render_html(payload: dict[str, object]) -> str:
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    payload_json = payload_json.replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read MFEM ParaViewDataCollection output and generate a standalone HTML viewer."
    )
    parser.add_argument("path", help="ParaView result directory, .pvd file, .pvtu file, or .vtu file.")
    parser.add_argument("-o", "--output", default=None, help="Output HTML path. Defaults to <case>.html.")
    parser.add_argument("--field", default=None, help="Field to export. Defaults to temperature/T if present.")
    parser.add_argument("--title", default=None, help="Title shown in the generated HTML.")
    parser.add_argument("--stride", type=int, default=1, help="Export every Nth frame for transient results.")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum number of frames to embed.")
    parser.add_argument(
        "--precision",
        type=int,
        default=6,
        help="Decimal precision for reported per-frame min/max and mesh bounds.",
    )
    parser.add_argument("--show-edges", action="store_true", help="Show mesh edges by default in HTML.")
    parser.add_argument("--hide-axes", action="store_true", help="Hide coordinate axes by default in HTML.")
    parser.add_argument(
        "--max-triangles",
        type=int,
        default=300_000,
        help="Maximum triangles embedded in HTML for large meshes. Use 0 to keep the full surface.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Processes used to read frames. Defaults to what the machine's cores and memory allow; "
        "1 reads serially.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    input_path = Path(args.path).expanduser().resolve()
    output = Path(args.output).expanduser() if args.output else Path(f"{input_path.stem}.html")

    try:
        html_path = generate_html(
            input_path,
            output,
            field=args.field,
            title=args.title,
            stride=args.stride,
            max_frames=args.max_frames,
            precision=args.precision,
            show_edges=args.show_edges,
            show_axes=not args.hide_axes,
            max_triangles=args.max_triangles if args.max_triangles > 0 else None,
            workers=args.workers,
        )
    except ViewerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"wrote: {html_path}")
    return 0


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MFEM ParaView Result</title>
<style>
:root {
  color-scheme: dark;
  --bg: #101214;
  --panel: #181b1f;
  --panel-2: #20242a;
  --text: #eef2f4;
  --muted: #99a4ad;
  --line: #333941;
  --accent: #3fb9a8;
  --warn: #e8b44f;
}
* { box-sizing: border-box; }
html, body { width: 100%; height: 100%; margin: 0; overflow: hidden; }
body {
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: var(--bg);
  color: var(--text);
}
.app {
  display: grid;
  grid-template-columns: minmax(260px, 320px) minmax(0, 1fr);
  width: 100%;
  height: 100%;
}
.panel {
  background: var(--panel);
  border-right: 1px solid var(--line);
  padding: 18px;
  overflow: auto;
}
.stage {
  position: relative;
  min-width: 0;
  background: #090a0b;
}
h1 {
  margin: 0 0 14px;
  font-size: 18px;
  line-height: 1.25;
  font-weight: 650;
}
.meta {
  display: grid;
  grid-template-columns: 96px minmax(0, 1fr);
  gap: 8px 10px;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.35;
  margin: 14px 0 18px;
}
.meta strong {
  color: var(--text);
  font-weight: 520;
  overflow-wrap: anywhere;
}
.control {
  margin: 16px 0;
}
.control label,
.check {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  color: var(--muted);
  font-size: 13px;
}
input[type="range"] {
  width: 100%;
  accent-color: var(--accent);
}
input[type="checkbox"] {
  width: 16px;
  height: 16px;
  accent-color: var(--accent);
}
.buttons {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
}
button {
  border: 1px solid var(--line);
  background: var(--panel-2);
  color: var(--text);
  height: 34px;
  border-radius: 6px;
  font: inherit;
  cursor: pointer;
}
button:hover {
  border-color: var(--accent);
}
.readout {
  min-height: 58px;
  padding: 10px 12px;
  background: #111417;
  border: 1px solid var(--line);
  border-radius: 6px;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.45;
}
.readout strong {
  color: var(--text);
  font-weight: 560;
}
#scene {
  display: block;
  width: 100%;
  height: 100%;
  cursor: grab;
}
#scene:active {
  cursor: grabbing;
}
.overlay {
  position: absolute;
  left: 18px;
  bottom: 16px;
  padding: 8px 10px;
  background: rgba(12, 14, 16, 0.72);
  border: 1px solid rgba(255,255,255,0.12);
  border-radius: 6px;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.4;
  pointer-events: none;
}
.probe {
  position: absolute;
  z-index: 3;
  display: none;
  min-width: 168px;
  padding: 8px 10px;
  background: rgba(12, 14, 16, 0.86);
  border: 1px solid rgba(255,255,255,0.16);
  border-radius: 6px;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.45;
  pointer-events: none;
  box-shadow: 0 8px 24px rgba(0,0,0,0.28);
}
.probe strong {
  color: var(--text);
  font-weight: 560;
}
.colorbar {
  position: absolute;
  right: 18px;
  top: 18px;
  display: grid;
  grid-template-columns: 42px 16px;
  gap: 8px;
  align-items: stretch;
  height: 220px;
  color: var(--muted);
  font-size: 12px;
  pointer-events: none;
}
.ticks {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  text-align: right;
}
.ramp {
  border: 1px solid rgba(255,255,255,0.18);
  border-radius: 4px;
  background: linear-gradient(to top, #000004, #420a68, #932667, #dd513a, #fca50a, #fcffa4);
}
.hidden { display: none; }
@media (max-width: 760px) {
  .app { grid-template-columns: 1fr; grid-template-rows: auto 1fr; }
  .panel {
    max-height: 42vh;
    border-right: 0;
    border-bottom: 1px solid var(--line);
  }
  .buttons { grid-template-columns: repeat(3, minmax(74px, 1fr)); }
}
</style>
</head>
<body>
<div class="app">
  <aside class="panel">
    <h1 id="title">MFEM ParaView Result</h1>
    <div class="meta">
      <span>Mode</span><strong id="mode"></strong>
      <span>Field</span><strong id="field"></strong>
      <span>Frames</span><strong id="frames"></strong>
      <span>Dimension</span><strong id="dimension"></strong>
      <span>Range</span><strong id="range"></strong>
    </div>
    <div class="buttons">
      <button id="play" title="Play or pause transient frames">Play</button>
      <button id="reset" title="Reset view">Reset</button>
      <button id="png" title="Save current canvas as PNG">PNG</button>
    </div>
    <div class="control">
      <label for="frameSlider"><span>Frame</span><strong id="frameNumber"></strong></label>
      <input id="frameSlider" type="range" min="0" max="0" value="0" step="1">
    </div>
    <div class="control">
      <label for="speed"><span>Speed</span><strong id="speedValue">350 ms</strong></label>
      <input id="speed" type="range" min="80" max="1500" value="350" step="10">
    </div>
    <div class="control">
      <label class="check" for="edges"><span>Mesh edges</span><input id="edges" type="checkbox"></label>
    </div>
    <div class="control">
      <label class="check" for="axes"><span>Coordinate axes</span><input id="axes" type="checkbox"></label>
    </div>
    <div class="readout" id="readout"></div>
  </aside>
  <main class="stage">
    <canvas id="scene"></canvas>
    <div class="probe" id="probe"></div>
    <div class="overlay" id="overlay"></div>
    <div class="colorbar" id="colorbar">
      <div class="ticks"><span id="tickMax"></span><span id="tickMid"></span><span id="tickMin"></span></div>
      <div class="ramp"></div>
    </div>
  </main>
</div>
<script id="payload" type="application/json">__PAYLOAD_JSON__</script>
<script>
"use strict";

const data = JSON.parse(document.getElementById("payload").textContent);
const canvas = document.getElementById("scene");
const ctx = canvas.getContext("2d");
const frameSlider = document.getElementById("frameSlider");
const playButton = document.getElementById("play");
const speedSlider = document.getElementById("speed");
const edgeToggle = document.getElementById("edges");
const axisToggle = document.getElementById("axes");
const probe = document.getElementById("probe");
const AXIS_COLORS = ["#f05d5e", "#65d46e", "#63a8ff"];
const PALETTE_SIZE = 256;
const PALETTE = buildPalette(PALETTE_SIZE);
const QUANT_MAX = 65534;
const QUANT_NAN = 65535;
const MAX_FULL_TRIANGLES = 350000;
const MAX_INTERACTIVE_TRIANGLES = 12000;
const INTERACTIVE_POINT_BUDGET = 9000;
const POINT_PREVIEW_TRIANGLE_THRESHOLD = 6000;
const PICK_CELL_SIZE = 28;

let nextGeometryId = 1;
let drawQueued = false;
let settleTimer = null;
preparePayload(data);

const state = {
  frame: Math.max(0, data.frames.length - 1),
  playing: false,
  timer: null,
  interactive: false,
  viewVersion: 0,
  rotX: -0.62,
  rotZ: 0.72,
  zoom: 0.9,
  panX: 0,
  panY: 0,
  dragging: false,
  lastX: 0,
  lastY: 0,
  mouseCanvasX: null,
  mouseCanvasY: null,
  mouseClientX: null,
  mouseClientY: null,
  lastProjection: null,
  lastGeometry: null,
  lastFrame: null,
  readoutKey: null
};

document.getElementById("title").textContent = data.title;
document.title = data.title;
document.getElementById("mode").textContent = data.mode;
document.getElementById("field").textContent = data.field;
document.getElementById("frames").textContent = `${data.exportedFrameCount} / ${data.frameCount}`;
document.getElementById("dimension").textContent = `${data.geometry.dimension}D`;
document.getElementById("range").textContent = `${formatNumber(data.globalMin)} .. ${formatNumber(data.globalMax)}`;
document.getElementById("tickMax").textContent = formatNumber(data.globalMax);
document.getElementById("tickMid").textContent = formatNumber((data.globalMin + data.globalMax) / 2);
document.getElementById("tickMin").textContent = formatNumber(data.globalMin);
edgeToggle.checked = Boolean(data.showEdges);
axisToggle.checked = data.showAxes !== false;
frameSlider.max = Math.max(0, data.frames.length - 1);
frameSlider.value = state.frame;
if (data.frames.length <= 1) {
  playButton.disabled = true;
}

function preparePayload(payload) {
  const vmin = Number(payload.globalMin);
  const vmax = Number(payload.globalMax);
  prepareGeometry(payload.geometry);
  for (const frame of payload.frames) {
    if (frame.geometry) {
      prepareGeometry(frame.geometry);
    }
    frame.values = decodeValues(frame.values, vmin, vmax);
    frame._colorCaches = new Map();
  }
}

function prepareGeometry(geometry) {
  geometry._id = nextGeometryId;
  nextGeometryId += 1;
  geometry.bounds = Float64Array.from(geometry.bounds);
  geometry.points = decodeFloat32(geometry.points);
  geometry.triangles = decodeUint32(geometry.triangles);
  geometry.pointCount = geometry.points.length / 3;
  geometry.triangleCount = geometry.triangles.length / 3;
  geometry._projection = null;
}

function decodeBase64(text) {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

function decodeFloat32(text) {
  const bytes = decodeBase64(text);
  return new Float32Array(bytes.buffer, 0, bytes.byteLength / 4);
}

function decodeUint32(text) {
  const bytes = decodeBase64(text);
  return new Uint32Array(bytes.buffer, 0, bytes.byteLength / 4);
}

function decodeValues(text, vmin, vmax) {
  const bytes = decodeBase64(text);
  const quant = new Uint16Array(bytes.buffer, 0, bytes.byteLength / 2);
  const step = (vmax - vmin) / QUANT_MAX;
  const out = new Float32Array(quant.length);
  for (let i = 0; i < quant.length; i += 1) {
    out[i] = quant[i] === QUANT_NAN ? NaN : vmin + quant[i] * step;
  }
  return out;
}

function resize() {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  markViewChanged();
  requestDraw();
}

function geometryFor(frame) {
  return frame.geometry || data.geometry;
}

function pointsOf(geometry) {
  return geometry.points;
}

function trianglesOf(geometry) {
  return geometry.triangles;
}

function currentFrame() {
  return data.frames[state.frame];
}

function updateReadout() {
  const frame = currentFrame();
  const key = `${state.frame}:${frame.time}:${frame.cycle}:${frame.min}:${frame.max}:${data.geometry.dimension}`;
  if (state.readoutKey === key) {
    return;
  }
  state.readoutKey = key;
  const timeText = frame.time === null || frame.time === undefined ? "n/a" : formatNumber(frame.time);
  const cycleText = frame.cycle === null || frame.cycle === undefined ? "n/a" : frame.cycle;
  document.getElementById("frameNumber").textContent = `${state.frame + 1} / ${data.frames.length}`;
  document.getElementById("readout").innerHTML =
    `<strong>t</strong>: ${timeText}<br>` +
    `<strong>cycle</strong>: ${cycleText}<br>` +
    `<strong>min/max</strong>: ${formatNumber(frame.min)} .. ${formatNumber(frame.max)}`;
  document.getElementById("overlay").textContent =
    data.geometry.dimension >= 3
      ? "Drag rotate | Shift+drag pan | Wheel zoom | Double click reset"
      : "Drag pan | Wheel zoom | Double click reset";
}

function markViewChanged() {
  state.viewVersion += 1;
}

function requestDraw(options = {}) {
  if (options.interactive) {
    state.interactive = true;
    if (settleTimer) {
      clearTimeout(settleTimer);
    }
    settleTimer = setTimeout(() => {
      state.interactive = false;
      settleTimer = null;
      requestDraw();
    }, 120);
  }
  if (drawQueued) {
    return;
  }
  drawQueued = true;
  window.requestAnimationFrame(() => {
    drawQueued = false;
    draw();
  });
}

function finishInteraction() {
  if (settleTimer) {
    clearTimeout(settleTimer);
    settleTimer = null;
  }
  state.interactive = false;
  requestDraw();
}

function resetView() {
  state.rotX = -0.62;
  state.rotZ = 0.72;
  state.zoom = 0.9;
  state.panX = 0;
  state.panY = 0;
  markViewChanged();
  requestDraw();
}

function projectGeometry(geometry) {
  const cached = geometry._projection;
  if (
    cached &&
    cached.viewVersion === state.viewVersion &&
    cached.width === canvas.width &&
    cached.height === canvas.height
  ) {
    return cached;
  }

  const points = geometry.points;
  const pointCount = geometry.pointCount;
  const bounds = geometry.bounds;
  const cx = (bounds[0] + bounds[1]) * 0.5;
  const cy = (bounds[2] + bounds[3]) * 0.5;
  const cz = (bounds[4] + bounds[5]) * 0.5;
  const sx = Math.max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4], 1e-12);
  const scale = state.zoom * Math.min(canvas.width, canvas.height) * 0.76;
  const projected = {
    viewVersion: state.viewVersion,
    width: canvas.width,
    height: canvas.height,
    x: new Float32Array(pointCount),
    y: new Float32Array(pointCount),
    z: new Float32Array(pointCount),
    pickGrid: null
  };

  if (geometry.dimension <= 2) {
    const ax0 = geometry.axes[0];
    const ax1 = geometry.axes[1];
    for (let index = 0; index < pointCount; index += 1) {
      const i = index * 3;
      const values = [
        (points[i] - cx) / sx,
        (points[i + 1] - cy) / sx,
        (points[i + 2] - cz) / sx
      ];
      projected.x[index] = canvas.width * 0.5 + state.panX + values[ax0] * scale;
      projected.y[index] = canvas.height * 0.5 + state.panY - values[ax1] * scale;
      projected.z[index] = 0;
    }
  } else {
    const czr = Math.cos(state.rotZ);
    const szr = Math.sin(state.rotZ);
    const cxr = Math.cos(state.rotX);
    const sxr = Math.sin(state.rotX);
    for (let index = 0; index < pointCount; index += 1) {
      const i = index * 3;
      const x = (points[i] - cx) / sx;
      const y = (points[i + 1] - cy) / sx;
      const z = (points[i + 2] - cz) / sx;
      const x1 = x * czr - y * szr;
      const y1 = x * szr + y * czr;
      const z1 = z;
      const y2 = y1 * cxr - z1 * sxr;
      const z2 = y1 * sxr + z1 * cxr;
      projected.x[index] = canvas.width * 0.5 + state.panX + x1 * scale;
      projected.y[index] = canvas.height * 0.5 + state.panY - y2 * scale;
      projected.z[index] = z2;
    }
  }

  geometry._projection = projected;
  return projected;
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#090a0b";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const frame = currentFrame();
  const geometry = geometryFor(frame);
  const projection = projectGeometry(geometry);
  const triangles = trianglesOf(geometry);
  const values = frame.values;
  const vmin = Number(data.globalMin);
  const vmax = Number(data.globalMax);
  const edge = edgeToggle.checked;
  const triangleStride = renderStride(geometry, state.interactive);
  const pointPreview = shouldUsePointPreview(geometry);

  if (pointPreview) {
    drawPointPreview(projection, geometry);
  } else if (!triangles.length) {
    drawPoints(projection, values, geometry, vmin, vmax);
  } else {
    drawTriangles(projection, triangles, frame, geometry, vmin, vmax, edge, triangleStride, state.interactive);
  }
  if (axisToggle.checked) {
    drawCoordinateAxes(geometry);
  }
  state.lastProjection = projection;
  state.lastGeometry = geometry;
  state.lastFrame = frame;
  updateReadout();
  updateProbe();
}

function renderStride(geometry, interactive) {
  const target = interactive ? MAX_INTERACTIVE_TRIANGLES : MAX_FULL_TRIANGLES;
  return Math.max(1, Math.ceil(geometry.triangleCount / target));
}

function shouldUsePointPreview(geometry) {
  return (
    state.interactive &&
    geometry.dimension >= 3 &&
    geometry.triangleCount > POINT_PREVIEW_TRIANGLE_THRESHOLD
  );
}

function drawTriangles(projection, triangles, frame, geometry, vmin, vmax, edge, stride, interactive) {
  const colorCache = triangleColorCache(frame, geometry, vmin, vmax);
  if (geometry.dimension >= 3 && interactive) {
    drawSequentialTriangles(projection, triangles, colorCache.indices, false, stride);
  } else if (geometry.dimension >= 3) {
    drawDepthSortedTriangles(projection, triangles, colorCache.indices, edge, stride);
  } else if (edge || stride > 1) {
    drawSequentialTriangles(projection, triangles, colorCache.indices, edge, stride);
  } else {
    drawBatchedTriangles(projection, triangles, colorBuckets(colorCache));
  }
}

function drawSequentialTriangles(projection, triangles, colorIndices, edge, stride) {
  const px = projection.x;
  const py = projection.y;
  const lineWidth = Math.max(0.45, window.devicePixelRatio || 1);
  for (let tri = 0; tri < triangles.length / 3; tri += stride) {
    const i = tri * 3;
    const a = triangles[i];
    const b = triangles[i + 1];
    const c = triangles[i + 2];
    ctx.beginPath();
    ctx.moveTo(px[a], py[a]);
    ctx.lineTo(px[b], py[b]);
    ctx.lineTo(px[c], py[c]);
    ctx.closePath();
    ctx.fillStyle = PALETTE[colorIndices[tri]];
    ctx.fill();
    if (edge) {
      ctx.strokeStyle = "rgba(8, 10, 12, 0.35)";
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    }
  }
}

function drawBatchedTriangles(projection, triangles, buckets) {
  const px = projection.x;
  const py = projection.y;
  const chunkSize = 7000;
  for (let color = 0; color < buckets.length; color += 1) {
    const bucket = buckets[color];
    if (!bucket.length) {
      continue;
    }
    ctx.beginPath();
    let pending = 0;
    ctx.fillStyle = PALETTE[color];
    for (let i = 0; i < bucket.length; i += 1) {
      const tri = bucket[i] * 3;
      const a = triangles[tri];
      const b = triangles[tri + 1];
      const c = triangles[tri + 2];
      ctx.moveTo(px[a], py[a]);
      ctx.lineTo(px[b], py[b]);
      ctx.lineTo(px[c], py[c]);
      ctx.closePath();
      pending += 1;
      if (pending >= chunkSize) {
        ctx.fill();
        ctx.beginPath();
        pending = 0;
      }
    }
    if (pending) {
      ctx.fill();
    }
  }
}

function drawDepthSortedTriangles(projection, triangles, colorIndices, edge, stride) {
  const px = projection.x;
  const py = projection.y;
  const order = depthOrder(projection, triangles, stride);
  const lineWidth = Math.max(0.45, window.devicePixelRatio || 1);
  for (let i = 0; i < order.length; i += 1) {
    const triIndex = order[i];
    const tri = triIndex * 3;
    const a = triangles[tri];
    const b = triangles[tri + 1];
    const c = triangles[tri + 2];
    ctx.beginPath();
    ctx.moveTo(px[a], py[a]);
    ctx.lineTo(px[b], py[b]);
    ctx.lineTo(px[c], py[c]);
    ctx.closePath();
    ctx.fillStyle = PALETTE[colorIndices[triIndex]];
    ctx.fill();
    if (edge) {
      ctx.strokeStyle = "rgba(8, 10, 12, 0.35)";
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    }
  }
}

function depthOrder(projection, triangles, stride) {
  if (!projection.depthOrders) {
    projection.depthOrders = new Map();
  }
  const cached = projection.depthOrders.get(stride);
  if (cached) {
    return cached;
  }
  const pz = projection.z;
  const triangleCount = triangles.length / 3;
  const depths = new Float32Array(triangleCount);
  const order = [];
  for (let tri = 0; tri < triangleCount; tri += stride) {
    const i = tri * 3;
    depths[tri] = (pz[triangles[i]] + pz[triangles[i + 1]] + pz[triangles[i + 2]]) / 3;
    order.push(tri);
  }
  order.sort((a, b) => depths[a] - depths[b]);
  projection.depthOrders.set(stride, order);
  return order;
}

function triangleColorCache(frame, geometry, vmin, vmax) {
  const key = `${geometry._id}:${vmin}:${vmax}`;
  const cached = frame._colorCaches.get(key);
  if (cached) {
    return cached;
  }
  const triangles = geometry.triangles;
  const values = frame.values;
  const triangleCount = triangles.length / 3;
  const indices = new Uint8Array(triangleCount);
  for (let tri = 0; tri < triangleCount; tri += 1) {
    const i = tri * 3;
    const value =
      (valueOr(values[triangles[i]], vmin) +
        valueOr(values[triangles[i + 1]], vmin) +
        valueOr(values[triangles[i + 2]], vmin)) /
      3;
    indices[tri] = paletteIndex(value, vmin, vmax);
  }
  const next = { indices, buckets: null };
  frame._colorCaches.set(key, next);
  return next;
}

// Per-colour triangle lists cost far more memory than the index array, so only the batched
// 2D path pays for them, and only for the frames it actually draws.
function colorBuckets(cache) {
  if (!cache.buckets) {
    const buckets = Array.from({ length: PALETTE_SIZE }, () => []);
    for (let tri = 0; tri < cache.indices.length; tri += 1) {
      buckets[cache.indices[tri]].push(tri);
    }
    cache.buckets = buckets;
  }
  return cache.buckets;
}

function drawPoints(projection, values, geometry, vmin, vmax) {
  const radius = Math.max(1.2, (window.devicePixelRatio || 1) * 1.4);
  const step = Math.max(1, Math.ceil(geometry.pointCount / (state.interactive ? 90000 : 350000)));
  for (let i = 0; i < geometry.pointCount; i += step) {
    ctx.fillStyle = PALETTE[paletteIndex(valueOr(values[i], vmin), vmin, vmax)];
    ctx.fillRect(projection.x[i] - radius, projection.y[i] - radius, radius * 2, radius * 2);
  }
}

function drawPointPreview(projection, geometry) {
  const dpr = window.devicePixelRatio || 1;
  const radius = Math.max(1, 1.15 * dpr);
  const step = Math.max(1, Math.ceil(geometry.pointCount / INTERACTIVE_POINT_BUDGET));
  ctx.fillStyle = "rgba(238, 242, 244, 0.72)";
  for (let i = 0; i < geometry.pointCount; i += step) {
    ctx.fillRect(projection.x[i] - radius, projection.y[i] - radius, radius * 2, radius * 2);
  }
}

function updateProbeFromEvent(event) {
  const coords = eventToCanvas(event);
  state.mouseCanvasX = coords[0];
  state.mouseCanvasY = coords[1];
  state.mouseClientX = event.clientX;
  state.mouseClientY = event.clientY;
  updateProbe();
}

function updateProbe() {
  if (
    state.dragging ||
    state.mouseCanvasX === null ||
    !state.lastProjection ||
    !state.lastGeometry ||
    !state.lastFrame
  ) {
    hideProbe();
    return;
  }
  const dpr = window.devicePixelRatio || 1;
  const hit = nearestProjectedPoint(
    state.lastProjection,
    state.mouseCanvasX,
    state.mouseCanvasY,
    Math.max(9 * dpr, 7)
  );
  if (!hit) {
    hideProbe();
    return;
  }

  const geometry = state.lastGeometry;
  const frame = state.lastFrame;
  const points = geometry.points;
  const i = hit.index * 3;
  const value = frame.values[hit.index];
  probe.innerHTML =
    `<strong>x</strong>: ${formatNumber(points[i])}<br>` +
    `<strong>y</strong>: ${formatNumber(points[i + 1])}<br>` +
    `<strong>z</strong>: ${formatNumber(points[i + 2])}<br>` +
    `<strong>${escapeHtml(data.field)}</strong>: ${formatNumber(value)}`;
  positionProbe();
  probe.style.display = "block";
}

function hideProbe() {
  probe.style.display = "none";
}

function positionProbe() {
  const stageRect = canvas.parentElement.getBoundingClientRect();
  const width = probe.offsetWidth || 180;
  const height = probe.offsetHeight || 86;
  let left = state.mouseClientX - stageRect.left + 12;
  let top = state.mouseClientY - stageRect.top + 12;
  if (left + width > stageRect.width - 8) {
    left = state.mouseClientX - stageRect.left - width - 12;
  }
  if (top + height > stageRect.height - 8) {
    top = state.mouseClientY - stageRect.top - height - 12;
  }
  probe.style.left = `${Math.max(8, left)}px`;
  probe.style.top = `${Math.max(8, top)}px`;
}

function eventToCanvas(event) {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  return [(event.clientX - rect.left) * dpr, (event.clientY - rect.top) * dpr];
}

function nearestProjectedPoint(projection, x, y, radius) {
  const grid = projection.pickGrid || buildPickGrid(projection);
  const gx = Math.floor((x + grid.pad) / grid.cell);
  const gy = Math.floor((y + grid.pad) / grid.cell);
  const radius2 = radius * radius;
  let best = null;
  let bestDistance = radius2;
  for (let oy = -1; oy <= 1; oy += 1) {
    for (let ox = -1; ox <= 1; ox += 1) {
      const bucket = grid.buckets.get(gx + ox + (gy + oy) * grid.cols);
      if (!bucket) {
        continue;
      }
      for (let i = 0; i < bucket.length; i += 1) {
        const index = bucket[i];
        const dx = projection.x[index] - x;
        const dy = projection.y[index] - y;
        const distance = dx * dx + dy * dy;
        if (distance < bestDistance) {
          bestDistance = distance;
          best = index;
        }
      }
    }
  }
  return best === null ? null : { index: best, distance: Math.sqrt(bestDistance) };
}

function buildPickGrid(projection) {
  const dpr = window.devicePixelRatio || 1;
  const cell = Math.max(18, PICK_CELL_SIZE * dpr);
  const pad = cell;
  const cols = Math.max(1, Math.ceil((canvas.width + pad * 2) / cell));
  const buckets = new Map();
  for (let index = 0; index < projection.x.length; index += 1) {
    const x = projection.x[index];
    const y = projection.y[index];
    if (x < -pad || y < -pad || x > canvas.width + pad || y > canvas.height + pad) {
      continue;
    }
    const gx = Math.floor((x + pad) / cell);
    const gy = Math.floor((y + pad) / cell);
    const key = gx + gy * cols;
    let bucket = buckets.get(key);
    if (!bucket) {
      bucket = [];
      buckets.set(key, bucket);
    }
    bucket.push(index);
  }
  const grid = { cell, pad, cols, buckets };
  projection.pickGrid = grid;
  return grid;
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function drawCoordinateAxes(geometry) {
  const dpr = window.devicePixelRatio || 1;
  const side = Math.max(58 * dpr, Math.min(98 * dpr, Math.min(canvas.width, canvas.height) * 0.16));
  const margin = 20 * dpr;
  const origin = [canvas.width - margin - side * 0.44, canvas.height - margin - side * 0.36];
  const length = side * 0.55;
  const labels = geometry.axisLabels || ["x", "y", "z"];

  ctx.save();
  drawAxisBackplate(origin, side);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.font = `${Math.max(11, 12 * dpr)}px Inter, ui-sans-serif, system-ui, sans-serif`;

  if (geometry.dimension <= 2) {
    const axes = geometry.axes || [0, 1];
    drawAxisArrow(
      origin,
      [origin[0] + length, origin[1]],
      AXIS_COLORS[axes[0]] || "#ffffff",
      String(labels[axes[0]] || "x").toUpperCase(),
      dpr
    );
    drawAxisArrow(
      origin,
      [origin[0], origin[1] - length],
      AXIS_COLORS[axes[1]] || "#ffffff",
      String(labels[axes[1]] || "y").toUpperCase(),
      dpr
    );
  } else {
    const axes = [
      { label: "X", color: AXIS_COLORS[0], vector: rotateAxisVector(1, 0, 0) },
      { label: "Y", color: AXIS_COLORS[1], vector: rotateAxisVector(0, 1, 0) },
      { label: "Z", color: AXIS_COLORS[2], vector: rotateAxisVector(0, 0, 1) }
    ];
    axes.sort((a, b) => a.vector[2] - b.vector[2]);
    for (const axis of axes) {
      drawAxisArrow(
        origin,
        [origin[0] + axis.vector[0] * length, origin[1] - axis.vector[1] * length],
        axis.color,
        axis.label,
        dpr
      );
    }
  }

  drawAxisOrigin(origin, dpr);
  ctx.restore();
}

function drawAxisBackplate(origin, side) {
  const x = origin[0] - side * 0.48;
  const y = origin[1] - side * 0.62;
  const w = side * 1.12;
  const h = side * 1.06;
  ctx.fillStyle = "rgba(9, 10, 11, 0.54)";
  ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
  ctx.lineWidth = Math.max(1, (window.devicePixelRatio || 1) * 0.75);
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.fill();
  ctx.stroke();
}

function drawAxisOrigin(origin, dpr) {
  ctx.fillStyle = "rgba(238, 242, 244, 0.9)";
  ctx.beginPath();
  ctx.arc(origin[0], origin[1], Math.max(2.4, 2.7 * dpr), 0, Math.PI * 2);
  ctx.fill();
}

function drawAxisArrow(origin, end, color, label, dpr) {
  const dx = end[0] - origin[0];
  const dy = end[1] - origin[1];
  const angle = Math.atan2(dy, dx);
  const head = Math.max(6, 7 * dpr);
  const labelGap = Math.max(5, 5 * dpr);

  ctx.strokeStyle = "rgba(0, 0, 0, 0.42)";
  ctx.lineWidth = Math.max(4, 4.5 * dpr);
  ctx.beginPath();
  ctx.moveTo(origin[0], origin[1]);
  ctx.lineTo(end[0], end[1]);
  ctx.stroke();

  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(1.7, 2 * dpr);
  ctx.beginPath();
  ctx.moveTo(origin[0], origin[1]);
  ctx.lineTo(end[0], end[1]);
  ctx.stroke();

  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(end[0], end[1]);
  ctx.lineTo(end[0] - head * Math.cos(angle - Math.PI / 6), end[1] - head * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(end[0] - head * Math.cos(angle + Math.PI / 6), end[1] - head * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();

  const labelX = end[0] + Math.cos(angle) * labelGap;
  const labelY = end[1] + Math.sin(angle) * labelGap;
  ctx.textAlign = dx < -1 ? "right" : "left";
  ctx.textBaseline = dy < -1 ? "bottom" : "top";
  ctx.strokeStyle = "rgba(0, 0, 0, 0.68)";
  ctx.lineWidth = Math.max(2.2, 2.5 * dpr);
  ctx.strokeText(label, labelX, labelY);
  ctx.fillStyle = color;
  ctx.fillText(label, labelX, labelY);
}

function rotateAxisVector(x, y, z) {
  const czr = Math.cos(state.rotZ);
  const szr = Math.sin(state.rotZ);
  const cxr = Math.cos(state.rotX);
  const sxr = Math.sin(state.rotX);
  const x1 = x * czr - y * szr;
  const y1 = x * szr + y * czr;
  const z1 = z;
  const y2 = y1 * cxr - z1 * sxr;
  const z2 = y1 * sxr + z1 * cxr;
  return [x1, y2, z2];
}

function valueOr(value, fallback) {
  return Number.isFinite(value) ? Number(value) : fallback;
}

function buildPalette(size) {
  const colors = [];
  for (let i = 0; i < size; i += 1) {
    colors.push(colorFor(i / Math.max(size - 1, 1), 0, 1));
  }
  return colors;
}

function paletteIndex(value, vmin, vmax) {
  const span = Math.max(vmax - vmin, 1e-12);
  const t = Math.max(0, Math.min(1, (value - vmin) / span));
  return Math.max(0, Math.min(PALETTE_SIZE - 1, Math.round(t * (PALETTE_SIZE - 1))));
}

function colorFor(value, vmin, vmax) {
  const span = Math.max(vmax - vmin, 1e-12);
  const t = Math.max(0, Math.min(1, (value - vmin) / span));
  const stops = [
    [0.00, [0, 0, 4]],
    [0.18, [38, 12, 78]],
    [0.36, [120, 28, 109]],
    [0.55, [204, 71, 77]],
    [0.74, [247, 148, 31]],
    [1.00, [252, 255, 164]]
  ];
  for (let i = 0; i < stops.length - 1; i += 1) {
    const left = stops[i];
    const right = stops[i + 1];
    if (t >= left[0] && t <= right[0]) {
      const local = (t - left[0]) / Math.max(right[0] - left[0], 1e-12);
      const r = Math.round(left[1][0] + (right[1][0] - left[1][0]) * local);
      const g = Math.round(left[1][1] + (right[1][1] - left[1][1]) * local);
      const b = Math.round(left[1][2] + (right[1][2] - left[1][2]) * local);
      return `rgb(${r},${g},${b})`;
    }
  }
  return "rgb(252,255,164)";
}

function formatNumber(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "n/a";
  }
  const number = Number(value);
  if (Math.abs(number) >= 10000 || (Math.abs(number) > 0 && Math.abs(number) < 0.001)) {
    return number.toExponential(3);
  }
  return Number(number.toPrecision(6)).toString();
}

function setPlaying(next) {
  state.playing = next;
  playButton.textContent = next ? "Pause" : "Play";
  if (state.timer) {
    clearInterval(state.timer);
    state.timer = null;
  }
  if (next) {
    state.timer = setInterval(() => {
      state.frame = (state.frame + 1) % data.frames.length;
      frameSlider.value = state.frame;
      // Full quality: advancing a frame reuses the cached projection and depth order, so only
      // the colours change. The interactive preview would drop the field colours for nothing.
      requestDraw();
    }, Number(speedSlider.value));
  }
}

playButton.addEventListener("click", () => setPlaying(!state.playing));
document.getElementById("reset").addEventListener("click", resetView);
document.getElementById("png").addEventListener("click", () => {
  if (drawQueued) {
    drawQueued = false;
  }
  const wasInteractive = state.interactive;
  state.interactive = false;
  draw();
  state.interactive = wasInteractive;
  const link = document.createElement("a");
  link.download = `${data.title || "mfem-result"}-frame-${state.frame + 1}.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
});
frameSlider.addEventListener("input", () => {
  state.frame = Number(frameSlider.value);
  requestDraw();
});
speedSlider.addEventListener("input", () => {
  document.getElementById("speedValue").textContent = `${speedSlider.value} ms`;
  if (state.playing) {
    setPlaying(true);
  }
});
edgeToggle.addEventListener("change", () => requestDraw());
axisToggle.addEventListener("change", () => requestDraw());

canvas.addEventListener("pointerdown", (event) => {
  state.dragging = true;
  state.lastX = event.clientX;
  state.lastY = event.clientY;
  hideProbe();
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", (event) => {
  if (!state.dragging) {
    updateProbeFromEvent(event);
    return;
  }
  const dpr = window.devicePixelRatio || 1;
  const dx = event.clientX - state.lastX;
  const dy = event.clientY - state.lastY;
  state.lastX = event.clientX;
  state.lastY = event.clientY;
  const geometry = geometryFor(currentFrame());
  if (geometry.dimension >= 3 && !event.shiftKey) {
    state.rotZ += dx * 0.008;
    state.rotX += dy * 0.008;
  } else {
    state.panX += dx * dpr;
    state.panY += dy * dpr;
  }
  markViewChanged();
  requestDraw({ interactive: true });
});
canvas.addEventListener("pointerup", (event) => {
  state.dragging = false;
  canvas.releasePointerCapture(event.pointerId);
  const coords = eventToCanvas(event);
  state.mouseCanvasX = coords[0];
  state.mouseCanvasY = coords[1];
  state.mouseClientX = event.clientX;
  state.mouseClientY = event.clientY;
  hideProbe();
  finishInteraction();
});
canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  const factor = event.deltaY < 0 ? 1.08 : 0.92;
  state.zoom = Math.max(0.08, Math.min(20, state.zoom * factor));
  markViewChanged();
  requestDraw({ interactive: true });
}, { passive: false });
canvas.addEventListener("dblclick", resetView);
canvas.addEventListener("pointerleave", () => {
  state.mouseCanvasX = null;
  state.mouseCanvasY = null;
  hideProbe();
});
window.addEventListener("resize", resize);

resize();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
