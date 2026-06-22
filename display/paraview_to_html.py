#!/usr/bin/env python3
"""Generate a standalone HTML viewer from MFEM ParaView output."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    from display.mfem_paraview_viewer import (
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
) -> Path:
    """Read MFEM ParaView output and write a self-contained HTML viewer."""

    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    frames = discover_frames(input_path)
    selected_frames = _select_frames(frames, stride=stride, max_frames=max_frames)
    if not selected_frames:
        raise ViewerError("No frames selected for HTML export.")

    first_frame = read_frame(selected_frames[0])
    field_name = choose_field(first_frame, field)
    base_geometry = _build_render_geometry(first_frame)

    frame_payloads: list[dict[str, object]] = []
    global_min = math.inf
    global_max = -math.inf
    shared_geometry = True

    for ref in selected_frames:
        frame = first_frame if ref == selected_frames[0] else read_frame(ref)
        geometry = _build_render_geometry(frame)
        if not _same_geometry(base_geometry, geometry):
            shared_geometry = False
        values = _point_values_for_geometry(frame, field_name, geometry)
        finite = values[np.isfinite(values)]
        frame_min = float(finite.min()) if finite.size else None
        frame_max = float(finite.max()) if finite.size else None
        if frame_min is not None:
            global_min = min(global_min, frame_min)
        if frame_max is not None:
            global_max = max(global_max, frame_max)

        item: dict[str, object] = {
            "index": ref.index,
            "time": ref.time,
            "cycle": ref.cycle,
            "path": str(ref.path),
            "min": _clean_float(frame_min, precision),
            "max": _clean_float(frame_max, precision),
            "values": _float_list(values, precision),
        }
        if not _same_geometry(base_geometry, geometry):
            item["geometry"] = _geometry_payload(geometry, precision)
        frame_payloads.append(item)

    if not math.isfinite(global_min) or not math.isfinite(global_max):
        global_min = 0.0
        global_max = 1.0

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
        "globalMin": _clean_float(global_min, precision),
        "globalMax": _clean_float(global_max, precision),
        "showEdges": show_edges,
    }

    html = _render_html(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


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


def _build_render_geometry(frame: MeshFrame) -> RenderGeometry:
    if frame.dimension <= 2:
        triangles = _triangles_for_2d(frame)
    else:
        triangles = _surface_triangles(frame)

    if triangles.size:
        used = np.unique(triangles.ravel())
        remap = np.full(frame.points.shape[0], -1, dtype=np.int64)
        remap[used] = np.arange(used.shape[0], dtype=np.int64)
        triangles = remap[triangles].astype(np.int64, copy=False)
    else:
        used = np.arange(frame.points.shape[0], dtype=np.int64)
        triangles = np.empty((0, 3), dtype=np.int64)

    points = frame.points[used]
    axes = _active_axes(points)
    return RenderGeometry(
        points=points,
        triangles=triangles,
        source_point_ids=used,
        dimension=frame.dimension,
        axes=axes,
        bounds=_bounds(points),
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
        and np.allclose(a.points, b.points)
        and np.array_equal(a.triangles, b.triangles)
    )


def _geometry_payload(geometry: RenderGeometry, precision: int) -> dict[str, object]:
    return {
        "dimension": geometry.dimension,
        "axes": list(geometry.axes),
        "axisLabels": ["x", "y", "z"],
        "bounds": _float_list(np.asarray(geometry.bounds, dtype=float), precision),
        "points": _float_list(geometry.points.reshape(-1), precision),
        "triangles": geometry.triangles.reshape(-1).astype(int).tolist(),
        "pointCount": int(geometry.points.shape[0]),
        "triangleCount": int(geometry.triangles.shape[0]),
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
    out: list[float | None] = []
    for value in arr:
        if math.isfinite(float(value)):
            out.append(round(float(value), precision))
        else:
            out.append(None)
    return out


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
    parser.add_argument("--precision", type=int, default=6, help="Decimal precision embedded in HTML.")
    parser.add_argument("--show-edges", action="store_true", help="Show mesh edges by default in HTML.")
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
    <div class="readout" id="readout"></div>
  </aside>
  <main class="stage">
    <canvas id="scene"></canvas>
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

const state = {
  frame: Math.max(0, data.frames.length - 1),
  playing: false,
  timer: null,
  rotX: -0.62,
  rotZ: 0.72,
  zoom: 0.9,
  panX: 0,
  panY: 0,
  dragging: false,
  lastX: 0,
  lastY: 0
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
frameSlider.max = Math.max(0, data.frames.length - 1);
frameSlider.value = state.frame;
if (data.frames.length <= 1) {
  playButton.disabled = true;
}

function resize() {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  draw();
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

function resetView() {
  state.rotX = -0.62;
  state.rotZ = 0.72;
  state.zoom = 0.9;
  state.panX = 0;
  state.panY = 0;
  draw();
}

function projectPoint(points, index, geometry) {
  const i = index * 3;
  const bounds = geometry.bounds;
  const cx = (bounds[0] + bounds[1]) * 0.5;
  const cy = (bounds[2] + bounds[3]) * 0.5;
  const cz = (bounds[4] + bounds[5]) * 0.5;
  const sx = Math.max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4], 1e-12);
  const scale = state.zoom * Math.min(canvas.width, canvas.height) * 0.76;

  let x = (points[i] - cx) / sx;
  let y = (points[i + 1] - cy) / sx;
  let z = (points[i + 2] - cz) / sx;

  if (geometry.dimension <= 2) {
    const ax0 = geometry.axes[0];
    const ax1 = geometry.axes[1];
    const values = [x, y, z];
    return [
      canvas.width * 0.5 + state.panX + values[ax0] * scale,
      canvas.height * 0.5 + state.panY - values[ax1] * scale,
      0
    ];
  }

  const czr = Math.cos(state.rotZ);
  const szr = Math.sin(state.rotZ);
  const cxr = Math.cos(state.rotX);
  const sxr = Math.sin(state.rotX);
  const x1 = x * czr - y * szr;
  const y1 = x * szr + y * czr;
  const z1 = z;
  const y2 = y1 * cxr - z1 * sxr;
  const z2 = y1 * sxr + z1 * cxr;
  return [
    canvas.width * 0.5 + state.panX + x1 * scale,
    canvas.height * 0.5 + state.panY - y2 * scale,
    z2
  ];
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#090a0b";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const frame = currentFrame();
  const geometry = geometryFor(frame);
  const points = pointsOf(geometry);
  const triangles = trianglesOf(geometry);
  const values = frame.values;
  const vmin = Number(data.globalMin);
  const vmax = Number(data.globalMax);
  const edge = edgeToggle.checked;

  if (!triangles.length) {
    drawPoints(points, values, geometry, vmin, vmax);
  } else {
    drawTriangles(points, triangles, values, geometry, vmin, vmax, edge);
  }
  updateReadout();
}

function drawTriangles(points, triangles, values, geometry, vmin, vmax, edge) {
  const items = [];
  for (let i = 0; i < triangles.length; i += 3) {
    const a = triangles[i];
    const b = triangles[i + 1];
    const c = triangles[i + 2];
    const pa = projectPoint(points, a, geometry);
    const pb = projectPoint(points, b, geometry);
    const pc = projectPoint(points, c, geometry);
    const va = valueOr(values[a], vmin);
    const vb = valueOr(values[b], vmin);
    const vc = valueOr(values[c], vmin);
    const value = (va + vb + vc) / 3;
    items.push({
      p: [pa, pb, pc],
      z: (pa[2] + pb[2] + pc[2]) / 3,
      color: colorFor(value, vmin, vmax)
    });
  }
  if (geometry.dimension >= 3) {
    items.sort((a, b) => a.z - b.z);
  }
  for (const item of items) {
    ctx.beginPath();
    ctx.moveTo(item.p[0][0], item.p[0][1]);
    ctx.lineTo(item.p[1][0], item.p[1][1]);
    ctx.lineTo(item.p[2][0], item.p[2][1]);
    ctx.closePath();
    ctx.fillStyle = item.color;
    ctx.fill();
    if (edge) {
      ctx.strokeStyle = "rgba(8, 10, 12, 0.35)";
      ctx.lineWidth = Math.max(0.45, window.devicePixelRatio || 1);
      ctx.stroke();
    }
  }
}

function drawPoints(points, values, geometry, vmin, vmax) {
  const radius = Math.max(1.2, (window.devicePixelRatio || 1) * 1.4);
  for (let i = 0; i < points.length / 3; i += 1) {
    const p = projectPoint(points, i, geometry);
    ctx.fillStyle = colorFor(valueOr(values[i], vmin), vmin, vmax);
    ctx.fillRect(p[0] - radius, p[1] - radius, radius * 2, radius * 2);
  }
}

function valueOr(value, fallback) {
  return value === null || value === undefined || Number.isNaN(value) ? fallback : Number(value);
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
      draw();
    }, Number(speedSlider.value));
  }
}

playButton.addEventListener("click", () => setPlaying(!state.playing));
document.getElementById("reset").addEventListener("click", resetView);
document.getElementById("png").addEventListener("click", () => {
  const link = document.createElement("a");
  link.download = `${data.title || "mfem-result"}-frame-${state.frame + 1}.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
});
frameSlider.addEventListener("input", () => {
  state.frame = Number(frameSlider.value);
  draw();
});
speedSlider.addEventListener("input", () => {
  document.getElementById("speedValue").textContent = `${speedSlider.value} ms`;
  if (state.playing) {
    setPlaying(true);
  }
});
edgeToggle.addEventListener("change", draw);

canvas.addEventListener("pointerdown", (event) => {
  state.dragging = true;
  state.lastX = event.clientX;
  state.lastY = event.clientY;
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", (event) => {
  if (!state.dragging) {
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
  draw();
});
canvas.addEventListener("pointerup", (event) => {
  state.dragging = false;
  canvas.releasePointerCapture(event.pointerId);
});
canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  const factor = event.deltaY < 0 ? 1.08 : 0.92;
  state.zoom = Math.max(0.08, Math.min(20, state.zoom * factor));
  draw();
}, { passive: false });
canvas.addEventListener("dblclick", resetView);
window.addEventListener("resize", resize);

resize();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
