#!/usr/bin/env python3
"""Read and display MFEM ParaViewDataCollection results.

The viewer understands the directory layout produced by MFEM's
ParaViewDataCollection:

    case/case.pvd
    case/Cycle000000/data.pvtu
    case/Cycle000000/proc000000.vtu

It supports steady cases (one frame) and transient cases (many frames), and it
can visualize 2D or 3D thermal fields. If PyVista is installed, it is used for
rich VTK rendering and binary files. Otherwise, an ASCII XML VTK reader plus
matplotlib fallback is used.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


VTK_XML_EXTENSIONS = {".pvd", ".pvtu", ".vtu", ".vti", ".vtp", ".vts", ".vtr"}
VTK_DATA_EXTENSIONS = {".pvtu", ".vtu", ".vtk", ".vti", ".vtp", ".vts", ".vtr"}
DEFAULT_FIELD_CANDIDATES = (
    "temperature_C",
    "temperature_K",
    "temperature",
    "Temperature",
    "temp",
    "T",
)


class ViewerError(RuntimeError):
    """Base class for user-facing viewer errors."""


class UnsupportedFormatError(ViewerError):
    """Raised when the lightweight reader cannot parse a VTK feature."""


@dataclass(frozen=True)
class FrameRef:
    """A single file-backed time frame in a ParaView result."""

    index: int
    path: Path
    time: float | None = None
    cycle: int | None = None


@dataclass
class Cells:
    """VTK cell arrays from an UnstructuredGrid piece."""

    connectivity: np.ndarray
    offsets: np.ndarray
    types: np.ndarray

    @property
    def n_cells(self) -> int:
        return int(len(self.types))


@dataclass
class MeshFrame:
    """Parsed mesh and fields for one time frame."""

    ref: FrameRef
    points: np.ndarray
    cells: Cells
    point_data: dict[str, np.ndarray]
    cell_data: dict[str, np.ndarray]

    @property
    def bounds(self) -> tuple[float, float, float, float, float, float]:
        mins = self.points.min(axis=0)
        maxs = self.points.max(axis=0)
        return (
            float(mins[0]),
            float(maxs[0]),
            float(mins[1]),
            float(maxs[1]),
            float(mins[2]),
            float(maxs[2]),
        )

    @property
    def dimension(self) -> int:
        return infer_dimension(self.points)

    @property
    def field_names(self) -> list[str]:
        names = set(self.point_data) | set(self.cell_data)
        return sorted(names)


def discover_frames(input_path: str | Path) -> list[FrameRef]:
    """Discover steady or transient frames from a file or directory."""

    path = Path(input_path).expanduser().resolve()
    if not path.exists():
        raise ViewerError(f"Input does not exist: {path}")

    if path.is_file():
        if path.suffix.lower() == ".pvd":
            return parse_pvd(path)
        if path.suffix.lower() in VTK_DATA_EXTENSIONS:
            return [FrameRef(index=0, path=path, cycle=infer_cycle(path))]
        raise ViewerError(f"Unsupported input file extension: {path.suffix}")

    pvd_files = sorted(path.glob("*.pvd"))
    if pvd_files:
        return parse_pvd(pvd_files[0])

    cycle_frames = _discover_cycle_frames(path)
    if cycle_frames:
        return cycle_frames

    data_files = sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in VTK_DATA_EXTENSIONS
    )
    if not data_files:
        raise ViewerError(
            "No ParaView files found. Expected a .pvd file or .pvtu/.vtu files "
            f"under {path}"
        )
    return [
        FrameRef(index=i, path=p.resolve(), cycle=infer_cycle(p))
        for i, p in enumerate(data_files)
    ]


def parse_pvd(pvd_path: Path) -> list[FrameRef]:
    """Parse a ParaView .pvd collection file into frame references."""

    try:
        root = ET.parse(pvd_path).getroot()
    except ET.ParseError as exc:
        raise ViewerError(f"Cannot parse PVD file {pvd_path}: {exc}") from exc

    frames: list[FrameRef] = []
    for dataset in root.findall(".//DataSet"):
        rel_file = dataset.get("file")
        if not rel_file:
            continue
        frame_path = (pvd_path.parent / rel_file).resolve()
        timestep = _parse_optional_float(dataset.get("timestep"))
        cycle = _parse_optional_int(dataset.get("cycle"))
        if cycle is None:
            cycle = infer_cycle(frame_path)
        frames.append(
            FrameRef(index=len(frames), path=frame_path, time=timestep, cycle=cycle)
        )

    if not frames:
        raise ViewerError(f"No DataSet entries found in PVD file: {pvd_path}")
    return frames


def read_frame(ref: FrameRef) -> MeshFrame:
    """Read one frame using the lightweight ASCII XML VTK reader."""

    suffix = ref.path.suffix.lower()
    if suffix == ".pvtu":
        return _read_pvtu(ref)
    if suffix == ".vtu":
        return _read_vtu(ref)
    raise UnsupportedFormatError(
        f"The lightweight reader supports .pvtu/.vtu only, got {ref.path.name}. "
        "Install PyVista for this VTK format."
    )


def infer_dimension(points: np.ndarray) -> int:
    if points.size == 0:
        return 0
    ranges = np.ptp(points[:, :3], axis=0)
    scale = max(float(np.max(np.abs(points[:, :3]))), float(np.max(ranges)), 1.0)
    active = ranges > scale * 1e-10
    return max(int(np.count_nonzero(active)), 1)


def choose_field(frame: MeshFrame, requested: str | None = None) -> str:
    """Choose a scalar field, preferring MFEM thermal field names."""

    if requested:
        if requested in frame.point_data or requested in frame.cell_data:
            return requested
        raise ViewerError(
            f"Field '{requested}' was not found. Available fields: "
            f"{', '.join(frame.field_names) or '(none)'}"
        )

    for name in DEFAULT_FIELD_CANDIDATES:
        if name in frame.point_data or name in frame.cell_data:
            return name

    scalar_names: list[str] = []
    for name, arr in {**frame.point_data, **frame.cell_data}.items():
        if _is_scalar_like(arr):
            scalar_names.append(name)
    if scalar_names:
        return sorted(scalar_names)[0]

    if frame.field_names:
        return frame.field_names[0]
    raise ViewerError("No point or cell data fields were found in the VTK frame.")


def scalar_values(frame: MeshFrame, field_name: str) -> tuple[np.ndarray, str]:
    """Return a scalar array and its association: 'point' or 'cell'."""

    if field_name in frame.point_data:
        arr = frame.point_data[field_name]
        return _as_scalar(arr), "point"
    if field_name in frame.cell_data:
        arr = frame.cell_data[field_name]
        return _as_scalar(arr), "cell"
    raise ViewerError(f"Field not found: {field_name}")


def frame_summary(frame: MeshFrame, field_name: str) -> dict[str, object]:
    scalars, association = scalar_values(frame, field_name)
    finite = scalars[np.isfinite(scalars)]
    scalar_min = float(finite.min()) if finite.size else None
    scalar_max = float(finite.max()) if finite.size else None
    return {
        "frame_index": frame.ref.index,
        "time": frame.ref.time,
        "cycle": frame.ref.cycle,
        "path": str(frame.ref.path),
        "dimension": frame.dimension,
        "n_points": int(frame.points.shape[0]),
        "n_cells": frame.cells.n_cells,
        "fields": frame.field_names,
        "selected_field": field_name,
        "field_association": association,
        "field_min": scalar_min,
        "field_max": scalar_max,
        "bounds": frame.bounds,
    }


def print_summary(frames: Sequence[FrameRef], first_frame: MeshFrame, field_name: str) -> None:
    print_summary_data(frames, frame_summary(first_frame, field_name))


def print_summary_data(frames: Sequence[FrameRef], summary: dict[str, object]) -> None:
    mode = "transient" if len(frames) > 1 else "steady"
    print(f"Result type : {mode}")
    print(f"Frames      : {len(frames)}")
    print(f"Dimension   : {summary['dimension']}D")
    print(f"Field       : {summary['selected_field']} ({summary['field_association']} data)")
    print(f"Range       : {summary['field_min']} .. {summary['field_max']}")
    fields = summary.get("fields") or []
    print(f"Fields      : {', '.join(str(field) for field in fields) or '(none)'}")
    print("Frame list  :")
    for ref in frames:
        time_text = "" if ref.time is None else f"t={ref.time:g}"
        cycle_text = "" if ref.cycle is None else f"cycle={ref.cycle}"
        parts = ", ".join(p for p in (time_text, cycle_text) if p)
        print(f"  [{ref.index:04d}] {parts:<24} {ref.path}")


def select_frame_ref(frames: Sequence[FrameRef], time_index: int, time_value: float | None) -> FrameRef:
    if not frames:
        raise ViewerError("No frames are available.")
    if time_value is not None:
        timed = [ref for ref in frames if ref.time is not None]
        if not timed:
            raise ViewerError("--time was requested, but the result has no timestep metadata.")
        return min(timed, key=lambda ref: abs(float(ref.time) - time_value))

    idx = time_index
    if idx < 0:
        idx = len(frames) + idx
    if idx < 0 or idx >= len(frames):
        raise ViewerError(f"--time-index {time_index} is outside 0..{len(frames) - 1}")
    return frames[idx]


def render_with_pyvista(
    frames: Sequence[FrameRef],
    selected_ref: FrameRef,
    field_name: str | None,
    *,
    cmap: str,
    show_edges: bool,
    save_path: Path | None,
    animate: bool,
    interval_ms: int,
    no_show: bool,
) -> None:
    try:
        import pyvista as pv
    except Exception as exc:  # pragma: no cover - depends on optional dependency.
        raise UnsupportedFormatError(
            "PyVista backend requested but pyvista is not installed. "
            "Run: pip install -r display/requirements.txt"
        ) from exc

    off_screen = bool(save_path and (no_show or animate))
    plotter = pv.Plotter(off_screen=off_screen)
    plotter.add_axes()

    if animate and len(frames) > 1:
        _render_pyvista_animation(
            pv,
            plotter,
            frames,
            field_name,
            cmap=cmap,
            show_edges=show_edges,
            save_path=save_path,
            interval_ms=interval_ms,
            no_show=no_show,
        )
        return

    mesh = pv.read(str(selected_ref.path))
    field = _choose_pyvista_field(mesh, field_name)
    title = _frame_title(selected_ref, field)
    plotter.add_mesh(mesh, scalars=field, cmap=cmap, show_edges=show_edges)
    plotter.add_text(title, font_size=10)

    if save_path and save_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        plotter.show(screenshot=str(save_path), auto_close=not no_show)
    elif save_path and save_path.suffix.lower() == ".html":
        plotter.export_html(str(save_path))
        if not no_show:
            plotter.show()
    elif save_path:
        raise ViewerError("PyVista static save supports image files or .html.")
    elif not no_show:
        plotter.show()


def pyvista_frame_summary(ref: FrameRef, requested_field: str | None = None) -> dict[str, object]:
    try:
        import pyvista as pv
    except Exception as exc:  # pragma: no cover - depends on optional dependency.
        raise UnsupportedFormatError(
            "PyVista is not installed. Run: pip install -r display/requirements.txt"
        ) from exc

    mesh = pv.read(str(ref.path))
    field = _choose_pyvista_field(mesh, requested_field)
    point_names = list(mesh.point_data.keys())
    cell_names = list(mesh.cell_data.keys())
    fields = sorted(set(point_names) | set(cell_names))

    association = None
    scalar_min = None
    scalar_max = None
    if field:
        if field in mesh.point_data:
            values = _as_scalar(np.asarray(mesh.point_data[field]))
            association = "point"
        elif field in mesh.cell_data:
            values = _as_scalar(np.asarray(mesh.cell_data[field]))
            association = "cell"
        else:
            values = np.asarray([])
        finite = values[np.isfinite(values)]
        scalar_min = float(finite.min()) if finite.size else None
        scalar_max = float(finite.max()) if finite.size else None

    points = np.asarray(mesh.points)
    return {
        "frame_index": ref.index,
        "time": ref.time,
        "cycle": ref.cycle,
        "path": str(ref.path),
        "dimension": infer_dimension(points) if points.size else 0,
        "n_points": int(mesh.n_points),
        "n_cells": int(mesh.n_cells),
        "fields": fields,
        "selected_field": field,
        "field_association": association,
        "field_min": scalar_min,
        "field_max": scalar_max,
        "bounds": tuple(float(v) for v in mesh.bounds),
    }


def render_with_matplotlib(
    frames: Sequence[FrameRef],
    selected_ref: FrameRef,
    field_name: str | None,
    *,
    cmap: str,
    show_edges: bool,
    point_size: float,
    surface_alpha: float,
    save_path: Path | None,
    animate: bool,
    interval_ms: int,
    no_show: bool,
) -> None:
    if save_path or no_show:
        import matplotlib

        matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    selected = read_frame(selected_ref)
    field = choose_field(selected, field_name)

    if animate and len(frames) > 1:
        fig = plt.figure(figsize=(8, 6))

        def draw(i: int) -> None:
            fig.clear()
            frame = read_frame(frames[i])
            _draw_matplotlib_frame(
                fig,
                frame,
                field,
                cmap=cmap,
                show_edges=show_edges,
                point_size=point_size,
                surface_alpha=surface_alpha,
            )

        anim = FuncAnimation(fig, draw, frames=len(frames), interval=interval_ms, repeat=True)
        if save_path:
            _save_matplotlib_animation(anim, save_path, interval_ms)
        if not no_show:
            plt.show()
        plt.close(fig)
        return

    fig = plt.figure(figsize=(8, 6))
    _draw_matplotlib_frame(
        fig,
        selected,
        field,
        cmap=cmap,
        show_edges=show_edges,
        point_size=point_size,
        surface_alpha=surface_alpha,
    )
    if save_path:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if not no_show:
        plt.show()
    plt.close(fig)


def _render_pyvista_animation(
    pv_module: object,
    plotter: object,
    frames: Sequence[FrameRef],
    field_name: str | None,
    *,
    cmap: str,
    show_edges: bool,
    save_path: Path | None,
    interval_ms: int,
    no_show: bool,
) -> None:
    suffix = save_path.suffix.lower() if save_path else ""
    if save_path:
        if suffix == ".gif":
            plotter.open_gif(str(save_path), fps=max(1, round(1000 / max(interval_ms, 1))))
        elif suffix in {".mp4", ".avi"}:
            plotter.open_movie(str(save_path), framerate=max(1, round(1000 / max(interval_ms, 1))))
        else:
            raise ViewerError("Animated PyVista save supports .gif, .mp4, or .avi.")

    for ref in frames:
        mesh = pv_module.read(str(ref.path))
        field = _choose_pyvista_field(mesh, field_name)
        plotter.clear()
        plotter.add_axes()
        plotter.add_mesh(mesh, scalars=field, cmap=cmap, show_edges=show_edges)
        plotter.add_text(_frame_title(ref, field), font_size=10)
        if save_path:
            plotter.write_frame()

    if save_path:
        plotter.close()
    elif not no_show:
        mesh = pv_module.read(str(frames[-1].path))
        field = _choose_pyvista_field(mesh, field_name)
        plotter.clear()
        plotter.add_mesh(mesh, scalars=field, cmap=cmap, show_edges=show_edges)
        plotter.add_text(_frame_title(frames[-1], field), font_size=10)
        plotter.show()


def _draw_matplotlib_frame(
    fig: object,
    frame: MeshFrame,
    field_name: str,
    *,
    cmap: str,
    show_edges: bool,
    point_size: float,
    surface_alpha: float,
) -> None:
    scalars, association = scalar_values(frame, field_name)
    if association != "point":
        raise UnsupportedFormatError(
            "The matplotlib fallback can plot point data only. Install PyVista "
            "for cell-data visualization."
        )

    title = _frame_title(frame.ref, field_name)
    if frame.dimension <= 2:
        _draw_2d(fig, frame, scalars, title, cmap=cmap, show_edges=show_edges, point_size=point_size)
    else:
        _draw_3d(
            fig,
            frame,
            scalars,
            title,
            cmap=cmap,
            show_edges=show_edges,
            point_size=point_size,
            surface_alpha=surface_alpha,
        )


def _draw_2d(
    fig: object,
    frame: MeshFrame,
    scalars: np.ndarray,
    title: str,
    *,
    cmap: str,
    show_edges: bool,
    point_size: float,
) -> None:
    import matplotlib.tri as mtri

    ax = fig.add_subplot(111)
    axes = _active_axes(frame.points)
    x = frame.points[:, axes[0]]
    y = frame.points[:, axes[1]]
    triangles = _triangles_for_2d(frame)

    if len(triangles):
        tri = mtri.Triangulation(x, y, triangles)
        artist = ax.tripcolor(tri, scalars, shading="gouraud", cmap=cmap)
        if show_edges:
            ax.triplot(tri, color="black", linewidth=0.25, alpha=0.35)
    else:
        artist = ax.scatter(x, y, c=scalars, s=point_size, cmap=cmap)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("xyz"[axes[0]])
    ax.set_ylabel("xyz"[axes[1]])
    ax.set_title(title)
    fig.colorbar(artist, ax=ax, shrink=0.85)


def _draw_3d(
    fig: object,
    frame: MeshFrame,
    scalars: np.ndarray,
    title: str,
    *,
    cmap: str,
    show_edges: bool,
    point_size: float,
    surface_alpha: float,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    ax = fig.add_subplot(111, projection="3d")
    triangles = _surface_triangles(frame)
    finite = scalars[np.isfinite(scalars)]
    vmin = float(finite.min()) if finite.size else 0.0
    vmax = float(finite.max()) if finite.size else 1.0
    if math.isclose(vmin, vmax):
        vmax = vmin + 1.0
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    cmap_obj = plt.get_cmap(cmap)

    if len(triangles):
        tri_points = frame.points[triangles]
        tri_values = np.nanmean(scalars[triangles], axis=1)
        face_colors = cmap_obj(norm(tri_values))
        collection = Poly3DCollection(
            tri_points,
            facecolors=face_colors,
            linewidths=0.15 if show_edges else 0.0,
            edgecolors="black" if show_edges else "none",
            alpha=surface_alpha,
        )
        ax.add_collection3d(collection)
        mappable = cm.ScalarMappable(norm=norm, cmap=cmap_obj)
        mappable.set_array(scalars)
    else:
        mappable = ax.scatter(
            frame.points[:, 0],
            frame.points[:, 1],
            frame.points[:, 2],
            c=scalars,
            s=point_size,
            cmap=cmap,
        )

    _set_3d_equal_box(ax, frame.points)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(title)
    fig.colorbar(mappable, ax=ax, shrink=0.7)


def _save_matplotlib_animation(anim: object, save_path: Path, interval_ms: int) -> None:
    suffix = save_path.suffix.lower()
    fps = max(1, round(1000 / max(interval_ms, 1)))
    if suffix == ".gif":
        anim.save(save_path, writer="pillow", fps=fps)
    elif suffix in {".mp4", ".m4v"}:
        anim.save(save_path, writer="ffmpeg", fps=fps)
    else:
        raise ViewerError("Matplotlib animation save supports .gif or .mp4.")


def _read_pvtu(ref: FrameRef) -> MeshFrame:
    try:
        root = ET.parse(ref.path).getroot()
    except ET.ParseError as exc:
        raise ViewerError(f"Cannot parse PVTU file {ref.path}: {exc}") from exc

    piece_nodes = root.findall(".//Piece")
    if not piece_nodes:
        raise ViewerError(f"No Piece entries found in PVTU file: {ref.path}")

    pieces: list[MeshFrame] = []
    for piece in piece_nodes:
        source = piece.get("Source")
        if not source:
            continue
        pieces.append(_read_vtu(FrameRef(ref.index, (ref.path.parent / source).resolve(), ref.time, ref.cycle)))
    if not pieces:
        raise ViewerError(f"No readable Piece sources found in PVTU file: {ref.path}")

    return _merge_piece_frames(ref, pieces)


def _read_vtu(ref: FrameRef) -> MeshFrame:
    try:
        root = ET.parse(ref.path).getroot()
    except ET.ParseError as exc:
        raise ViewerError(f"Cannot parse VTU file {ref.path}: {exc}") from exc

    piece = root.find(".//UnstructuredGrid/Piece")
    if piece is None:
        raise UnsupportedFormatError(f"Only UnstructuredGrid VTU files are supported: {ref.path}")

    points_node = piece.find("./Points/DataArray")
    if points_node is None:
        raise ViewerError(f"VTU file has no Points/DataArray: {ref.path}")
    points = _read_data_array(points_node)
    if points.ndim == 1:
        ncomp = int(points_node.get("NumberOfComponents", "3"))
        points = points.reshape((-1, ncomp))
    if points.shape[1] == 2:
        points = np.column_stack([points, np.zeros(points.shape[0])])
    if points.shape[1] != 3:
        raise ViewerError(f"Expected 2D or 3D points in {ref.path}, got shape {points.shape}")

    cells_node = piece.find("./Cells")
    if cells_node is None:
        raise ViewerError(f"VTU file has no Cells section: {ref.path}")
    cells = _read_cells(cells_node)

    point_data = _read_data_section(piece.find("./PointData"))
    cell_data = _read_data_section(piece.find("./CellData"))
    return MeshFrame(ref=ref, points=points, cells=cells, point_data=point_data, cell_data=cell_data)


def _read_cells(cells_node: ET.Element) -> Cells:
    arrays: dict[str, np.ndarray] = {}
    for data_array in cells_node.findall("./DataArray"):
        name = data_array.get("Name")
        if name:
            arrays[name] = _read_data_array(data_array)

    missing = {"connectivity", "offsets", "types"} - set(arrays)
    if missing:
        raise ViewerError(f"VTU Cells section is missing: {', '.join(sorted(missing))}")
    return Cells(
        connectivity=arrays["connectivity"].astype(np.int64, copy=False).ravel(),
        offsets=arrays["offsets"].astype(np.int64, copy=False).ravel(),
        types=arrays["types"].astype(np.uint8, copy=False).ravel(),
    )


def _read_data_section(section: ET.Element | None) -> dict[str, np.ndarray]:
    if section is None:
        return {}
    arrays: dict[str, np.ndarray] = {}
    unnamed = 0
    for data_array in section.findall("./DataArray"):
        name = data_array.get("Name")
        if not name:
            name = f"array_{unnamed}"
            unnamed += 1
        arrays[name] = _read_data_array(data_array)
    return arrays


def _read_data_array(node: ET.Element) -> np.ndarray:
    fmt = (node.get("format") or "ascii").strip().lower()
    if fmt not in {"ascii", ""}:
        raise UnsupportedFormatError(
            "The lightweight reader only supports ASCII XML VTK arrays. "
            "Install PyVista for binary/appended files."
        )

    dtype = _vtk_dtype(node.get("type"))
    text = node.text or ""
    array = np.fromstring(text, sep=" ", dtype=dtype)
    ncomp = int(node.get("NumberOfComponents", "1"))
    if ncomp > 1:
        if array.size % ncomp != 0:
            raise ViewerError("DataArray length is not divisible by NumberOfComponents.")
        array = array.reshape((-1, ncomp))
    return array


def _merge_piece_frames(ref: FrameRef, pieces: Sequence[MeshFrame]) -> MeshFrame:
    points: list[np.ndarray] = []
    connectivity: list[np.ndarray] = []
    offsets: list[np.ndarray] = []
    types: list[np.ndarray] = []
    point_data_parts: dict[str, list[np.ndarray]] = {}
    cell_data_parts: dict[str, list[np.ndarray]] = {}

    point_offset = 0
    conn_offset = 0
    for piece in pieces:
        points.append(piece.points)
        connectivity.append(piece.cells.connectivity + point_offset)
        offsets.append(piece.cells.offsets + conn_offset)
        types.append(piece.cells.types)

        for name, arr in piece.point_data.items():
            point_data_parts.setdefault(name, []).append(arr)
        for name, arr in piece.cell_data.items():
            cell_data_parts.setdefault(name, []).append(arr)

        point_offset += piece.points.shape[0]
        conn_offset += piece.cells.connectivity.shape[0]

    return MeshFrame(
        ref=ref,
        points=np.vstack(points),
        cells=Cells(
            connectivity=np.concatenate(connectivity),
            offsets=np.concatenate(offsets),
            types=np.concatenate(types),
        ),
        point_data={name: np.concatenate(parts) for name, parts in point_data_parts.items()},
        cell_data={name: np.concatenate(parts) for name, parts in cell_data_parts.items()},
    )


def _discover_cycle_frames(directory: Path) -> list[FrameRef]:
    candidates: list[Path] = []
    for cycle_dir in sorted(directory.glob("Cycle*")):
        if not cycle_dir.is_dir():
            continue
        pvtu = cycle_dir / "data.pvtu"
        if pvtu.exists():
            candidates.append(pvtu)
            continue
        vtus = sorted(cycle_dir.glob("*.vtu"))
        if vtus:
            candidates.append(vtus[0])

    if not candidates:
        return []
    candidates.sort(key=lambda p: (infer_cycle(p) if infer_cycle(p) is not None else 10**18, str(p)))
    return [
        FrameRef(index=i, path=p.resolve(), cycle=infer_cycle(p))
        for i, p in enumerate(candidates)
    ]


def _triangles_for_2d(frame: MeshFrame) -> np.ndarray:
    triangles: list[tuple[int, int, int]] = []
    for cell_type, conn in _iter_cells(frame.cells):
        vertices = _linear_vertices(cell_type, conn)
        if cell_type in {5, 22} and len(vertices) >= 3:
            triangles.append((vertices[0], vertices[1], vertices[2]))
        elif cell_type in {9, 23, 8} and len(vertices) >= 4:
            triangles.append((vertices[0], vertices[1], vertices[2]))
            triangles.append((vertices[0], vertices[2], vertices[3]))
        elif cell_type == 7 and len(vertices) >= 3:
            triangles.extend(_fan_triangulate(vertices))
    return np.asarray(triangles, dtype=np.int64)


def _surface_triangles(frame: MeshFrame) -> np.ndarray:
    face_map: dict[tuple[int, ...], tuple[int, list[int]]] = {}
    for cell_type, conn in _iter_cells(frame.cells):
        vertices = _linear_vertices(cell_type, conn)
        for face in _cell_faces(cell_type, vertices):
            key = tuple(sorted(face))
            if key in face_map:
                count, original = face_map[key]
                face_map[key] = (count + 1, original)
            else:
                face_map[key] = (1, face)

    triangles: list[tuple[int, int, int]] = []
    for count, face in face_map.values():
        if count == 1:
            triangles.extend(_fan_triangulate(face))
    return np.asarray(triangles, dtype=np.int64)


def _iter_cells(cells: Cells) -> Iterable[tuple[int, np.ndarray]]:
    start = 0
    for cell_type, end in zip(cells.types, cells.offsets):
        yield int(cell_type), cells.connectivity[start:int(end)]
        start = int(end)


def _linear_vertices(cell_type: int, conn: np.ndarray) -> list[int]:
    linear_count = {
        21: 2,
        22: 3,
        23: 4,
        24: 4,
        25: 8,
        26: 6,
        27: 5,
    }.get(cell_type)
    if linear_count is not None:
        return [int(v) for v in conn[:linear_count]]
    return [int(v) for v in conn]


def _cell_faces(cell_type: int, vertices: Sequence[int]) -> list[list[int]]:
    if cell_type in {5, 22} and len(vertices) >= 3:
        return [list(vertices[:3])]
    if cell_type in {9, 23, 8} and len(vertices) >= 4:
        return [list(vertices[:4])]
    if cell_type == 7 and len(vertices) >= 3:
        return [list(vertices)]
    if cell_type in {10, 24} and len(vertices) >= 4:
        v = vertices
        return [[v[0], v[2], v[1]], [v[0], v[1], v[3]], [v[1], v[2], v[3]], [v[2], v[0], v[3]]]
    if cell_type in {12, 25, 11} and len(vertices) >= 8:
        v = vertices
        return [
            [v[0], v[1], v[2], v[3]],
            [v[4], v[7], v[6], v[5]],
            [v[0], v[4], v[5], v[1]],
            [v[1], v[5], v[6], v[2]],
            [v[2], v[6], v[7], v[3]],
            [v[3], v[7], v[4], v[0]],
        ]
    if cell_type in {13, 26} and len(vertices) >= 6:
        v = vertices
        return [[v[0], v[2], v[1]], [v[3], v[4], v[5]], [v[0], v[1], v[4], v[3]], [v[1], v[2], v[5], v[4]], [v[2], v[0], v[3], v[5]]]
    if cell_type in {14, 27} and len(vertices) >= 5:
        v = vertices
        return [[v[0], v[3], v[2], v[1]], [v[0], v[1], v[4]], [v[1], v[2], v[4]], [v[2], v[3], v[4]], [v[3], v[0], v[4]]]
    return []


def _fan_triangulate(vertices: Sequence[int]) -> list[tuple[int, int, int]]:
    if len(vertices) < 3:
        return []
    return [(int(vertices[0]), int(vertices[i]), int(vertices[i + 1])) for i in range(1, len(vertices) - 1)]


def _active_axes(points: np.ndarray) -> tuple[int, int]:
    ranges = np.ptp(points[:, :3], axis=0)
    order = np.argsort(ranges)[::-1]
    return int(order[0]), int(order[1])


def _set_3d_equal_box(ax: object, points: np.ndarray) -> None:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    centers = (mins + maxs) / 2.0
    radius = float(np.max(maxs - mins)) / 2.0
    if not np.isfinite(radius) or radius <= 0.0:
        radius = 1.0
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)


def _choose_pyvista_field(mesh: object, requested: str | None) -> str | None:
    point_names = list(getattr(mesh, "point_data", {}).keys())
    cell_names = list(getattr(mesh, "cell_data", {}).keys())
    names = point_names + [name for name in cell_names if name not in point_names]
    if requested:
        if requested in names:
            return requested
        raise ViewerError(f"Field '{requested}' was not found. Available fields: {', '.join(names)}")
    for name in DEFAULT_FIELD_CANDIDATES:
        if name in names:
            return name
    return names[0] if names else None


def _frame_title(ref: FrameRef, field_name: str | None) -> str:
    parts = [field_name or "field"]
    if ref.time is not None:
        parts.append(f"t={ref.time:g}")
    if ref.cycle is not None:
        parts.append(f"cycle={ref.cycle}")
    parts.append(f"frame={ref.index}")
    return " | ".join(parts)


def infer_cycle(path: Path) -> int | None:
    for part in reversed(path.parts):
        match = re.search(r"Cycle0*([0-9]+)", part)
        if match:
            return int(match.group(1))
    match = re.search(r"(?:cycle|step|frame)[_-]?0*([0-9]+)", path.stem, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def _parse_optional_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _parse_optional_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _vtk_dtype(type_name: str | None) -> np.dtype:
    mapping = {
        "Float32": np.float32,
        "Float64": np.float64,
        "Int8": np.int8,
        "UInt8": np.uint8,
        "Int16": np.int16,
        "UInt16": np.uint16,
        "Int32": np.int32,
        "UInt32": np.uint32,
        "Int64": np.int64,
        "UInt64": np.uint64,
    }
    return np.dtype(mapping.get(type_name or "Float64", np.float64))


def _is_scalar_like(array: np.ndarray) -> bool:
    return array.ndim == 1 or (array.ndim == 2 and array.shape[1] == 1)


def _as_scalar(array: np.ndarray) -> np.ndarray:
    if array.ndim == 1:
        return array.astype(float, copy=False)
    if array.ndim == 2 and array.shape[1] == 1:
        return array[:, 0].astype(float, copy=False)
    return np.linalg.norm(array.astype(float, copy=False), axis=1)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Display MFEM ParaView thermal simulation results (.pvd/.pvtu/.vtu)."
    )
    parser.add_argument("path", help="ParaView result directory, .pvd file, .pvtu file, or .vtu file.")
    parser.add_argument("--field", default=None, help="Field to show. Defaults to temperature/T if present.")
    parser.add_argument(
        "--backend",
        choices=("auto", "pyvista", "matplotlib"),
        default="auto",
        help="Rendering backend. auto uses PyVista when installed, otherwise matplotlib.",
    )
    parser.add_argument("--list", action="store_true", help="Print frames and fields, then exit.")
    parser.add_argument("--summary-json", action="store_true", help="Print selected-frame metadata as JSON.")
    parser.add_argument("--time-index", type=int, default=-1, help="Frame index to display. Negative indexes work.")
    parser.add_argument("--time", type=float, default=None, help="Display the frame nearest to this simulation time.")
    parser.add_argument("--animate", action="store_true", help="Animate all frames for transient results.")
    parser.add_argument("--interval", type=int, default=200, help="Animation interval in milliseconds.")
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Save screenshot (.png), animation (.gif/.mp4), or standalone viewer (.html).",
    )
    parser.add_argument("--no-show", action="store_true", help="Do not open an interactive window.")
    parser.add_argument("--cmap", default="inferno", help="Matplotlib/PyVista colormap name.")
    parser.add_argument("--show-edges", action="store_true", help="Show mesh edges.")
    parser.add_argument("--point-size", type=float, default=4.0, help="Fallback scatter point size.")
    parser.add_argument("--surface-alpha", type=float, default=1.0, help="3D fallback surface opacity.")
    return parser


def _generate_html_from_cli(path: str, output_path: Path, field: str | None, show_edges: bool) -> Path:
    try:
        from display.paraview_to_html import generate_html
    except ModuleNotFoundError:
        from paraview_to_html import generate_html  # type: ignore[no-redef]

    return generate_html(path, output_path, field=field, show_edges=show_edges)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    try:
        if args.save and args.save.suffix.lower() == ".html":
            html_path = _generate_html_from_cli(args.path, args.save, args.field, args.show_edges)
            print(f"wrote: {html_path}")
            return 0

        frames = discover_frames(args.path)
        selected_ref = select_frame_ref(frames, args.time_index, args.time)

        backend = args.backend
        if backend == "auto":
            try:
                import pyvista  # noqa: F401

                backend = "pyvista"
            except Exception:
                backend = "matplotlib"

        summary_ref = selected_ref if args.summary_json else frames[0]
        summary: dict[str, object] | None = None
        field_name: str | None = args.field
        if args.list or args.summary_json:
            if backend == "pyvista":
                summary = pyvista_frame_summary(summary_ref, args.field)
                field_name = summary.get("selected_field") if isinstance(summary.get("selected_field"), str) else args.field
            else:
                first_frame = read_frame(summary_ref)
                field_name = choose_field(first_frame, args.field)
                summary = frame_summary(first_frame, field_name)

        if args.list:
            assert summary is not None
            print_summary_data(frames, summary)
            return 0

        if args.summary_json:
            assert summary is not None
            print(json.dumps(summary, indent=2))
            if args.no_show and args.save is None:
                return 0

        if backend == "pyvista":
            render_with_pyvista(
                frames,
                selected_ref,
                field_name,
                cmap=args.cmap,
                show_edges=args.show_edges,
                save_path=args.save,
                animate=args.animate,
                interval_ms=args.interval,
                no_show=args.no_show,
            )
        else:
            render_with_matplotlib(
                frames,
                selected_ref,
                field_name,
                cmap=args.cmap,
                show_edges=args.show_edges,
                point_size=args.point_size,
                surface_alpha=args.surface_alpha,
                save_path=args.save,
                animate=args.animate,
                interval_ms=args.interval,
                no_show=args.no_show,
            )
        return 0

    except ViewerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
