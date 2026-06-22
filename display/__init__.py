"""Utilities for reading and displaying MFEM ParaView output."""

__all__ = [
    "FrameRef",
    "MeshFrame",
    "discover_frames",
    "read_frame",
]


def __getattr__(name: str):
    if name in __all__:
        from . import mfem_paraview_viewer

        return getattr(mfem_paraview_viewer, name)
    raise AttributeError(f"module 'display' has no attribute {name!r}")
