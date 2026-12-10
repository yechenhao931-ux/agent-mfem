"""Compile + run probe for the DSL pipeline (the FSM's COMPILE/RUN states).

Deterministic, no LLM. Renders are turned into a binary and executed; the
generated C++ prints a machine-readable diagnostics block (===DIAG_BEGIN===
... ===DIAG_END===) which we parse back out. Everything funnels into one
structured `RunReport` so the DIAGNOSE state can route on it:

    phase="compile"  compile failed         -> stderr has line numbers (field_map)
    phase="run"      ran but crashed/hung   -> returncode / timed_out / stderr
    phase="done"     ran, DIAG parsed       -> diag dict (PHYS_CHECK consumes it)

MFEM lives at $MFEM_DIR, or is probed from the layouts this repo is used in
(see `mfem_dir`), out-of-source build in `build/`; the verified compile line is
`c++ -std=c++11 -O3 -DNDEBUG -I build -I . src.cpp build/libmfem.a -o out`
(build include first, for mfem.hpp).
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from agent_mfem.dsl import HeatDSL, build_mesh, render

log = logging.getLogger(__name__)

_DIAG_RE = re.compile(r"===DIAG_BEGIN===\s*(\{.*?\})\s*===DIAG_END===", re.S)

# Probed in order when $MFEM_DIR is unset: the personal-machine convention first
# (kept as the historical default), then a checkout sitting next to this repo.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_MFEM_CANDIDATES = (Path.home() / "Desktop" / "mfem-4.8", _REPO_ROOT.parent / "mfem-4.8")
_METAL_UMA_MFEM = _REPO_ROOT.parent / "mfem-4.8-metal-uma-opt"
_METAL_UMA_RECOMPUTE = _REPO_ROOT.parent / "mfem-uma-recompute-metal"


def is_built(root: Path) -> bool:
    """Whether an MFEM root actually holds the static library we link against."""
    return (Path(root) / "build" / "libmfem.a").exists()


def mfem_dir() -> Path:
    """MFEM root: $MFEM_DIR when set, else the first probed candidate that is built.

    Every entry point (flow demo, benchmarks, tests) resolves MFEM here, so a
    misconfigured environment cannot show up as a `compile_error` in one script
    and work fine in another. When nothing is built we still return a path — the
    compile then fails naming it, which is the useful diagnostic. Ask `is_built`
    when you need to know up front whether RUN is available at all.
    """
    configured = os.environ.get("MFEM_DIR")
    if configured:
        return Path(configured)
    return next((c for c in _MFEM_CANDIDATES if is_built(c)), _MFEM_CANDIDATES[0])


@dataclass
class RunReport:
    """Outcome of compiling and running one rendered DSL."""

    ok: bool  # compiled AND ran to completion AND emitted a parseable DIAG
    phase: str  # "compile" | "run" | "done" — where it stopped
    compile_ok: bool
    compile_log: str  # compiler stderr (line numbers → field_map)
    returncode: int | None  # process exit code (None if it timed out / never ran)
    timed_out: bool
    stdout: str
    stderr: str  # runtime stderr (e.g. MFEM_ABORT message)
    diag: dict | None  # parsed DIAG-JSON, or None
    field_map: dict | None = None  # exact generated source, including optional diagnostics
    compile_seconds: float | None = None
    execute_seconds: float | None = None


def parse_diag(stdout: str) -> dict | None:
    """Extract and json.loads the DIAG block from a run's stdout."""
    m = _DIAG_RE.search(stdout)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def _needs_metal_uma_link(cpp: Path) -> bool:
    try:
        head = cpp.read_text(encoding="utf-8", errors="ignore")[:2048]
    except OSError:
        return False
    return "uma_fused_operator" in head


def compile_cpp(cpp: Path, *, mfem: Path | None = None,
                use_metal_build: bool = False) -> tuple[bool, str, Path | None]:
    """Compile against MFEM. use_metal_build links CPU baselines to the same MFEM
    build and scalar precision as the fused operator without selecting a GPU device.
    """
    cpp = Path(cpp)
    binary = cpp.with_suffix("")
    uses_fused_operator = _needs_metal_uma_link(cpp)
    if uses_fused_operator or use_metal_build:
        m_uma = Path(os.environ.get("MFEM_METAL_UMA_DIR", str(_METAL_UMA_MFEM)))
        recomp = Path(os.environ.get("MFEM_UMA_RECOMPUTE_DIR", str(_METAL_UMA_RECOMPUTE)))
        cmd = [
            "c++", "-std=c++17", "-O3", "-DNDEBUG",
            "-I", str(recomp / "src"),
            "-I", str(m_uma / "build-metal-uma" / "config"),
            "-I", str(m_uma / "build-metal-uma"),
            "-I", str(m_uma),
            str(cpp),
            *([str(recomp / "build" / "uma_fused_operator.o"),
               str(recomp / "build" / "uma_fused_operator34.o")] if uses_fused_operator else []),
            str(m_uma / "build-metal-uma" / "libmfem.a"),
            "-framework", "Metal", "-framework", "Foundation",
            "-o", str(binary),
        ]
    else:
        m = mfem or mfem_dir()
        cmd = [
            "c++", "-std=c++11", "-O3", "-DNDEBUG",
            "-I", str(m / "build"), "-I", str(m),
            str(cpp), str(m / "build" / "libmfem.a"),
            "-o", str(binary),
        ]
    log.info("compiling %s", cpp.name)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    ok = proc.returncode == 0 and binary.exists()
    if not ok:
        log.warning("compile failed for %s", cpp.name)
    return ok, proc.stderr, (binary if ok else None)


def run_binary(binary: Path, *, cwd: Path | None = None, timeout: float = 1200) -> dict:
    """Execute a binary with a timeout; capture stdout/stderr/exit. cwd defaults
    to the binary's dir (the generated C++ loads its .msh by relative path)."""
    binary = Path(binary).resolve()  # absolute: cwd may differ from the binary's dir
    cwd = Path(cwd) if cwd else binary.parent
    log.info("running %s (timeout=%ss)", binary.name, timeout)
    try:
        proc = subprocess.run(
            [str(binary)], cwd=str(cwd), capture_output=True, text=True, timeout=timeout
        )
        return {
            "returncode": proc.returncode,
            "timed_out": False,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except subprocess.TimeoutExpired as e:
        log.warning("run timed out after %ss: %s", timeout, binary.name)

        def _txt(x: object) -> str:
            return x.decode("utf-8", "replace") if isinstance(x, bytes) else (x or "")

        return {
            "returncode": None,
            "timed_out": True,
            "stdout": _txt(e.stdout),
            "stderr": _txt(e.stderr),
        }


def compile_and_run(
    cpp: Path, *, mfem: Path | None = None, cwd: Path | None = None, timeout: float = 1200
) -> RunReport:
    """Compile then run a rendered .cpp into a single structured RunReport."""
    started = time.monotonic()
    ok_c, clog, binary = compile_cpp(cpp, mfem=mfem)
    compile_seconds = time.monotonic() - started
    if not ok_c:
        return RunReport(False, "compile", False, clog, None, False, "", "", None,
                         compile_seconds=compile_seconds)

    started = time.monotonic()
    r = run_binary(binary, cwd=cwd or Path(cpp).parent, timeout=timeout)
    execute_seconds = time.monotonic() - started
    diag = parse_diag(r["stdout"])
    done = r["returncode"] == 0 and not r["timed_out"] and diag is not None
    if diag and diag.get("zz_budget_exceeded"):
        done = False  # Clean process exit is not a completed heat solve.
    return RunReport(
        ok=done,
        phase="done" if done else "run",
        compile_ok=True,
        compile_log=clog,
        returncode=r["returncode"],
        timed_out=r["timed_out"],
        stdout=r["stdout"],
        stderr=r["stderr"],
        diag=diag,
        compile_seconds=compile_seconds,
        execute_seconds=execute_seconds,
    )


def probe_dsl(
    dsl: HeatDSL,
    workdir: str | Path,
    *,
    name: str = "probe",
    timeout: float = 1200,
    mfem: Path | None = None,
    dump_solution: bool = False,
    estimate_error: bool = False,
    max_dofs: int | None = None,
    temporal_trace: bool = False,
) -> RunReport:
    """RENDER + MESH + COMPILE + RUN a DSL end to end — the flow's runner node.

    Writes <name>.cpp (and, for the gmsh backend, the .geo/.msh) into workdir,
    then compiles and runs there. `dump_solution` additionally asks the generated
    program for a lossless `.mesh`/`.gf` pair (verification harnesses only).
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    cpp = workdir / f"{name}.cpp"
    rendered = render(dsl, dump_solution=dump_solution,
                      estimate_error=estimate_error, max_dofs=max_dofs, temporal_trace=temporal_trace)
    cpp.write_text(rendered.code)
    if dsl.domain.mesh.backend == "gmsh":
        build_mesh(dsl, workdir)
    report = compile_and_run(cpp, mfem=mfem, cwd=workdir, timeout=timeout)
    report.field_map = rendered.field_map
    return report
