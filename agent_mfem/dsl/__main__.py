"""CLI: validate a DSL JSON file and render MFEM C++.

    python -m agent_mfem.dsl input.json [output.cpp]

Writes the .cpp (stdout if no output path) and, next to it,
`<output>.normalized.json` with every default filled in.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from agent_mfem.dsl import SteadyHeatDSL, build_mesh, render


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2

    data = json.loads(Path(argv[0]).read_text())
    dsl = SteadyHeatDSL.from_dict(data)  # raises on invalid input
    result = render(dsl)

    if len(argv) >= 2:
        out = Path(argv[1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result.code)
        out.with_suffix(".normalized.json").write_text(
            json.dumps(dsl.normalized(), indent=2, ensure_ascii=False)
        )
        msg = f"wrote {out} ({len(result.code.splitlines())} lines)"
        if dsl.domain.mesh.backend == "gmsh":
            msh = build_mesh(dsl, out.parent)  # gmsh: .msh next to the .cpp
            msg += f"; meshed {msh.name}"
        print(msg)
    else:
        sys.stdout.write(result.code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
