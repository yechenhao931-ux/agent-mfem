"""Export small, traceable README figures from existing local experiment records.

Run with Python + numpy + matplotlib. This does not run an LLM or a solver.
The ignored workspace/out inputs must already exist on the original machine.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = {
    "case1": "20260826_152349",
    "case2": "20260824_130307",
    "case3": "20260824_185334",
    "case4": "20260826_152435",
    "case5": "20260826_153135",
    "case7": "20260903_013105",
    "case8": "20260907_181454",
    "case9": "20260909_120125",
    "case100": "20260909_171302",
}


def export_results():
    batches = []
    for case, session in SESSIONS.items():
        path = ROOT / "workspace" / f"repeat_{case}" / session / "summary.json"
        raw = path.read_bytes()
        rows = json.loads(raw)
        runs = [{"run": i, **{k: row.get(k) for k in (
            "status", "attempts", "parse_rounds", "seconds", "score",
        )}} for i, row in enumerate(rows, 1)]
        batches.append({
            "case": case, "session": session, "source": str(path.relative_to(ROOT)),
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "model": None, "temperature": None, "acceptance_threshold": None,
            "runs": runs,
        })
    data = {
        "description": "Historical snapshots, not a controlled comparison or a Context evaluation.",
        "selection": "Latest local batch with at least five trials per listed case as of 2026-09-11; case6 has no such batch.",
        "limitations": [
            "Model, temperature, original threshold and API token usage are absent from these summaries.",
            "No pooled success rate: case9 and case100 are equivalent physical problems.",
            "Case8 uses only the through-hole batch, not the earlier closed-cavity results.",
            "Very small errors can reflect exactly representable fields or matching discretizations.",
        ],
        "batches": batches,
    }
    output = ROOT / "docs" / "results"
    output.mkdir(parents=True, exist_ok=True)
    (output / "historical_runs.json").write_text(json.dumps(data, indent=2) + "\n")

    path = ROOT / "out" / "case9" / "verification.json"
    verification = json.loads(path.read_text())
    verification["reference"] = "case/case9/ref.gf"
    verification["source"] = str(path.relative_to(ROOT))
    verification["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / "case9_verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    return data, verification


def plot_results(data, verification):
    assets = ROOT / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#334155", "text.color": "#10243a",
                         "xtick.color": "#475569", "ytick.color": "#475569"})
    batches = data["batches"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6.4), gridspec_kw={"width_ratios": [1.7, 1]})
    fig.suptitle("Agent-MFEM | historical benchmark snapshots", x=.065, ha="left", fontsize=20, fontweight="bold")
    for i, batch in enumerate(batches):
        errors = [r["score"]["rel_max"] * 100 for r in batch["runs"] if r["score"]]
        seconds = statistics.median(r["seconds"] for r in batch["runs"])
        left.plot([min(errors), max(errors)], [i, i], color="#0d9488", linewidth=3)
        left.scatter([statistics.median(errors)], [i], color="#0d9488", s=52, zorder=3)
        left.annotate(f"{max(errors):.3g}%", (max(errors), i), xytext=(9, 0),
                      textcoords="offset points", va="center", fontsize=9)
        right.barh(i, seconds, height=.55, color="#2563eb", alpha=.88)
        right.text(seconds + .7, i, f"{seconds:.1f}s", va="center", fontsize=9)
    left.set_xscale("log")
    left.set_xlim(1e-8, 100)
    left.set_xlabel("Max pointwise error / reference sampled range (%) · log scale")
    left.set_title("Dot: median | line: min–max | label: worst trial", fontsize=10, loc="left", pad=15)
    right.set_xlabel("Median elapsed time (s)")
    right.set_title("Five trials per displayed batch", fontsize=10, loc="left", pad=15)
    right.set_xlim(0, 50)
    for ax in (left, right):
        ax.set_yticks(range(len(batches)), [b["case"] for b in batches])
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e8f0")
    fig.text(.065, .035, "Exploratory records; model/temperature not captured. Tiny errors are not evidence of general accuracy.\n"
             "case9 and case100 describe the same physics. No Context or free-agent comparison is claimed.",
             fontsize=9, color="#64748b")
    fig.subplots_adjust(left=.065, right=.97, top=.84, bottom=.20, wspace=.36)
    fig.savefig(assets / "benchmark-overview.png", dpi=180, facecolor="white")
    plt.close(fig)

    labels = ["Space refinement", "Time refinement", "Space + time", "DSL vs refined ref."]
    keys = ["space", "time", "space_time", "dsl"]
    records = [verification["refinement"][k] for k in keys[:3]] + [verification["dsl_vs_refined_reference"]]
    values = [r["max"] / r["span"] * 100 for r in records]
    budgets = [verification["budgets"][k] * 100 for k in keys]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(10, 4.7))
    ax.bar(x, budgets, color="#e2e8f0", width=.56, label="Engineering regression budget")
    bars = ax.bar(x, values, color="#0d9488", width=.34, label="Observed normalized Max error")
    ax.bar_label(bars, labels=[f"{v:.3f}%" for v in values], padding=5, fontsize=11)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 3.7)
    ax.set_ylabel("Max error / reference sampled range (%)")
    ax.set_title("Case 9 | independent reference verification at t = 200 s", loc="left", pad=18, fontsize=16, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8f0")
    fig.text(.09, .035, "P2 reference, dt=0.5s; P1 candidate, dt=1s. These budgets are not calibrated NL acceptance thresholds.",
             fontsize=9, color="#64748b")
    fig.subplots_adjust(left=.09, right=.98, top=.84, bottom=.17)
    fig.savefig(assets / "case9-verification.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot_results(*export_results())
    print("Exported README figures and sanitized numerical records to docs/.")
