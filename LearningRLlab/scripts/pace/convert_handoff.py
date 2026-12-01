"""Convert bench-recorder run folders (the 2026-12-01 handoff format) into PACE chirp ``.pt`` files.

Needs only numpy + torch, so it runs on the host too::

    python convert_handoff.py <handoff>/runs/hardware-* --out-dir logs/pace/data

Each run folder holds ``commands.csv`` (host send times + ``q_des_rad``), ``feedback.csv`` (host
receive times + ``q_rad``), ``metadata.json`` (``encoder_zero_rad``) and ``fit_manifest.json``
(role). The recorder's own ``chirp_data.pt`` is at 100 Hz and names the robot joint, so it is
rebuilt here from the raw CSVs on the fit's grid: commands zero-order hold (the motor holds the
last target), encoder linear interpolation. Output: ``<out-dir>/<trial>.pt`` + ``<trial>.png``.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

parser = argparse.ArgumentParser(description="Bench recorder run folders -> PACE chirp .pt")
parser.add_argument("runs", type=Path, nargs="+", help="run folders (hardware-<date>-<time>-<trial>-<id>)")
parser.add_argument("--joint", default="thigh_bench_joint", help="sim joint name")
parser.add_argument("--dt", type=float, default=0.005, help="fit physics dt [s]; must equal the bench task's")
parser.add_argument("--out-dir", type=Path, default=Path("logs") / "pace" / "data")


def _columns(path: Path, *names: str) -> list[np.ndarray]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [np.array([float(r[n]) for r in rows]) for n in names]


def _trial(run: Path) -> str:
    # hardware-20261201-142928-train_a-1-252000 -> train_a-1
    m = re.match(r"hardware-\d+-\d+-(.+)-\d+$", run.name)
    return m.group(1) if m else run.name


def convert(run: Path, joint: str, dt: float, out_dir: Path) -> Path:
    meta = json.loads((run / "metadata.json").read_text())
    role = json.loads((run / "fit_manifest.json").read_text()).get("dataset_role", meta.get("role"))
    zero = float(meta["encoder_zero_rad"])
    t_cmd, q_des = _columns(run / "commands.csv", "send_end_t_s", "q_des_rad")
    t_fb, q = _columns(run / "feedback.csv", "received_t_s", "q_rad")
    order = np.argsort(t_fb, kind="stable")
    t_fb, q = t_fb[order], q[order]
    t_fb, first = np.unique(t_fb, return_index=True)
    q = q[first]

    t0, t1 = max(t_cmd[0], t_fb[0]), min(t_cmd[-1], t_fb[-1])
    grid = np.arange(0.0, t1 - t0, dt) + t0
    hold = np.clip(np.searchsorted(t_cmd, grid, side="right") - 1, 0, None)
    cmd = q_des[hold] - zero
    pos = np.interp(grid, t_fb, q) - zero
    gap = np.diff(t_fb).max()
    if gap > 0.05:
        print(f"[convert] WARNING {run.name}: {gap * 1e3:.0f} ms feedback gap; interpolation spans it")

    name = _trial(run)
    out = out_dir / f"{name}.pt"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "time": torch.tensor(grid - t0, dtype=torch.float64),
            "dof_pos": torch.tensor(pos[:, None], dtype=torch.float32),
            "des_dof_pos": torch.tensor(cmd[:, None], dtype=torch.float32),
            "joint_order": [joint],
            "role": role,
            "source": str(run),
        },
        out,
    )
    rms = float(np.sqrt(np.mean((pos - cmd) ** 2)))
    print(f"[convert] {name:16s} {role:10s} {len(grid)} steps ({grid[-1] - t0:.1f} s), tracking rms {rms:.4f} rad")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return out
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(grid - t0, cmd, lw=0.8, label="commanded")
    ax.plot(grid - t0, pos, lw=0.8, label="measured")
    ax.set(title=f"{name} ({role})", xlabel="time [s]", ylabel="position [rad]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=120)
    plt.close(fig)
    return out


def main() -> int:
    args = parser.parse_args()
    for run in args.runs:
        convert(run, args.joint, args.dt, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
