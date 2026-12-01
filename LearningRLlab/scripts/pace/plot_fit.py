"""Plot a PACE fit: real vs the fitted model on every chirp, plus the residual. Host-runnable::

python plot_fit.py logs/pace/rpo_thigh_bench/<run>   # writes <run>/fit.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

parser = argparse.ArgumentParser(description="Plot a PACE fit run directory")
parser.add_argument("run_dir", type=Path)
parser.add_argument("--joint", type=int, default=0, help="joint index to plot")


def main() -> int:
    args = parser.parse_args()
    trajs = torch.load(args.run_dir / "trajectories.pt", map_location="cpu")
    result = torch.load(args.run_dir / "result.pt", map_location="cpu")
    j, name = args.joint, result["joint_order"][args.joint]
    fig, axes = plt.subplots(2 * len(trajs), 1, figsize=(13, 4.5 * len(trajs)), squeeze=False)
    for k, tr in enumerate(trajs):
        ax, res = axes[2 * k, 0], axes[2 * k + 1, 0]
        t = tr["time"][: tr["sim"].shape[0]]
        ax.plot(t, tr["target"][: len(t), j], lw=0.6, color="0.6", label="commanded")
        ax.plot(t, tr["real"][: len(t), j], lw=0.8, label="real (measured)")
        ax.plot(t, tr["sim"][:, j], lw=0.8, ls="--", label="sim (fitted model)")
        rms = (result.get("rms") or {}).get(tr["name"], float("nan"))
        ax.set(title=f"{tr['name']} ({tr['role']}) {name}: rms {rms:.4f} rad", ylabel="position [rad]")
        ax.legend(loc="upper right")
        res.plot(t, tr["sim"][:, j] - tr["real"][: len(t), j], lw=0.6)
        res.set(xlabel="time [s]", ylabel="sim - real [rad]")
    fig.tight_layout()
    fig.savefig(args.run_dir / "fit.png", dpi=110)
    print(f"[plot] {args.run_dir / 'fit.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
