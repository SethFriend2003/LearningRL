# Adapted from PACE (https://github.com/leggedrobotics/pace-sim2real @ 7ad0f45, scripts/pace/fit.py),
# (c) 2025 ETH Zurich RSL, Apache-2.0.

"""Fit a PACE actuator model to real chirps with CMA-ES.

Each candidate replays every training chirp at once (envs = population x chirps) and scores
the mean squared tracking error over all of them. Run from ``/workspace/isaaclab`` (F3)::

    ./isaaclab.sh -p source/LearningRLlab/scripts/pace/fit.py --data logs/pace/data/train_*.pt \\
        --val_data logs/pace/data/validation-1.pt --viz kit --enable_cameras --headless

Writes ``logs/pace/<experiment>/<timestamp>_<name>/``: ``result.pt`` (named parameters, score,
per-chirp RMS of the fitted mean incl. validation), ``trajectories.pt``, ``config.pt`` and
TensorBoard scalars. Next: ``plot_fit.py``, ``export_fit.py``.
"""

import argparse
import contextlib
import sys
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401

with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

import LearningRLlab.tasks  # noqa: F401  (registers the LearningRL tasks with gymnasium)
from LearningRLlab.sysid.pace.cma_es import PER_JOINT, PaceBounds, PaceCMAES, apply_to_sim, trajectory_cost
from LearningRLlab.sysid.pace.data import load_chirp, stack_chirps

parser = argparse.ArgumentParser(description="PACE CMA-ES actuator fit on a real chirp.")
parser.add_argument("--task", default="LearningRL-RPO-ThighBench-PACE-v0")
parser.add_argument("--data", required=True, nargs="+", help="training chirp .pt files (CWD-relative)")
parser.add_argument("--val_data", nargs="*", default=[], help="held-out chirps: scored with the fit, not fitted")
parser.add_argument("--name", default=None, help="run-dir suffix (default: first --data stem)")
parser.add_argument("--num_envs", type=int, default=4096, help="population = num_envs // len(--data)")
parser.add_argument("--max_iterations", type=int, default=200)
parser.add_argument("--sigma", type=float, default=0.5, help="initial step size in the [-1, 1] box")
parser.add_argument("--epsilon", type=float, default=1e-2, help="stop when (max-min)/min score < epsilon")
parser.add_argument("--save_interval", type=int, default=10)
parser.add_argument("--experiment", default="rpo_thigh_bench")
# Search box (PACE best practice: physically plausible, not extreme). Override per fit.
parser.add_argument("--armature", type=float, nargs=2, default=(1e-5, 0.5), metavar=("LO", "HI"))
parser.add_argument("--friction", type=float, nargs=2, default=(0.0, 5.0), metavar=("LO", "HI"))
parser.add_argument("--viscous_damping", type=float, nargs=2, default=(0.0, 5.0), metavar=("LO", "HI"))
# Pinned to 0: with a vertical axis (no gravity torque) bias is unobservable -- the PD tracks in
# encoder coordinates. Open it (e.g. -0.1 0.1) only for a gravity-loaded rig.
parser.add_argument("--encoder_bias", type=float, nargs=2, default=(0.0, 0.0), metavar=("LO", "HI"))
parser.add_argument("--delay", type=int, nargs=2, default=(0, 8), metavar=("LO", "HI"))
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def _fitted_actuator(articulation, joint_order: list[str]):
    for actuator in articulation.actuators.values():
        if list(actuator.joint_names) == joint_order:
            if not hasattr(actuator, "set_delay"):
                raise TypeError(f"actuator over {joint_order} is {type(actuator).__name__}, need PaceDelayedPDActuator")
            return actuator
    raise ValueError(f"no single actuator group owns exactly {joint_order}")


def main():
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    train_paths = [Path(p) for p in args_cli.data]
    val_paths = [Path(p) for p in args_cli.val_data]
    all_paths = train_paths + val_paths
    k_train = len(train_paths)
    population = args_cli.num_envs // k_train
    num_envs = population * k_train
    if population < 2 or len(all_paths) > num_envs:
        raise ValueError(f"--num_envs {args_cli.num_envs} too small for {k_train} train + {len(val_paths)} val chirps")

    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = num_envs
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
        env = gym.make(args_cli.task, cfg=env_cfg)
        unwrapped = env.unwrapped
        device = unwrapped.device
        dt = unwrapped.physics_dt
        if unwrapped.cfg.decimation != 1:
            raise ValueError(f"{args_cli.task}: decimation must be 1 (one env.step per chirp sample)")

        articulation = unwrapped.scene["robot"]
        joint_order = list(torch.load(train_paths[0], map_location="cpu")["joint_order"])
        chirps = [load_chirp(p, dt, joint_order) for p in all_paths]
        joint_ids = torch.tensor([articulation.joint_names.index(n) for n in joint_order], device=device)
        actuator = _fitted_actuator(articulation, joint_order)
        if args_cli.delay[1] > actuator.cfg.max_delay:
            raise ValueError(f"--delay upper {args_cli.delay[1]} > actuator max_delay {actuator.cfg.max_delay}")

        target, real, mask = (x.to(device) for x in stack_chirps(chirps))  # (K, T, J), (K, T)
        num_joints = target.shape[-1]
        train_steps = int(mask[:k_train].sum(-1).max())

        bounds = PaceBounds(
            armature=tuple(args_cli.armature),
            friction=tuple(args_cli.friction),
            viscous_damping=tuple(args_cli.viscous_damping),
            encoder_bias=tuple(args_cli.encoder_bias),
            delay=tuple(args_cli.delay),
        )
        opt = PaceCMAES(bounds, num_joints, population, args_cli.sigma, device)

        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_dir = Path("logs") / "pace" / args_cli.experiment / f"{stamp}_{args_cli.name or train_paths[0].stem}"
        log_dir.mkdir(parents=True, exist_ok=True)
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(log_dir))
        meta = {
            "task": args_cli.task,
            "data": [str(p) for p in train_paths],
            "val_data": [str(p) for p in val_paths],
            "dt": dt,
            "joint_order": joint_order,
            "bounds": bounds.__dict__,
            "population": population,
            "sigma": args_cli.sigma,
        }
        torch.save(meta, log_dir / "config.pt")
        print(
            f"[PACE] {k_train} train + {len(val_paths)} val chirps, {train_steps} steps x {num_joints} joints at "
            f"dt={dt}, population {population} ({num_envs} envs) -> {log_dir}"
        )

        actions = torch.zeros(env.action_space.shape, device=device)

        def rollout(named: dict[str, torch.Tensor], chirp_of_env: torch.Tensor, steps: int) -> torch.Tensor:
            """One env per (params, chirp) pair; returns true sim angle ``(N, steps, J)``."""
            env.reset()
            apply_to_sim(articulation, actuator, joint_ids, named, real[chirp_of_env, 0])
            sim_q = torch.zeros(num_envs, steps, num_joints, device=device)
            for t in range(steps):
                sim_q[:, t] = articulation.data.joint_pos.torch[:, joint_ids]
                actions[:, joint_ids] = target[chirp_of_env, t]
                env.step(actions)
            return sim_q

        def evaluate() -> tuple[dict[str, float], list[dict]]:
            """Replay the CMA-ES mean on every chirp (train + val): per-chirp RMS and trajectories."""
            k_all = len(all_paths)
            chirp_of_env = torch.arange(num_envs, device=device) % k_all
            named = {k: v.expand(num_envs, *v.shape) for k, v in opt.split(opt.mean()).items()}
            sim_q = rollout(named, chirp_of_env, target.shape[1])
            meas = sim_q - named["encoder_bias"][:, None, :]
            cost = trajectory_cost(sim_q, real[chirp_of_env], named["encoder_bias"], mask[chirp_of_env])
            rms, trajs = {}, []
            for k, p in enumerate(all_paths):
                n = int(mask[k].sum())
                rms[p.stem] = cost[k].sqrt().item()
                trajs.append(
                    {
                        "name": p.stem,
                        "role": "train" if k < k_train else "val",
                        "time": chirps[k]["time"],
                        "real": chirps[k]["dof_pos"],
                        "target": chirps[k]["des_dof_pos"],
                        "sim": meas[k, :n].cpu(),
                    }
                )
            return rms, trajs

        def save(tag: str, score: float, rms: dict[str, float] | None = None):
            params = {k: v.tolist() if v.dim() else int(v) for k, v in opt.split(opt.mean()).items()}
            result = {**meta, "params": params, "score": score, "generation": opt.generation, "tag": tag}
            torch.save({**result, "rms": rms}, log_dir / "result.pt")

        chirp_of_env = torch.arange(num_envs, device=device) % k_train  # candidate i -> envs i*K .. i*K+K-1
        with torch.inference_mode():
            for it in range(args_cli.max_iterations):
                named = {k: v.repeat_interleave(k_train, 0) for k, v in opt.split(opt.ask()).items()}
                sim_q = rollout(named, chirp_of_env, train_steps)
                per_env = trajectory_cost(
                    sim_q, real[chirp_of_env, :train_steps], named["encoder_bias"], mask[chirp_of_env, :train_steps]
                )
                scores = per_env.view(population, k_train).mean(-1)
                opt.tell(scores)

                lo, hi = scores.min().item(), scores.max().item()
                writer.add_scalar("score/best", lo, it)
                writer.add_scalar("score/spread", (hi - lo) / max(lo, 1e-12), it)
                mean = opt.split(opt.mean())
                for name in PER_JOINT:
                    for j, joint in enumerate(joint_order):
                        writer.add_scalar(f"mean/{name}/{joint}", mean[name][j].item(), it)
                        writer.add_histogram(f"population/{name}/{joint}", named[name][::k_train, j], it)
                writer.add_scalar("mean/delay", int(mean["delay"]), it)
                writer.add_histogram("population/delay", named["delay"][::k_train].float(), it)
                print(
                    f"[PACE] it {it:3d}  best {lo:.3e}  rms {lo**0.5:.4f} rad  spread {(hi - lo) / lo:.3f}  "
                    + "  ".join(
                        f"{k}={[round(x, 4) for x in v.tolist()] if v.dim() else int(v)}" for k, v in mean.items()
                    )
                )
                if args_cli.save_interval > 0 and it % args_cli.save_interval == 0:
                    save("checkpoint", lo)
                if (hi - lo) / lo < args_cli.epsilon:
                    print(f"[PACE] converged: score spread below {args_cli.epsilon}")
                    break

            rms, trajs = evaluate()
        for name, value in rms.items():
            writer.add_scalar(f"eval_rms/{name}", value)
            print(f"[PACE] fitted mean on {name:16s} rms {value:.4f} rad")
        save("final", lo, rms)
        torch.save(trajs, log_dir / "trajectories.pt")
        writer.close()
        print(f"[PACE] done -> {log_dir / 'result.pt'}")
        env.close()


if __name__ == "__main__":
    main()
