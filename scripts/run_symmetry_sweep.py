#!/usr/bin/env python3
"""Run five NeuralSVG experiments, varying only the symmetry-loss weight."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys


# Default experiment settings. You can edit these or override them via CLI.
PROMPT = "minimalist vector art of a yellow bowl"
LAMBDAS = [0.0, 1.0, 5.0, 7.0, 10.0]
SEED = 42
GEOMETRY_LR = 0.08
COLOR_LR = 0.01
MAX_STEPS = 4000
EXP_NAME = "sym_bowl_sweep"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--lambdas", type=float, nargs=5, default=LAMBDAS,
                        metavar="LAMBDA")
    parser.add_argument("--exp-name", default=EXP_NAME)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--geometry-lr", type=float, default=GEOMETRY_LR)
    parser.add_argument("--color-lr", type=float, default=COLOR_LR)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd(),
                        help="NeuralSVG repository root (default: current directory)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print all five commands without starting training")
    args = parser.parse_args()

    import math
    if any(not math.isfinite(v) or v < 0 for v in args.lambdas):
        parser.error("All lambda values must be finite and nonnegative.")
    if len(set(args.lambdas)) != 5:
        parser.error("Provide five distinct lambda values.")
    if args.seed < 0 or args.max_steps <= 0:
        parser.error("Seed must be nonnegative and max-steps must be positive.")

    root = args.repo_root.expanduser().resolve()
    config = "config_files/run_direct.yaml"
    if not args.dry_run and not all((root / p).is_file() for p in ("scripts/train.py", config)):
        parser.error("Run from the NeuralSVG repository root or set --repo-root.")

    experiments = []
    for weight in args.lambdas:
        label = repr(float(weight))
        name = f"{args.exp_name}_lambda_{label}"
        command = [
            sys.executable, "scripts/train.py",
            "--config_path", config,
            "--data.num_strokes=1",
            "--data.text_prompt", args.prompt,
            "--log.exp_name", name,
            "--seed", str(args.seed),
            "--optim.geometry_lr", str(args.geometry_lr),
            "--optim.color_lr", str(args.color_lr),
            "--steps.max_steps", str(args.max_steps),
            "--optim.lambda_symmetry", label,
        ]
        experiments.append((weight, name, command))

    # Protect previous experiments from the YAML's allow_overwrite setting.
    if not args.dry_run:
        for _, name, _ in experiments:
            output = root / "experiments" / name / f"seed_{args.seed}"
            if output.exists():
                parser.error(f"Output already exists: {output}. Choose a new --exp-name.")

    for i, (weight, name, command) in enumerate(experiments, start=1):
        print(f"\n{'=' * 64}\nRun {i}/5 | lambda_symmetry = {weight:g}\n"
              f"Experiment: {name}\n{'=' * 64}", flush=True)
        print(shlex.join(command), flush=True)
        if args.dry_run:
            continue
        try:
            subprocess.run(command, cwd=root, check=True)
        except subprocess.CalledProcessError as exc:
            print(f"\nRun {i} failed (exit code {exc.returncode}). "
                  "Stopping to avoid repeating a training error.", file=sys.stderr)
            return 1

    print("\nDry run complete." if args.dry_run else "\nAll five experiments completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
