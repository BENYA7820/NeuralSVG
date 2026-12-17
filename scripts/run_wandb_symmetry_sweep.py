#!/usr/bin/env python3
"""Run a W&B grid over class names and symmetry weights."""

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import shlex
import sys

import yaml

if __package__:
    from .sweep_recovery import claim_trial, reconcile, trial_prefix
else:
    from sweep_recovery import claim_trial, reconcile, trial_prefix


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config_files" / "symmetry_sweep.yaml"
CLASSES = ROOT / "config_files" / "classes.txt"


def read_classes(path: Path) -> list[str]:
    classes = []
    seen = set()
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for line_no, line in enumerate(lines, 1):
        name = " ".join(line.split())
        if not name or name.startswith("#"):
            continue
        if name in seen:
            raise ValueError(f"{path}:{line_no} repeats class {name!r}")
        seen.add(name)
        classes.append(name)
    if not classes:
        raise ValueError(f"No class names found in {path}")
    return classes


def make_prompt(class_name: str, template: str) -> str:
    if "{class_name}" not in template:
        raise ValueError("The prompt template must contain {class_name}")
    article = "an" if class_name[0].lower() in "aeiou" else "a"
    prompt = template.format(class_name=class_name, article=article).strip()
    # Both the image cache and final sketch use the prompt as a filename.
    if "/" in prompt or "\\" in prompt or not prompt.isprintable():
        raise ValueError(f"Invalid filename characters in prompt {prompt!r}")
    return prompt


def training_args(trial: dict, sweep_id: str, run_id: str) -> list[str]:
    """Translate one agent assignment to the existing Pyrallis training CLI."""
    name = trial["class_name"]
    prompt = make_prompt(name, trial["prompt_template"])
    weight = float(trial["lambda_symmetry"])
    run_name = trial_prefix(trial) + run_id
    return [
        "--config_path",
        "config_files/run_direct.yaml",
        "--data.num_strokes=1",
        f"--data.text_prompt={json.dumps(prompt, ensure_ascii=False)}",
        f"--seed={trial['seed']}",
        f"--optim.geometry_lr={trial['geometry_lr']}",
        f"--optim.color_lr={trial['color_lr']}",
        f"--steps.max_steps={trial['max_steps']}",
        f"--optim.lambda_symmetry={weight}",
        "--log.log2wandb=true",
        f"--log.exp_root=./experiments/symmetry_{sweep_id}",
        f"--log.exp_name={json.dumps(run_name, ensure_ascii=False)}",
    ]


def build_sweep(args: argparse.Namespace) -> dict:
    sweep = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    params = sweep["parameters"]
    classes = read_classes(args.classes_file)
    params["class_name"]["values"] = classes
    if args.name:
        sweep["name"] = args.name
    if args.lambdas is not None:
        params["lambda_symmetry"]["values"] = args.lambdas
    for key in ("prompt_template", "seed", "geometry_lr", "color_lr", "max_steps"):
        value = getattr(args, key)
        if value is not None:
            params[key]["value"] = value

    weights = params["lambda_symmetry"]["values"]
    if not weights or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Provide finite, nonnegative lambdas")
    if len(set(weights)) != len(weights):
        raise ValueError("Lambda values must be distinct")
    if params["seed"]["value"] < 0 or params["max_steps"]["value"] <= 0:
        raise ValueError("Seed must be nonnegative and max-steps must be positive")
    for key in ("geometry_lr", "color_lr"):
        lr = params[key]["value"]
        if not math.isfinite(lr) or lr < 0:
            raise ValueError(f"{key} must be finite and nonnegative")

    # Distinct prompts must not address the same generated_images cache entry.
    cache_keys = set()
    for name in classes:
        prompt = make_prompt(name, params["prompt_template"]["value"])
        key = prompt.replace(" ", "-")
        if key in cache_keys:
            raise ValueError(f"Duplicate image cache key for class {name!r}")
        cache_keys.add(key)
    return sweep


def preview(params: dict) -> None:
    fixed = {k: v["value"] for k, v in params.items() if "value" in v}
    for name, weight in itertools.product(
        params["class_name"]["values"], params["lambda_symmetry"]["values"]
    ):
        trial = dict(fixed, class_name=name, lambda_symmetry=weight)
        cmd = training_args(trial, "preview", "preview")
        print(shlex.join([sys.executable, "scripts/train.py", *cmd]))


def run_agent(path, count, max_retries):
    import wandb

    parts = path.split("/")
    if len(parts) not in (2, 3) or not all(parts):
        raise ValueError("Use [entity/]project/sweep_id")
    entity = parts[0] if len(parts) == 3 else None
    project, sweep_id = parts[-2:]
    options = dict(entity=entity, project=project)
    if count is not None:
        options["count"] = count
    os.chdir(ROOT)
    try:
        wandb.agent(sweep_id, **options)
    except Exception:
        # An agent error can leave a failed assignment even if the trainer never ran.
        check_results(path, False, max_retries)
        raise
    check_results(path, count is None, max_retries)


def check_results(path, final, max_retries):
    complete = reconcile(path, final=final, max_retries=max_retries)
    if final and not complete:
        raise SystemExit(f"Incomplete sweep. See experiments/symmetry_{path.split('/')[-1]}/recovery.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--classes-file",
        type=Path,
        default=CLASSES,
        help="One English class per line (default: config_files/classes.txt)",
    )
    parser.add_argument(
        "--lambdas", type=float, nargs="+", help="Override grid weights"
    )
    parser.add_argument(
        "--prompt-template", help="Use {class_name} and optionally {article}"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--geometry-lr", type=float)
    parser.add_argument("--color-lr", type=float)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--name", "--exp-name", help="W&B sweep name")
    parser.add_argument("--project", default="NeuralSVG")
    parser.add_argument("--entity", help="W&B user or team")
    parser.add_argument("--count", type=int, help="Limit agent assignments in this batch")
    parser.add_argument("--max-retries", type=int, default=2,
                        help="Total retries per class and weight across launches (default 2)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="Preview every trial offline"
    )
    mode.add_argument(
        "--create-only",
        action="store_true",
        help="Create the sweep without starting an agent",
    )
    mode.add_argument("--trial", type=json.loads, help=argparse.SUPPRESS)
    mode.add_argument("--agent", metavar="SWEEP", help="Run an agent on an existing grid")
    mode.add_argument("--repair", metavar="SWEEP", help="Check a grid after its last batch and retry gaps")
    args = parser.parse_args(argv)

    if args.max_retries < 0 or (args.count is not None and args.count <= 0):
        parser.error("Use a nonnegative retry limit and a positive count")
    if args.agent:
        return run_agent(args.agent, args.count, args.max_retries)
    if args.repair:
        return check_results(args.repair, True, args.max_retries)

    if args.trial is not None:
        # The W&B agent starts a fresh process per trial. Replace it with the
        # trainer so it inherits the agent's run ID, signals and exit status.
        sid = os.environ["WANDB_SWEEP_ID"]
        cmd = training_args(args.trial, sid, os.environ["WANDB_RUN_ID"])
        os.chdir(ROOT)
        with claim_trial(ROOT / "experiments" / f"symmetry_{sid}", args.trial) as claimed:
            if not claimed:
                print("Skipping a running or completed trial", trial_prefix(args.trial), flush=True)
                return
            return os.execv(sys.executable, [sys.executable, "scripts/train.py", *cmd])

    try:
        sweep = build_sweep(args)
    except (OSError, ValueError, KeyError, IndexError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    params = sweep["parameters"]
    classes = params["class_name"]["values"]
    weights = params["lambda_symmetry"]["values"]
    print(
        f"{len(classes)} classes x {len(weights)} lambdas = "
        f"{len(classes) * len(weights)} runs",
        flush=True,
    )
    if args.dry_run:
        preview(params)
        return

    import wandb

    os.chdir(ROOT)
    sweep_id = wandb.sweep(sweep, project=args.project, entity=args.entity)
    path = "/".join(part for part in (args.entity, args.project, sweep_id) if part)
    print("Agent command (run from the repository root)")
    command = [sys.executable, "scripts/run_wandb_symmetry_sweep.py", "--agent", path]
    if args.max_retries != 2:
        command.extend(["--max-retries", str(args.max_retries)])
    if args.count is not None:
        command.extend(["--count", str(args.count)])
    print(shlex.join(command), flush=True)
    if not args.create_only:
        run_agent(path, args.count, args.max_retries)


if __name__ == "__main__":
    main()
