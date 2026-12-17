"""Reconcile a NeuralSVG grid with W&B, including assignments lost before launch."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from filelock import FileLock
from requests import RequestException
import yaml


ROOT = Path(__file__).resolve().parents[1]
PROGRAM = "scripts/run_wandb_symmetry_sweep.py"
RETRYABLE = {"crashed", "failed"}
SWEEP_STATES = {"RUNNING", "FINISHED", "FAILED"}
FINAL_FILES = ("checkpoints/final.pt", "svg_logs/final_svg.svg", "inference/no_toggle_bg.jpg")


def trial_prefix(config):
    name = config["class_name"].replace(" ", "_")
    return f"{name}_lambda_{float(config['lambda_symmetry'])}_"


def has_local_result(out, config):
    """Look across all run IDs for this sweep, class, weight and seed."""
    prefix = trial_prefix(config)
    for folder in out.iterdir():
        if not folder.name.startswith(prefix):
            continue
        seed = folder / f"seed_{config['seed']}"
        files = [seed / name for name in FINAL_FILES]
        if all(f.is_file() and f.stat().st_size > 0 for f in files):
            return True
    return False


@contextmanager
def claim_trial(out, config):
    """Keep one worker per combination, including across the launcher's execv."""
    import fcntl

    out.mkdir(parents=True, exist_ok=True)
    identity = (config["class_name"], float(config["lambda_symmetry"]), config["seed"])
    token = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    with (out / f".trial-{token}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        # The OS releases the lock even if the trainer crashes or is preempted.
        os.set_inheritable(lock.fileno(), True)
        yield not has_local_result(out, config)


@dataclass
class Trial:
    config: dict
    runs: list = field(default_factory=list)

    @property
    def key(self):
        return self.config["class_name"], float(self.config["lambda_symmetry"])

    @property
    def status(self):
        if not self.runs:
            return "missing"
        if any(r["final"] and r["step"] >= self.config["max_steps"] for r in self.runs):
            return "complete"
        states = {r["state"] for r in self.runs}
        if "finished" in states or any(r["final"] for r in self.runs):
            # A W&B summary can lag the completed run by several minutes.
            return "pending_sync"
        if states & {"running", "pending", "queued", "preempting", "preempted"}:
            return "active"
        if states <= RETRYABLE:
            return "failed"
        # Do not restart manually killed runs or unknown states.
        return "stopped"

    def retry_id(self):
        # Reuse an assigned ID with no history. A partial run needs a clean
        # history because the trainer starts at step zero with the same seed.
        for run in reversed(self.runs):
            if run["state"] in RETRYABLE and run["step"] < 0:
                return run["id"]
        return uuid.uuid4().hex[:12]

    def recovery_status(self, out, *, final, protected, history):
        status = self.status
        if status in {"complete", "pending_sync"}:
            return status
        # Repeated stale API pages must not override affirmative completion evidence.
        if protected or any(a.get("exit_code") == 0 for a in history) or has_local_result(out, self.config):
            return "pending_sync"
        if status == "missing" and not final:
            return "waiting"
        if status in {"missing", "failed"}:
            # A worker may have started before its W&B record is visible.
            # The launcher acquires the same lock again for the actual training.
            with claim_trial(out, self.config) as available:
                if not available:
                    return "active"
        return status


def read_grid(api, path):
    sweep = api.sweep(path)
    config = sweep.config
    if config.get("program") != PROGRAM or config.get("method") != "grid":
        raise ValueError("Expected a NeuralSVG symmetry grid")
    params = config["parameters"]
    fixed = {k: v["value"] for k, v in params.items() if "value" in v}
    grid = {}
    for name, weight in itertools.product(
        params["class_name"]["values"], params["lambda_symmetry"]["values"]
    ):
        trial = Trial(dict(fixed, class_name=name, lambda_symmetry=weight))
        grid[trial.key] = trial

    entity, project, sid = sweep.path
    options = dict(filters={"sweep": sid}, per_page=25, include_sweeps=False)
    # Fetch summaries in bulk on SDK versions that support lazy loading.
    if "lazy" in inspect.signature(api.runs).parameters:
        options["lazy"] = False
    for run in api.runs(f"{entity}/{project}", **options):
        cfg = run.config
        key = cfg.get("class_name"), cfg.get("lambda_symmetry")
        if key not in grid:
            raise ValueError(f"Unrecognized assignment {run.id} in {path}")
        summary = run.summary
        step = summary.get("_step")
        step = -1 if step is None else int(step)
        image = summary.get("final_sketch")
        # The final image can reach W&B before the scalar summary catches up.
        if hasattr(image, "get"):  # W&B can return a SummarySubDict.
            caption = re.fullmatch(r"Step (\d+)", image.get("caption") or "")
            if caption:
                step = max(step, int(caption.group(1)))
        grid[key].runs.append(
            dict(id=run.id, state=run.state.lower(), step=step, final=bool(image))
        )
    return "/".join(sweep.path), sweep.state.upper(), grid


def fetch_grid(path):
    import wandb

    for attempt in range(3):
        try:
            # A new client avoids reusing cached run states after training.
            return read_grid(wandb.Api(timeout=60), path)
        except (wandb.errors.CommError, RequestException, ConnectionError, TimeoutError) as exc:
            if attempt == 2:
                raise
            print(f"W&B query failed ({type(exc).__name__}), retrying", flush=True)
            time.sleep(5 * 2**attempt)


def train(path, out, trial, run_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid W&B run ID")
    entity, project, sid = path.split("/")
    params = out / f"retry-{run_id}.yaml"
    params.write_text(yaml.safe_dump({
        "wandb_version": 1, **{k: {"value": v} for k, v in trial.config.items()}
    }))
    env = dict(os.environ, WANDB_ENTITY=entity, WANDB_PROJECT=project,
               WANDB_SWEEP_ID=sid, WANDB_RUN_ID=run_id, WANDB_RESUME="allow",
               WANDB_SWEEP_PARAM_PATH=str(params), WANDB_DIR=str(out))
    env.pop("_WANDB_SERVICE", None)
    return subprocess.run(
        [sys.executable, PROGRAM, "--trial", json.dumps(trial.config)],
        cwd=ROOT, env=env,
    ).returncode


def save_report(report, data):
    tmp = report.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(report)


def reconcile(path, *, final, max_retries=2, deadline=None):
    """Retry failed trials between batches. Only a final pass fills absent slots."""
    sid = path.rsplit("/", 1)[-1]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", sid) or max_retries < 0:
        raise ValueError("Invalid sweep ID or retry limit")
    out = ROOT / "experiments" / f"symmetry_{sid}"
    out.mkdir(parents=True, exist_ok=True)
    report = out / "recovery.json"
    with FileLock(str(out / "recovery.lock")):
        attempts = {}
        protected = set()
        previous = json.loads(report.read_text()) if report.exists() else None
        if previous:
            attempts = {(r["class_name"], r["lambda_symmetry"]): r["attempts"]
                        for r in previous["trials"]}
            protected = {(r["class_name"], r["lambda_symmetry"]) for r in previous["trials"]
                         if r["status"] in {"complete", "pending_sync"}}

        confirmed = {}
        settle_checks = 0
        while True:
            full_path, state, grid = fetch_grid(path)
            if full_path.split("/")[-1] != sid or (previous and previous["sweep"] != full_path):
                raise ValueError("Sweep ID does not match the saved recovery report")
            path = full_path
            rows = []
            statuses = {}
            for key, trial in grid.items():
                history = attempts.setdefault(key, [])
                status = trial.recovery_status(
                    out, final=final, protected=key in protected, history=history
                )
                if status in {"complete", "pending_sync"}:
                    protected.add(key)
                statuses[key] = status
                rows.append(dict(class_name=key[0], lambda_symmetry=key[1], status=status,
                                 runs=trial.runs, attempts=history))
            data = dict(sweep=path, state=state, trials=rows)

            save_report(report, data)
            counts = Counter(row["status"] for row in rows)
            print(f"Sweep {sid} {dict(counts)}. Details in {report}", flush=True)
            if state not in SWEEP_STATES or (deadline is not None and time.time() >= deadline):
                return counts["complete"] == len(grid)
            eligible = {"failed", "missing"} if final and not counts["active"] else {"failed"}
            candidates = {k: t.runs for k, t in grid.items() if statuses[k] in eligible
                          and len(attempts[k]) < max_retries}
            if not candidates:
                syncing = counts["active"] or counts["pending_sync"]
                if final and max_retries and syncing and settle_checks < 3:
                    settle_checks += 1
                    time.sleep(20)
                    continue
                return counts["complete"] == len(grid)

            # Confirm the assignment twice. A finishing agent may still be
            # uploading images when the first query reaches W&B.
            ready = [key for key, runs in candidates.items() if confirmed.get(key) == runs]
            confirmed = candidates
            if not ready:
                time.sleep(10)
                continue
            key = min(ready, key=lambda k: len(attempts[k]))
            trial = grid[key]
            run_id = trial.retry_id()
            attempt = {"run_id": run_id, "started": time.time()}
            attempts[key].append(attempt)
            save_report(report, data)  # Count attempts even if the worker disappears.
            print(f"Retry {len(attempts[key])}/{max_retries} for {key} as {run_id}", flush=True)
            code = train(path, out, trial, run_id)
            attempt["exit_code"] = code
            save_report(report, data)
            if code in (-2, -15, 130, 143):
                return False
            confirmed.clear()
            settle_checks = 0
            time.sleep(min(60, 5 * 2**(len(attempts[key]) - 1)))
