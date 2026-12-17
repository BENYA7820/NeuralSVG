import io
import itertools
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

import pyrallis
import yaml

from scripts import run_wandb_symmetry_sweep as sweep
from src.configs.train_config import TrainConfig


class SymmetrySweepTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.classes = Path(directory.name) / "classes.txt"
        self.classes.write_text("dog\nchair\nballoon\n")
        default_classes = patch.object(sweep, "CLASSES", self.classes)
        default_classes.start()
        self.addCleanup(default_classes.stop)
        self.wandb = Mock()
        self.wandb.sweep.return_value = "sweep42"
        recovery = patch.object(sweep, "reconcile", return_value=True)
        self.reconcile = recovery.start()
        self.addCleanup(recovery.stop)
        modules = patch.dict(sys.modules, wandb=self.wandb)
        modules.start()
        self.addCleanup(modules.stop)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(sweep.ROOT)

    def launch(self, *args):
        with redirect_stdout(io.StringIO()) as output:
            sweep.main(list(args))
        return output.getvalue().splitlines()

    def test_default_preview_matches_training_config(self):
        defaults = yaml.safe_load(sweep.CONFIG.read_text())["parameters"]
        weights = defaults["lambda_symmetry"]["values"]
        names = ["dog", "chair", "balloon"]
        count = len(names) * len(weights)
        lines = self.launch("--dry-run")
        self.assertIn(f"{count} runs", lines[0])
        configs = [
            pyrallis.parse(TrainConfig, args=shlex.split(line)[2:])
            for line in lines[1:]
        ]
        self.assertEqual(len({cfg.log.exp_dir for cfg in configs}), count)
        self.assertCountEqual(
            [(cfg.data.text_prompt, cfg.optim.lambda_symmetry) for cfg in configs],
            itertools.product(
                [f"a minimalist vector art of {c}" for c in names],
                weights,
            ),
        )
        for cfg in configs:
            self.assertTrue(cfg.log.log2wandb)
            self.assertEqual(cfg.data.num_strokes, 1)
            self.assertEqual(cfg.data.num_segments, 8)
            self.assertEqual(cfg.seed, 42)
            self.assertEqual(cfg.steps.max_steps, defaults["max_steps"]["value"])
            self.assertIn(4000, cfg.steps.save_steps)
            self.assertEqual(cfg.optim.geometry_lr, 0.08)
            self.assertEqual(cfg.optim.color_lr, 0.01)
        self.assertFalse(self.wandb.mock_calls)
        self.reconcile.assert_not_called()

    def test_grid_and_agent_assignment(self):
        custom = self.classes.with_name("custom.txt")
        custom.write_text(
            "\ufeff# Objects\nwater  bottle\n\n apple \n", encoding="utf-8"
        )
        self.launch(
            "--classes-file",
            str(custom),
            "--lambdas",
            "0",
            "2.5",
            "--seed",
            "7",
            "--max-steps",
            "25",
            "--entity",
            "my-team",
        )
        self.wandb.sweep.assert_called_once()
        self.wandb.agent.assert_called_once_with(
            "sweep42", project="NeuralSVG", entity="my-team"
        )
        self.reconcile.assert_called_once_with(
            "my-team/NeuralSVG/sweep42", final=True, max_retries=2
        )
        grid = self.wandb.sweep.call_args.args[0]
        self.assertEqual(grid["method"], "grid")
        self.assertEqual(grid["command"][-2:], ["--trial", "${args_json}"])
        params = grid["parameters"]
        self.assertEqual(params["class_name"]["values"], ["water bottle", "apple"])
        self.assertEqual(params["lambda_symmetry"]["values"], [0, 2.5])

        # Agents only need the snapshot stored in W&B, even if the file changes.
        custom.write_text("cat\n")
        fixed = {k: p["value"] for k, p in params.items() if "value" in p}
        env = {"WANDB_SWEEP_ID": "sweep42", "WANDB_RUN_ID": "trial1"}
        for name in ("water bottle", "apple"):
            trial = dict(fixed, class_name=name, lambda_symmetry=2.5)
            with patch.dict(os.environ, env), patch.object(sweep, "ROOT", custom.parent), \
                    patch("os.execv") as execute:
                self.launch("--trial", json.dumps(trial))
            os.chdir(sweep.ROOT)
            command = execute.call_args.args[1]
            self.assertEqual(command[:2], [sys.executable, "scripts/train.py"])
            cfg = pyrallis.parse(TrainConfig, args=command[2:])
            self.assertEqual(cfg.data.text_prompt, f"a minimalist vector art of {name}")
            self.assertEqual(cfg.optim.lambda_symmetry, 2.5)
            self.assertEqual((cfg.seed, cfg.steps.max_steps), (7, 25))
            self.assertIn("sweep42", str(cfg.log.exp_dir))
            self.assertIn("trial1", cfg.log.exp_name)
        self.wandb.sweep.assert_called_once()

    def test_worker_skips_already_completed_assignment_with_another_id(self):
        root = self.classes.parent
        out = root / "experiments/symmetry_sweep42/Rocket_lambda_0.0_original/seed_42"
        for name in ("checkpoints/final.pt", "svg_logs/final_svg.svg", "inference/no_toggle_bg.jpg"):
            f = out / name
            f.parent.mkdir(parents=True)
            f.write_bytes(b"saved")
        params = yaml.safe_load(sweep.CONFIG.read_text())["parameters"]
        trial = {k: v["value"] for k, v in params.items() if "value" in v}
        trial.update(class_name="Rocket", lambda_symmetry=0)
        env = {"WANDB_SWEEP_ID": "sweep42", "WANDB_RUN_ID": "dupe"}
        with patch.dict(os.environ, env), patch.object(sweep, "ROOT", root), \
                patch("os.execv") as execute:
            self.launch("--trial", json.dumps(trial))
        execute.assert_not_called()

    def test_custom_template_can_request_an_article(self):
        template = "a simple icon of {article} {class_name}"
        self.assertEqual(sweep.make_prompt("apple", template), "a simple icon of an apple")
        self.assertEqual(sweep.make_prompt("dog", template), "a simple icon of a dog")

    def test_create_only(self):
        lines = self.launch("--create-only", "--project", "demo")
        self.assertEqual(shlex.split(lines[-1])[-2:], ["--agent", "demo/sweep42"])
        self.wandb.agent.assert_not_called()
        self.reconcile.assert_not_called()

    def test_existing_batch_retries_failures_without_claiming_future_work(self):
        self.launch("--agent", "team/demo/sweep42", "--count", "5", "--max-retries", "3")
        self.wandb.sweep.assert_not_called()
        self.wandb.agent.assert_called_once_with("sweep42", project="demo", entity="team", count=5)
        self.reconcile.assert_called_once_with("team/demo/sweep42", final=False, max_retries=3)

    def test_final_check_reports_unresolved_trials(self):
        self.reconcile.return_value = False
        with self.assertRaisesRegex(SystemExit, "recovery.json"):
            self.launch("--repair", "team/demo/sweep42")
        self.assertFalse(self.wandb.mock_calls)

    def test_agent_error_still_checks_assignments(self):
        self.wandb.agent.side_effect = RuntimeError("agent disconnected")
        with self.assertRaisesRegex(RuntimeError, "agent disconnected"):
            self.launch("--agent", "team/demo/sweep42")
        self.reconcile.assert_called_once_with("team/demo/sweep42", final=False, max_retries=2)

    def test_bad_input_is_rejected_before_registration(self):
        for text, flags in [
            ("# empty\n", []),
            ("dog\n dog", []),
            ("water bottle\nwater-bottle", []),
            ("bird/duck", []),
            ("dog", ["--lambdas", "1", "1"]),
            ("dog", ["--lambdas", "-2"]),
            ("dog", ["--lambdas", "nan"]),
            ("dog", ["--prompt-template", "no placeholder"]),
            ("dog", ["--max-steps", "0"]),
        ]:
            self.classes.write_text(text)
            with self.subTest(text=text, flags=flags), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.launch("--classes-file", str(self.classes), *flags)
                self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.wandb.mock_calls)


if __name__ == "__main__":
    unittest.main()
