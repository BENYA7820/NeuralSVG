import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import yaml

from scripts import sweep_recovery as recovery


PATH = "team/demo/grid42"
CONFIG = {
    "class_name": "Wine glass", "lambda_symmetry": 2, "seed": 42,
    "max_steps": 4000, "prompt_template": "a minimalist vector art of {class_name}",
    "color_lr": 0.01, "geometry_lr": 0.08,
}


def trial(state=None, step=-1, final=False):
    t = recovery.Trial(CONFIG)
    if state:
        t.runs.append(dict(id="oldid", state=state, step=step, final=final))
    return t


def snapshot(t, state="RUNNING"):
    return PATH, state, {t.key: t}


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "experiments/symmetry_grid42"
        self.train = recovery.train
        self.fetch_grid = recovery.fetch_grid
        for name, value in [("ROOT", self.root), ("fetch_grid", Mock()),
                            ("train", Mock(return_value=1)), ("time", Mock())]:
            p = patch.object(recovery, name, value)
            p.start()
            self.addCleanup(p.stop)
        recovery.time.time.return_value = 100

    def test_grid_is_reconstructed_from_wandb_and_final_output_wins(self):
        params = {k: {"value": v} for k, v in CONFIG.items()}
        params.update(class_name={"values": ["Wine glass", "Owl"]},
                      lambda_symmetry={"values": [0, 2, 5]})
        api = Mock()
        api.sweep.return_value = SimpleNamespace(
            path=PATH.split("/"), state="RUNNING",
            config=dict(program=recovery.PROGRAM, method="grid", parameters=params),
        )
        api.runs.return_value = [
            SimpleNamespace(id="crash", state="crashed", config=CONFIG, summary={}),
            SimpleNamespace(id="ok", state="running", config=CONFIG,
                            summary={"final_sketch": {"caption": "Step 4000"}, "_step": 2158}),
        ]
        _, _, grid = recovery.read_grid(api, PATH)
        self.assertEqual(len(grid), 6)
        self.assertEqual(grid["Wine glass", 2].status, "complete")
        self.assertEqual(grid["Owl", 5].status, "missing")
        self.assertEqual(grid["Wine glass", 2].config, CONFIG)

    def test_lost_assignment_reuses_id_and_rechecks_success(self):
        lost = snapshot(trial("crashed"))
        recovery.fetch_grid.side_effect = [lost, lost, snapshot(trial("finished", 4000, True))]
        recovery.train.return_value = 0
        self.assertTrue(recovery.reconcile(PATH, final=False))
        self.assertEqual(recovery.train.call_count, 1)
        self.assertEqual(recovery.train.call_args.args[-1], "oldid")
        row = json.loads((self.out / "recovery.json").read_text())["trials"][0]
        self.assertEqual(row["attempts"][0]["exit_code"], 0)
        self.assertEqual(row["status"], "complete")

    def test_partial_failure_uses_clean_history_and_persists_retry_cap(self):
        recovery.fetch_grid.return_value = snapshot(trial("failed", 1735))
        for _ in range(2):
            self.assertFalse(recovery.reconcile(PATH, final=True))
        self.assertEqual(recovery.train.call_count, 2)
        ids = {c.args[-1] for c in recovery.train.call_args_list}
        self.assertNotIn("oldid", ids)
        self.assertEqual(len(ids), 2)

    def test_no_replay_of_active_completed_stopped_or_newly_observed_work(self):
        for t in (trial("running"), trial("killed"), trial("finished", 4000, True)):
            recovery.fetch_grid.return_value = snapshot(t)
            recovery.reconcile(PATH, final=True)
        recovery.fetch_grid.return_value = snapshot(trial("crashed"), "CANCELED")
        recovery.reconcile(PATH, final=True)
        recovery.fetch_grid.side_effect = [snapshot(trial("crashed")), snapshot(trial("running"))]
        recovery.reconcile(PATH, final=False)
        recovery.train.assert_not_called()

    def test_absent_combination_only_filled_on_final_pass(self):
        recovery.fetch_grid.return_value = snapshot(trial())
        recovery.reconcile(PATH, final=False)
        recovery.train.assert_not_called()
        report = json.loads((self.out / "recovery.json").read_text())
        self.assertEqual(report["trials"][0]["status"], "waiting")
        recovery.reconcile(PATH, final=True, max_retries=1)
        recovery.train.assert_called_once()

    def test_finished_run_waits_for_image_even_after_two_identical_queries(self):
        incomplete = snapshot(trial("finished", 4000))
        recovery.fetch_grid.side_effect = [incomplete, incomplete,
                                            snapshot(trial("finished", 4000, True))]
        self.assertTrue(recovery.reconcile(PATH, final=True))
        recovery.train.assert_not_called()

    def test_finished_with_stale_summary_is_flagged_without_using_retry_budget(self):
        recovery.fetch_grid.return_value = snapshot(trial("finished", 3200))
        self.assertFalse(recovery.reconcile(PATH, final=False))
        self.assertFalse(recovery.reconcile(PATH, final=True))
        row = json.loads((self.out / "recovery.json").read_text())["trials"][0]
        self.assertEqual(row["status"], "pending_sync")
        self.assertEqual(row["attempts"], [])
        recovery.train.assert_not_called()

    def test_remote_success_cannot_regress_to_a_retry(self):
        recovery.fetch_grid.return_value = snapshot(trial("finished", 4000, True))
        self.assertTrue(recovery.reconcile(PATH, final=True))
        for t in (trial(), trial("crashed")):
            recovery.fetch_grid.return_value = snapshot(t)
            recovery.reconcile(PATH, final=True)
        recovery.train.assert_not_called()

    def test_successful_retry_is_not_repeated_while_wandb_still_reports_crash(self):
        recovery.fetch_grid.return_value = snapshot(trial("crashed"))
        recovery.train.return_value = 0
        recovery.reconcile(PATH, final=False)
        recovery.reconcile(PATH, final=True)
        recovery.train.assert_called_once()

    def test_completed_local_files_veto_missing_or_failed_cloud_records(self):
        local = self.out / "Wine_glass_lambda_2.0_original/seed_42"
        for name in recovery.FINAL_FILES:
            f = local / name
            f.parent.mkdir(parents=True)
            f.write_bytes(b"saved")
        for t in (trial(), trial("failed", 2000)):
            recovery.fetch_grid.return_value = snapshot(t)
            recovery.reconcile(PATH, final=True)
        recovery.train.assert_not_called()
        with recovery.claim_trial(self.out, CONFIG) as claimed:
            self.assertFalse(claimed)
        with recovery.claim_trial(self.out, dict(CONFIG, seed=43)) as claimed:
            self.assertTrue(claimed)

    def test_partial_output_is_not_mistaken_for_completion(self):
        folder = self.out / "Wine_glass_lambda_2.0_original/seed_42/checkpoints"
        folder.mkdir(parents=True)
        (folder / "final.pt").write_bytes(b"partial")
        recovery.fetch_grid.return_value = snapshot(trial("failed", 3000))
        recovery.reconcile(PATH, final=False, max_retries=1)
        recovery.train.assert_called_once()

    def test_worker_lock_is_specific_to_a_combination_and_released_on_exit(self):
        with recovery.claim_trial(self.out, CONFIG) as first:
            self.assertTrue(first)
            recovery.fetch_grid.return_value = snapshot(trial("crashed"))
            recovery.reconcile(PATH, final=False)
            recovery.train.assert_not_called()
            with recovery.claim_trial(self.out, dict(CONFIG, lambda_symmetry=2.0)) as second:
                self.assertFalse(second)
            with recovery.claim_trial(self.out, dict(CONFIG, lambda_symmetry=5)) as other:
                self.assertTrue(other)
        with recovery.claim_trial(self.out, CONFIG) as retry:
            self.assertTrue(retry)

    def test_final_pass_waits_for_worker_status_to_settle(self):
        recovery.fetch_grid.side_effect = [
            snapshot(trial("running")), snapshot(trial("finished", 4000, True))
        ]
        self.assertTrue(recovery.reconcile(PATH, final=True))
        recovery.train.assert_not_called()

    def test_no_start_after_deadline_or_if_api_unavailable(self):
        recovery.fetch_grid.return_value = snapshot(trial("crashed"))
        recovery.reconcile(PATH, final=True, deadline=99)
        recovery.fetch_grid.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            recovery.reconcile(PATH, final=True)
        recovery.train.assert_not_called()

    @patch("wandb.Api")
    def test_api_timeout_retries_the_query_before_deciding_on_training(self, api):
        result = snapshot(trial("finished", 4000, True))
        with patch.object(recovery, "read_grid", side_effect=[TimeoutError(), result]):
            self.assertEqual(self.fetch_grid(PATH), result)
        self.assertEqual(api.call_count, 2)
        recovery.train.assert_not_called()

    def test_retry_passes_original_snapshot_to_training(self):
        self.out.mkdir(parents=True)
        with patch.dict(os.environ, {"WANDB_RUN_ID": "unrelated"}), \
                patch.object(recovery.subprocess, "run") as child:
            self.train(PATH, self.out, trial("crashed"), "oldid")
            args, kwargs = child.call_args
            self.assertEqual(json.loads(args[0][-1]), CONFIG)
            env = kwargs["env"]
            self.assertEqual(env["WANDB_RUN_ID"], "oldid")
            self.assertEqual(env["WANDB_SWEEP_ID"], "grid42")
            params = yaml.safe_load(Path(env["WANDB_SWEEP_PARAM_PATH"]).read_text())
            self.assertEqual(params["class_name"]["value"], "Wine glass")
            self.assertEqual(params["lambda_symmetry"]["value"], 2)
            self.assertEqual(os.environ["WANDB_RUN_ID"], "unrelated")

