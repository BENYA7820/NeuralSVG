import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from PIL import Image

from src.configs import TrainConfig
from src.training.logging.coach_logger import CoachLogger
from src.training.utils import vis_utils


class SketchLoggingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "jpg_logs"
        self.folder.mkdir()

    @patch("src.training.utils.vis_utils.wandb")
    def test_checkpoint_logs_saved_jpeg_at_training_step(self, wandb):
        path = self.folder / "iter_500.jpg"

        def check_file(filename, **kwargs):
            with Image.open(filename) as image:
                self.assertEqual(image.format, "JPEG")
                image.verify()

        wandb.save.side_effect = check_file
        vis_utils.simply_plot_image(
            torch.zeros(3, 16, 16), 500, "output", self.folder, path.name, "test", True
        )
        wandb.save.assert_called_once_with(str(path), base_path=str(self.root), policy="now")
        wandb.Image.assert_called_once_with(str(path), caption="Step 500")
        wandb.log.assert_called_once_with({"output": wandb.Image.return_value}, step=500)

    @patch("src.training.logging.coach_logger.wandb")
    def test_table_includes_saved_steps_in_order(self, wandb):
        cfg = TrainConfig()
        cfg.steps.save_steps = [500, 200, 800, 1000]
        logger = CoachLogger.__new__(CoachLogger)
        logger.cfg = cfg
        logger.jpg_dir = self.folder
        logger.svg_dir = self.root
        logger.step = 800
        logger.wandb_task = Mock(config={"class_name": "dog", "lambda_symmetry": 0})
        for name in ("init_sketch_before_regular_training", "iter_200", "iter_500",
                     "iter_1000", f"final_sketch_{cfg.data.text_prompt}"):
            (self.folder / f"{name}.jpg").touch()

        logger.log_symmetry_results()

        wandb.Table.assert_called_once_with(
            columns=["class_name", "lambda_symmetry", "seed", "initial", "step_200",
                     "step_500", "final"]
        )
        logger.wandb_task.log.assert_called_once_with(
            {"symmetry_results": wandb.Table.return_value}, step=800
        )
