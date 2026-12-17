from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pyrallis
import torch

from scripts import train
from src.configs import TrainConfig
from src.models.painter_direct import PainterDirect


CONFIG = Path(__file__).resolve().parents[1] / "config_files/run_direct.yaml"


class InitializationTest(unittest.TestCase):
    def setUp(self):
        with CONFIG.open() as config:
            self.cfg = pyrallis.load(TrainConfig, config)

    def test_single_shape_is_centered_and_trainable(self):
        cfg = self.cfg
        reference = None
        for size, seed, prompt in [(512, 42, "dog"), (255, 7, "chair")]:
            with self.subTest(size=size):
                cfg.data.render_size = size
                cfg.data.text_prompt = prompt
                cfg.seed = seed
                train.seed_everything(seed)
                model = PainterDirect(cfg, device="cpu")
                points = model.mlp["points"]
                colors = model.mlp["colors"]
                self.assertEqual(model.num_control_points_per_shape.tolist(), [2] * 8)
                self.assertEqual(points.shape, (1, 24, 2))
                if reference is None:
                    reference = points.detach() / size
                torch.testing.assert_close(points / size, reference)
                torch.testing.assert_close(points.mean(1), torch.full((1, 2), size / 2))
                torch.testing.assert_close(
                    (points - size / 2).norm(dim=-1),
                    torch.full((1, 24), size * cfg.data.radius),
                )
                torch.testing.assert_close(colors, torch.full((1, 3), 0.5))
                self.assertTrue(points.requires_grad and colors.requires_grad)
                self.assertIsNone(model.attn_map)

    def test_single_shape_skips_image_generation_and_attention(self):
        with patch.object(train, "generate_image_if_needed") as generate, patch.object(
            train, "Coach"
        ) as coach:
            train.main.__wrapped__(self.cfg)
            generate.assert_not_called()
            coach.return_value.train.assert_called_once()

        self.cfg.data.image_path = Path("unused.png")
        with patch.object(PainterDirect, "_init_strokes_with_attention_map") as attention:
            model = PainterDirect(self.cfg, device="cpu")
            attention.assert_not_called()
        coach = SimpleNamespace(model=model, cfg=self.cfg)
        with patch("src.training.coach.vis_utils.plot_attention_map") as plot:
            train.Coach._plot_attention_map_if_needed(coach)
            plot.assert_not_called()

    def test_multiple_shapes_use_image_positions_and_colors(self):
        self.cfg.data.num_strokes = 2
        with patch.object(
            train, "generate_image_if_needed", return_value="target.png"
        ) as generate, patch.object(train, "Coach"):
            train.main.__wrapped__(self.cfg)
            generate.assert_called_once_with(self.cfg)

        colors = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        image = colors.T.reshape(1, 3, 1, 2)
        centers = [(0.25, 0.5), (0.75, 0.5)]
        result = (None, image, object(), [], [], [(0, 0), (0, 1)], centers, [], [])
        with patch.object(
            PainterDirect, "_init_strokes_with_attention_map", return_value=result
        ) as attention:
            model = PainterDirect(self.cfg, device="cpu")
            attention.assert_called_once()
        torch.testing.assert_close(
            model.mlp["points"].mean(1), torch.tensor(centers) * self.cfg.data.render_size
        )
        torch.testing.assert_close(model.mlp["colors"], colors)
