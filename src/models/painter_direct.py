import torch
from torch import nn
import pydiffvg

from src.models.painter import Painter


class PainterDirect(Painter):

    def __init__(self, cfg, device="cuda"):
        super().__init__(cfg, device)

        self.mlp = nn.ParameterDict({
            "points": nn.Parameter(
                self.points_init.detach().clone()
            ),

            "colors": nn.Parameter(
                self.shapes_init_colors[:, :3]
                .detach().clone()
            )
        })
    def mlp_pass(
        self,
        mode="train",
        truncation_indices=None,
        **kwargs
    ):
        points = self.mlp["points"]
        colors = self.mlp["colors"]

        n = self.num_strokes

        if truncation_indices:
            n = min(truncation_indices[0], n)

        shapes = []
        shape_groups = []
        rgba_colors = []

        for i in range(n):

            path = pydiffvg.Path(
                num_control_points=(
                    self.num_control_points_per_shape
                ),
                points=points[i].contiguous(),
                stroke_width=torch.tensor(
                    self.cfg.data.width,
                    device=points.device
                ),
                is_closed=self.is_closed
            )

            rgba = torch.cat([
                colors[i],
                colors.new_ones(1)
            ])

            group = pydiffvg.ShapeGroup(
                shape_ids=torch.tensor([i]),
                fill_color=(
                    rgba if self.is_closed else None
                ),
                stroke_color=(
                    None if self.is_closed else rgba
                )
            )

            shapes.append(path)
            shape_groups.append(group)
            rgba_colors.append(rgba)

        self.strokes = shapes
        self.shape_groups = shape_groups

        img = self.render_scene(
            shapes, shape_groups
        )


        return (
            img,
            points[:n].unsqueeze(0),
            None,
            None,
            torch.stack(rgba_colors)
        )