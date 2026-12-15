"""Define a fixed glyph-and-motion video generator and sample an exported graph."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


FRAME_COUNT = 48
FRAME_SIZE = 64
LATENT_SIZE = 14
CENTER_SCALE = 0.76
SPRITE_SCALE = 0.21
BACKGROUND = (8 / 255, 12 / 255, 22 / 255)


def initial_state(controls: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    bounded = controls.tanh()
    return bounded[:, :2] * 0.45, bounded[:, 2:] * 0.049


def motion_features(position: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    return torch.cat((position, velocity, position.pow(3), torch.ones_like(position[:, :1])), dim=1)


def render(grid: torch.Tensor, background: torch.Tensor, glyph: torch.Tensor,
           positions: torch.Tensor, center_scale: float, sprite_scale: float) -> torch.Tensor:
    count, frames, _ = positions.shape
    shifted_grid = (grid - positions[:, :, None, None] * center_scale) / sprite_scale
    sprites = glyph.permute(0, 3, 1, 2)[:, None].expand(-1, frames, -1, -1, -1)
    image = F.grid_sample(sprites.flatten(0, 1), shifted_grid.flatten(0, 1),
                          mode="bilinear", padding_mode="zeros", align_corners=False)
    rgb = image.permute(0, 2, 3, 1).unflatten(0, (count, frames))
    return rgb + background * (1 - rgb.amax(dim=-1, keepdim=True))


class VideoGenerator(nn.Module):
    def __init__(self, glyph: torch.jit.ScriptModule, coefficient: torch.Tensor):
        super().__init__()
        self.glyph = glyph
        self.register_buffer("coefficient", coefficient)
        axis = (torch.arange(FRAME_SIZE).float() + 0.5) * (2 / FRAME_SIZE) - 1
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("grid", torch.stack((x, y), dim=-1))
        self.register_buffer("background", torch.tensor(BACKGROUND))
        self.frame_count = FRAME_COUNT
        self.center_scale = CENTER_SCALE
        self.sprite_scale = SPRITE_SCALE

    @torch.jit.export
    def positions(self, controls: torch.Tensor) -> torch.Tensor:
        position, velocity = initial_state(controls)
        path = [position]
        position = position + velocity
        path.append(position)
        for _ in range(self.frame_count - 2):
            velocity = motion_features(position, velocity) @ self.coefficient
            position = position + velocity
            path.append(position)
        return torch.stack(path, dim=1)

    @torch.jit.export
    def render_positions(self, latent: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        glyph = self.glyph(latent)
        return render(self.grid, self.background, glyph, positions, self.center_scale, self.sprite_scale)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.render_positions(latent[:, :10], self.positions(latent[:, 10:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=961)
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    torch.set_num_threads(2)
    model = torch.jit.load(str(args.model), map_location="cpu").eval()
    rng = torch.Generator().manual_seed(args.seed)
    with torch.inference_mode():
        video = model(torch.randn(args.count, LATENT_SIZE, generator=rng))
    np.save(args.output, video.mul(255).round().byte().numpy())
    print(f"Wrote {tuple(video.shape)} RGB video array to {args.output}")


if __name__ == "__main__":
    main()
