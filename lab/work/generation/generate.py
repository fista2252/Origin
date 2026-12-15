"""Sample a fixed exported ORIGIN digits generator."""

import argparse
from pathlib import Path
import struct
import zlib

import torch


LATENT_SIZE = 10


def write_png(path, image):
    height, width, channels = image.shape
    if channels != 3 or str(image.dtype) != "uint8":
        raise ValueError("Expected an unsigned 8-bit RGB array")

    def chunk(name, data):
        return (struct.pack(">I", len(data)) + name + data
                + struct.pack(">I", zlib.crc32(name + data)))

    header = struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)
    pixels = b"".join(b"\0" + row.tobytes() for row in image)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def main():
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("weights", type=Path)
    arguments.add_argument("output", type=Path)
    arguments.add_argument("--seed", type=int, default=12)
    arguments.add_argument("--count", type=int, default=8)
    args = arguments.parse_args()
    if args.count <= 0:
        arguments.error("--count must be positive")
    model = torch.jit.load(str(args.weights), map_location="cpu").eval()
    rng = torch.Generator().manual_seed(args.seed)
    with torch.inference_mode():
        rgb = model(torch.randn(args.count, LATENT_SIZE, generator=rng))
    args.output.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(rgb):
        pixels = (image.repeat_interleave(12, dim=0).repeat_interleave(12, dim=1)
                  .mul(255).round().byte().numpy())
        write_png(args.output / f"sample_{index:03d}.png", pixels)


if __name__ == "__main__":
    main()
