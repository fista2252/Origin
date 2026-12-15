"""Lay out six generated clips in an animated GIF and a still contact sheet."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


CANVAS = (780, 605)
INK = "#f0eee8"
BACKGROUND = "#101722"
MUTED = "#9faebe"
RULE = "#2f4254"
ACCENT = "#91c3bf"
CLIP_BACKGROUND = (8, 12, 22)


def font(filename, size, fallback):
    for candidate in (Path("C:/Windows/Fonts") / filename, Path(fallback)):
        try:
            return ImageFont.truetype(str(candidate), size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def draw_frame(frames, names, time):
    image = Image.new("RGB", CANVAS, BACKGROUND)
    draw = ImageDraw.Draw(image)
    eyebrow = font("consola.ttf", 11, "DejaVuSansMono.ttf")
    heading = font("seguisb.ttf", 39, "DejaVuSans-Bold.ttf")
    body = font("segoeui.ttf", 14, "DejaVuSans.ttf")
    card_heading = font("seguisb.ttf", 17, "DejaVuSans-Bold.ttf")

    draw.text((34, 22), "ORIGIN  /  VIDEO EXPERIMENT", font=eyebrow, fill=ACCENT)
    draw.text((33, 38), "A study in learned motion", font=heading, fill=INK)
    draw.text((35, 87), "Six digit–motion combinations held out from the motion fit", font=body, fill=MUTED)

    for index, ((appearance, motion), video) in enumerate(zip(names, frames, strict=True)):
        row, column = divmod(index, 3)
        left, top = 34 + 242 * column, 119 + 211 * row
        draw.rounded_rectangle((left, top, left + 227, top + 198), radius=9,
                               fill=CLIP_BACKGROUND, outline=RULE, width=1)
        draw.text((left + 13, top + 8), motion.capitalize(), font=card_heading, fill=INK)
        digit, style = appearance.split("_style")
        draw.text((left + 214, top + 13), f"DIGIT {digit[-1]}  /  STYLE {style}",
                  font=eyebrow, fill=MUTED, anchor="ra")
        raw = Image.fromarray(video[time], mode="RGB")
        scaled = raw.resize((162, 162), Image.Resampling.BILINEAR)
        image.paste(scaled, (left + 33, top + 32))
        for x in (left + 22, left + 205):
            draw.line((x - 3, top + 113, x + 3, top + 113), fill=RULE)

    draw.text((34, 548), "48 FRAMES  /  16 FPS  /  64 × 64 RGB PER CLIP", font=eyebrow, fill=MUTED)
    draw.text((746, 548), f"FRAME {time + 1:02d} / {frames.shape[1]:02d}",
              font=eyebrow, fill=ACCENT, anchor="ra")
    draw.line((34, 575, 746, 575), fill=RULE, width=2)
    draw.line((34, 575, 34 + int((time + 1) / frames.shape[1] * 712), 575), fill=ACCENT, width=2)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arrays", type=Path)
    parser.add_argument("output", type=Path, help="Output basename without .gif or .png")
    args = parser.parse_args()
    with np.load(args.arrays) as data:
        frames, names = data["frames"], data["names"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    images = [draw_frame(frames, names, time) for time in range(frames.shape[1])]
    palette_sheet = Image.new("RGB", (CANVAS[0] * 2, CANVAS[1] * 2))
    for i, time in enumerate((2, 15, 28, 41)):
        palette_sheet.paste(images[time], ((i % 2) * CANVAS[0], (i // 2) * CANVAS[1]))
    palette = palette_sheet.quantize(colors=160, method=Image.Quantize.FASTOCTREE)
    quantized = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    quantized[0].save(args.output.with_suffix(".gif"), save_all=True, append_images=quantized[1:],
                      duration=[60, 60, 60, 70] * 12, loop=0, optimize=False)
    images[13].save(args.output.with_suffix(".png"), optimize=True)


if __name__ == "__main__":
    main()
