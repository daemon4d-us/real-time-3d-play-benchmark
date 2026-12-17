"""Episode recordings: the game frame next to what the agent was thinking.

An agent that sets a `thought` string in act() gets it drawn beside every frame
that action produced. Agents without one are recorded as plain gameplay.
"""

from __future__ import annotations

import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PANEL_W = 440
_MARGIN = 12
_FG, _DIM, _BG = (235, 235, 235), (150, 150, 150), (24, 24, 28)


def compose(frame: np.ndarray, header: str, thought: str) -> Image.Image:
    """The frame with a text panel on its right."""
    h, w = frame.shape[:2]
    img = Image.new("RGB", (w + PANEL_W, h), _BG)
    img.paste(Image.fromarray(frame), (0, 0))
    draw, font = ImageDraw.Draw(img), ImageFont.load_default(size=15)
    cols = int((PANEL_W - 2 * _MARGIN) / draw.textlength("n", font=font))
    y = _MARGIN
    for text, color in ((header, _DIM), (thought, _FG)):
        for para in text.split("\n"):
            for line in textwrap.wrap(para, cols) or [""]:
                if y + 18 > h - _MARGIN:
                    draw.text((w + _MARGIN, y), "...", fill=_DIM, font=font)
                    return img
                draw.text((w + _MARGIN, y), line, fill=color, font=font)
                y += 18
        y += 10
    return img


def save(frames: list[tuple[Image.Image, int]], out: str | Path) -> None:
    """Write (image, duration in ms) pairs as a GIF, or as an MP4 if `out` ends in .mp4."""
    out = Path(out)
    if out.suffix.lower() != ".mp4":
        imgs, durations = [f for f, _ in frames], [d for _, d in frames]
        imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=durations, loop=0)
        return
    if shutil.which("ffmpeg") is None:
        raise SystemExit("writing .mp4 needs ffmpeg on PATH; use a .gif name instead")
    fps, (w, h) = 10, frames[0][0].size
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    cmd += ["-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for img, ms in frames:
        proc.stdin.write(img.tobytes() * max(1, round(ms * fps / 1000)))
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
