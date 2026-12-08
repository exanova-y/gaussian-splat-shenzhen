"""Stage 1: sample sharp keyframes from the walking-street video.

Usage: uv run python -I stages/sampling.py VIDEO OUT_DIR [--seconds 30] [--fps 6]
"""

import argparse
from pathlib import Path

import av
import numpy as np
from PIL import Image


def focus_measure(gray: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian. Motion blur flattens edges and lowers it."""
    g = gray.astype(np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def sample(video: Path, out: Path, seconds: float, fps: float, start: float) -> int:
    """Keep the sharpest frame in each 1/fps window.

    A handheld walk at 30 fps has many smeared frames; picking the best of each
    window instead of every k-th frame gives SIFT cleaner corners for COLMAP.
    """
    out.mkdir(parents=True, exist_ok=True)
    window = 1.0 / fps
    best: tuple[float, Image.Image] | None = None
    slot, kept = 0, 0
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if start > 0:
            container.seek(int(start / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            t = float(frame.pts * stream.time_base) - start
            if t < 0:
                continue
            if t >= seconds:
                break
            idx = int(t // window)
            if idx != slot and best is not None:
                best[1].save(out / f"frame_{kept:05d}.png")
                kept, best = kept + 1, None
            slot = idx
            img = frame.to_image()
            score = focus_measure(np.asarray(img.convert("L")))
            if best is None or score > best[0]:
                best = (score, img)
    if best is not None:
        best[1].save(out / f"frame_{kept:05d}.png")
        kept += 1
    return kept


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--fps", type=float, default=6.0)
    a = p.parse_args()
    n = sample(a.video, a.out, a.seconds, a.fps, a.start)
    print(f"kept {n} frames -> {a.out}")


if __name__ == "__main__":
    main()
