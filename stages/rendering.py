"""Stage 4: render an exported 3DGS .ply with gsplat, for README stills.

Usage: uv run python -I stages/rendering.py SPLAT.ply OUT_DIR

nerfstudio's 'up' orientation turns the mean camera up to +z, so a camera on +z
looking down gives the plan (map) view.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from gsplat import rasterization
from PIL import Image


def read_ply(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode().splitlines()
    n = next(int(h.split()[2]) for h in header if h.startswith("element vertex"))
    names = [h.split()[2] for h in header if h.startswith("property float")]
    data = np.frombuffer(raw, dtype="<f4", count=n * len(names), offset=end).reshape(
        n, -1
    )
    return {k: data[:, i] for i, k in enumerate(names)}


def to_gpu(p: dict[str, np.ndarray]):
    def t(*keys):
        return torch.tensor(np.stack([p[k] for k in keys], 1), device="cuda")

    rest = sorted((k for k in p if k.startswith("f_rest_")), key=lambda k: int(k[7:]))
    sh0 = t("f_dc_0", "f_dc_1", "f_dc_2")[:, None]
    # ply stores f_rest channel-major (all R, then G, then B); gsplat wants [N, K, 3].
    shn = t(*rest).reshape(len(sh0), 3, -1).transpose(1, 2) if rest else sh0[:, :0]
    return {
        "means": t("x", "y", "z"),
        "quats": t("rot_0", "rot_1", "rot_2", "rot_3"),
        "scales": t("scale_0", "scale_1", "scale_2").exp(),
        "opacities": torch.sigmoid(t("opacity")[:, 0]),
        "colors": torch.cat([sh0, shn], 1),
        "sh_degree": int(math.isqrt(shn.shape[1] + 1) - 1),
    }


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> torch.Tensor:
    """World-to-camera matrix in OpenCV convention (x right, y down, z forward)."""
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, -R @ eye
    return torch.tensor(M, dtype=torch.float32, device="cuda")


def render(
    g: dict, viewmat: torch.Tensor, w: int, h: int, fov_deg: float
) -> Image.Image:
    f = 0.5 * w / math.tan(math.radians(fov_deg) / 2)
    K = torch.tensor([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], device="cuda")
    img, _, _ = rasterization(
        g["means"],
        g["quats"],
        g["scales"],
        g["opacities"],
        g["colors"],
        viewmat[None],
        K[None],
        w,
        h,
        sh_degree=g["sh_degree"],
        backgrounds=torch.ones(1, 3, device="cuda"),
    )
    return Image.fromarray((img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ply", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    g = to_gpu(read_ply(a.ply))
    xyz = g["means"].cpu().numpy()
    # Robust extent: floaters far from the street would otherwise set the zoom.
    lo, hi = np.percentile(xyz, 2, 0), np.percentile(xyz, 98, 0)
    c = (lo + hi) / 2
    span = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    print(f"{len(xyz)} gaussians, extent {hi - lo}")
    z = np.array([0, 0, 1.0])
    plan = look_at(c + z * span * 1.1, c, np.array([0, 1.0, 0]))
    render(g, plan, 1600, 1600, 50).save(a.out / "plan.png")
    oblique = look_at(c + np.array([0, -span, span * 0.7]), c, z)
    render(g, oblique, 1600, 900, 60).save(a.out / "oblique.png")
    eye = c + np.array([0, 0, -0.15 * (hi[2] - lo[2])])
    street = look_at(eye, eye + np.array([0, 1.0, 0]), z)
    render(g, street, 1280, 720, 90).save(a.out / "street.png")
    print(f"wrote plan, oblique, street -> {a.out}")


if __name__ == "__main__":
    main()
