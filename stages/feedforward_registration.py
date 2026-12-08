"""Stage 2 (alternative): camera poses from one feed-forward pass instead of COLMAP.

Usage: uv run --with einops --with safetensors --with huggingface_hub [--with hydra-core --with roma] \
    python -I stages/feedforward_registration.py WORK_DIR REPO [--model vggt] [--conf-pct 50]

--model vggt:    REPO is a clone of facebookresearch/vggt (VGGT-1B).
--model vggttt:  REPO is a clone of nv-dvl/vgg-ttt (VGG-T³, CVPR'26): VGGT with its global
                 softmax attention replaced by a linear test-time-training layer, same OpenCV
                 camera outputs. Needs the bracketed --with packages too. Its requirements pin
                 torch 2.7.1 (cu126, no aarch64 wheel), so it goes on sys.path, not installed;
                 the code uses only stock torch and runs on 2.14+.

WORK_DIR/ns/images holds the frames (1-based names, as registration.py lays them
out). Writes WORK_DIR/ns/transforms.json and ns/sparse_pc.ply for splatfacto.

Why not the repos' COLMAP exporters: they write through pycolmap, which has no
aarch64 wheel. nerfstudio needs only poses, intrinsics and seed points, so we
write its transforms.json directly. Both checkpoints are non-commercial
(VGGT-1B-Commercial is gated); this is a research comparison.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SEED_POINTS = 200_000  # splatfacto's initial Gaussians; COLMAP's sparse cloud was ~20k


def predict_vggt(paths: list[str]):
    """-> images [S,3,h,w], world-to-camera [S,3,4], intrinsics [S,3,3], depth [S,h,w,1], conf [S,h,w]"""
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    images = load_and_preprocess_images(paths, mode="crop").cuda()
    model = VGGT.from_pretrained("facebook/VGGT-1B").cuda().eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(images)
    extr, intr = pose_encoding_to_extri_intri(out["pose_enc"], images.shape[-2:])
    return images, extr[0], intr[0], out["depth"][0], out["depth_conf"][0]


def predict_vggttt(paths: list[str]):
    """Same outputs as predict_vggt. infer() returns camera-to-world; invert it back."""
    from vggttt.nets.vggt.img import load_and_preprocess_images
    from vggttt.nets.vggt.models.vggt import VGGT

    images = load_and_preprocess_images(paths, mode="crop").cuda()
    model = VGGT.from_pretrained("nvidia/vgg-ttt").cuda().eval()
    out = model.infer(images)  # handles inference mode, autocast and its own TTT gradients
    extr = torch.linalg.inv(out["pose"].double())[:, :3, :]
    return images, extr, out["intrinsics"], out["depth"], out["conf"]


PREDICT = {"vggt": predict_vggt, "vggttt": predict_vggttt}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("repo", type=Path)
    p.add_argument("--model", choices=sorted(PREDICT), default="vggt")
    p.add_argument("--conf-pct", type=float, default=50, help="drop depth below this confidence percentile")
    a = p.parse_args()
    sys.path.insert(0, str(a.repo))  # -I ignores PYTHONPATH; neither model is installed as a wheel

    ns = a.work / "ns"
    paths = sorted((ns / "images").glob("frame_*.png"))
    W, H = Image.open(paths[0]).size
    # "crop" mode: width 518, height rounded to a multiple of 14 (2560x1440 -> 518x294,
    # under 1% aspect stretch), so intrinsics scale back per axis.
    images, *preds = PREDICT[a.model]([str(q) for q in paths])
    extr, intr, depth, conf = (t.float().cpu().numpy() for t in preds)
    h, w = images.shape[-2:]

    frames = []
    for path, E in zip(paths, extr):
        c2w = np.eye(4)
        c2w[:3, :3] = E[:, :3].T
        c2w[:3, 3] = -E[:, :3].T @ E[:, 3]
        c2w[:3, 1:3] *= -1  # OpenCV (y down, z forward) -> OpenGL (y up, z back)
        frames.append({"file_path": f"images/{path.name}", "transform_matrix": c2w.tolist()})
    fx = float(np.median(intr[:, 0, 0])) * W / w
    fy = float(np.median(intr[:, 1, 1])) * H / h

    points = unproject(depth[..., 0], extr, intr).reshape(-1, 3)
    colors = (images.permute(0, 2, 3, 1).float().cpu().numpy().reshape(-1, 3) * 255).astype(np.uint8)
    keep = (conf.reshape(-1) > np.percentile(conf, a.conf_pct)) & np.isfinite(points).all(1)
    idx = np.flatnonzero(keep)
    idx = np.random.default_rng(0).choice(idx, min(SEED_POINTS, idx.size), replace=False)
    write_ply(ns / "sparse_pc.ply", points[idx], colors[idx])

    (ns / "transforms.json").write_text(json.dumps({
        "w": W, "h": H, "fl_x": fx, "fl_y": fy, "cx": W / 2, "cy": H / 2,
        "camera_model": "OPENCV", "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
        "frames": frames, "ply_file_path": "sparse_pc.ply",
    }, indent=2))  # fmt: skip
    print(f"{a.model}: {len(frames)} poses, f = {fx:.1f} x {fy:.1f} px, {idx.size} seed points")


def unproject(depth: np.ndarray, extr: np.ndarray, intr: np.ndarray) -> np.ndarray:
    """Depth [S,h,w] -> world points [S,h,w,3], with OpenCV world-to-camera extrinsics."""
    S, h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.empty((S, h, w, 3), np.float32)
    for i in range(S):
        K, R, t = intr[i], extr[i, :, :3], extr[i, :, 3]
        cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) * depth[i, ..., None]
        out[i] = (cam - t) @ R  # R^T (x_cam - t), row-vector form
    return out


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    row = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data = np.empty(len(xyz), row)
    data["x"], data["y"], data["z"] = xyz.T
    data["red"], data["green"], data["blue"] = rgb.T
    props = [("x", "float"), ("y", "float"), ("z", "float"), ("red", "uchar"), ("green", "uchar"), ("blue", "uchar")]
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
    header += "".join(f"property {t} {n}\n" for n, t in props) + "end_header\n"
    path.write_bytes(header.encode() + data.tobytes())


if __name__ == "__main__":
    main()
