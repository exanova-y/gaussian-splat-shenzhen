"""Stage 2: structure-from-motion with a focal-length prior sweep.

Usage: uv run python -I stages/registration.py WORK_DIR [--focals 250 300 350 420]

WORK_DIR holds images/ from stage 1. Writes WORK_DIR/ns (nerfstudio dataset).

Why a sweep: the video has no EXIF, so COLMAP guesses f = 1.2 * width (a ~45 deg
lens). This footage is ~93 deg wide-angle; from the wrong guess the mapper
registers 2 of 180 frames. A free OPENCV model also lets fx and fy diverge
(961 vs 207 px), so SIMPLE_RADIAL pins square pixels.
"""

import argparse
import shutil
import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SIMPLE_RADIAL = 2


def run(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def extract_and_match(work: Path) -> Path:
    """SIFT + sequential matching with the exact flags ns-process-data passes.

    Called directly rather than through ns-process-data, which also runs a full
    mapper whose result we discard (hours on a 4k-frame video). The matched
    database is cached as WORK/matched.db so a restart resumes at the sweep.
    """
    cached = work / "matched.db"
    if cached.exists():
        return cached
    ns_images, colmap = work / "ns" / "images", work / "ns" / "colmap"
    shutil.rmtree(colmap, ignore_errors=True)
    shutil.rmtree(ns_images, ignore_errors=True)
    ns_images.mkdir(parents=True)
    colmap.mkdir(parents=True)
    # ns-process-data renames to 1-based frame_NNNNN; hardlinks keep those bytes free.
    for i, src in enumerate(sorted((work / "images").glob("frame_*.png")), 1):
        (ns_images / f"frame_{i:05d}.png").hardlink_to(src)
    db = colmap / "database.db"
    run(
        "colmap", "feature_extractor", "--database_path", str(db),
        "--image_path", str(ns_images), "--ImageReader.single_camera", "1",
        "--ImageReader.camera_model", "OPENCV", "--SiftExtraction.use_gpu", "0",
    )  # fmt: skip
    run("colmap", "sequential_matcher", "--database_path", str(db), "--SiftMatching.use_gpu", "0")  # fmt: skip
    shutil.copy(db, cached.with_suffix(".tmp"))
    cached.with_suffix(".tmp").rename(cached)
    return cached


def map_with_prior(
    db: Path, images: Path, out: Path, focal: float
) -> tuple[int, float, Path | None]:
    """Returns (registered images, refined focal, model dir) of the largest sub-model.

    OUT/mapped marks a finished mapper, so a restarted sweep skips that prior.
    """
    if (out / "mapped").exists():
        return pick_largest(out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    local = out / "db.db"
    shutil.copy(db, local)
    with sqlite3.connect(local) as con:
        w, h = con.execute("select width, height from cameras").fetchone()
        params = np.array([focal, w / 2, h / 2, 0.0], dtype=np.float64)
        con.execute(
            "update cameras set model=?, params=?, prior_focal_length=1",
            (SIMPLE_RADIAL, params.tobytes()),
        )
    # A prior with no good initial pair makes the mapper exit 1 with no model. That
    # is a result of the sweep (0 registered), not a failure of it: the other priors may hold.
    try:
        run(
            "colmap",
            "mapper",
            "--database_path",
            str(local),
            "--image_path",
            str(images),
            "--output_path",
            str(out),
        )
    except subprocess.CalledProcessError:
        pass
    (out / "mapped").touch()
    return pick_largest(out)


def pick_largest(out: Path) -> tuple[int, float, Path | None]:
    best: tuple[int, float, Path | None] = (0, 0.0, None)
    for model in sorted(p for p in out.iterdir() if p.is_dir()):
        run(
            "colmap",
            "model_converter",
            "--input_path",
            str(model),
            "--output_path",
            str(model),
            "--output_type",
            "TXT",
        )
        n = sum(1 for _ in images_txt_rows(model / "images.txt"))
        cam = cam_row(model / "cameras.txt")
        w, f = int(cam[2]), float(cam[4])
        # A plausible focal stays within 0.3x-3x of width; the failed runs blew up to 1000-4000 px.
        if n > best[0] and 0.3 * w < f < 3 * w:
            best = (n, f, model)
    return best


def images_txt_rows(path: Path):
    rows = [ln for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    return rows[::2]  # each image has a pose line followed by a 2D-points line


def cam_row(path: Path) -> list[str]:
    return next(
        ln for ln in path.read_text().splitlines() if ln and not ln.startswith("#")
    ).split()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("--focals", type=float, nargs="+", default=[250, 300, 350, 420])
    a = p.parse_args()
    db = extract_and_match(a.work)
    sweep = a.work / "sweep"
    with ThreadPoolExecutor() as pool:
        results = list(
            pool.map(
                lambda f: (
                    f,
                    *map_with_prior(
                        db, a.work / "ns" / "images", sweep / f"f{int(f)}", f
                    ),
                ),
                a.focals,
            )
        )
    for f, n, fr, m in results:
        print(f"prior {f:>5.0f} px -> {n} registered, refined f = {fr:.1f}, {m}")
    f, n, fr, model = max(results, key=lambda r: r[1])
    if model is None:
        raise SystemExit("no plausible reconstruction; widen --focals")
    sparse = a.work / "ns" / "colmap" / "sparse"
    shutil.rmtree(sparse, ignore_errors=True)
    shutil.copytree(model, sparse / "0")
    shutil.copy(model.parent / "db.db", a.work / "ns" / "colmap" / "database.db")
    (a.work / "ns" / "transforms.json").unlink(missing_ok=True)
    run(
        "ns-process-data",
        "images",
        "--data",
        str(a.work / "images"),
        "--output-dir",
        str(a.work / "ns"),
        "--skip-colmap",
        "--skip-image-processing",
        "--colmap-model-path",
        "colmap/sparse/0",
    )
    print(f"chose prior {f:.0f} px: {n} images, f = {fr:.1f} px")


if __name__ == "__main__":
    main()
