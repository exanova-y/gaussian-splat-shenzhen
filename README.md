# gaussian-splat-shenzhen

Gaussian splats of Huaqiangbei walking street (华强北, Shenzhen) trained from
street-walk videos with nerfstudio's splatfacto, on an NVIDIA GB10 (aarch64).
Camera poses come from COLMAP or, where COLMAP fails, from a feed-forward model
(VGGT or VGG-T³). Split out of the `shenzhen-simulator` walking-street game.

## Files

```
.
├── pyproject.toml / uv.lock     # uv env: nerfstudio + CUDA 13 torch (cu130 index, aarch64)
├── acoustic_emission.py         # record the machine's fan / coil whine while it trains
├── stages/
│   ├── sampling.py              # 1: sharpest frame per 1/fps window of a video
│   ├── registration.py          # 2: COLMAP SfM with a focal-length prior sweep
│   ├── feedforward_registration.py  # 2 alt: poses from one VGGT / VGG-T³ pass
│   ├── training.py              # 3a: splatfacto, resumes from its latest checkpoint
│   ├── exporting.py             # 3b: trained run -> standard 3DGS .ply
│   └── rendering.py             # 4: render a .ply with gsplat for stills
└── work/                        # run data (git-ignored) and one resumable script per run
    ├── hd-full.sh               # whole 1080p video, 4,225 frames
    ├── hd-full-gpu-solve.sh     # its GPU global_mapper camera solve
    ├── qhd-0-5.sh               # 1440p video 0-5 s, COLMAP (fails: no initial pair)
    ├── qhd-30-35.sh             # 1440p video 30-35 s, COLMAP
    ├── qhd-30-35-vggt.sh        # same frames, VGGT poses
    ├── qhd-0-5-vggt.sh          # 1440p 2.2-5 s crossing (COLMAP fails), VGGT poses
    └── qhd-0-5-vggttt.sh        # same frames, VGG-T³ poses
```

## Run

```sh
uv sync
work/qhd-30-35.sh        # -> work/qhd-30-35/export/splat.ply; progress in work/qhd-30-35/progress.log
uv run python -I stages/rendering.py work/qhd-30-35/export/splat.ply out/
```

Each script is resumable: rerun it after a crash and finished stages are skipped.
The scripts point at source videos by absolute path; edit `V=` for your copy.

Feed-forward poses need the model repo cloned (not installed: its torch pins
have no aarch64 wheel) and a few extra packages at run time:

```sh
git clone https://github.com/facebookresearch/vggt ~/opt/src/vggt
git clone https://github.com/nv-dvl/vgg-ttt ~/opt/src/vgg-ttt
work/qhd-0-5-vggt.sh
work/qhd-0-5-vggttt.sh
```

Both checkpoints (VGGT-1B, VGG-T³) are non-commercial.

## Results so far

- 1440p 30-35 s, 50 frames: COLMAP and VGGT poses agree to 0.15° (median);
  the COLMAP-posed splat is sharper on distant facades.
- 1440p 0-5 s crossing: COLMAP finds no initial pair; VGGT gives a smooth path,
  VGG-T³ a noisier one (up to 6.9° heading change between frames 0.1 s apart).
- Whole 1080p video (4,225 frames, 15k steps): layout and large signs come
  through, detail is blurred (each frame seen ~3.5 times in training).
