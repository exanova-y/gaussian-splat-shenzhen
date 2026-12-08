#!/usr/bin/env bash
# Full 1080p video, same settings as work/hd-0-5 (the 5 s run).
# Resumable: rerun this script after a reboot or crash. Each stage leaves
# $W/.done-<stage> when finished and is skipped next time; registration caches
# matches and per-focal mapper results; training resumes from its latest
# checkpoint (saved every 2000 steps). Progress: $W/progress.log, details: $W/*.log.
set -euo pipefail
cd "$(dirname "$0")/.."
V="/home/adiabaticgarden/Downloads/Huaqiangbei (华强北) electronic district Shenzhen, China - 360 view street walk.  May 2025_1080p.mp4"
W=work/hd-full
RUN=$W/runs/hd-full/splatfacto/main
mkdir -p $W
exec 9>$W/.lock
flock -n 9 || { echo "already running"; exit 1; }
exec >>$W/progress.log 2>&1
say() { echo "[$(date '+%F %T')] $*"; }

stage() {  # stage NAME CMD... : run unless already done
  local name=$1; shift
  if [[ -e $W/.done-$name ]]; then say "$name: done earlier, skipping"; return; fi
  say "$name: start"
  "$@" >>$W/$name.log 2>&1
  touch $W/.done-$name
  say "$name: done"
}

# Sampling is ~20 min and not resumable mid-way; an unfinished pass starts over.
[[ -e $W/.done-sampling ]] || rm -rf $W/images
stage sampling uv run python -I stages/sampling.py "$V" $W/images --seconds 423 --fps 10
stage registration uv run python -I stages/registration.py $W --focals 750 900 1050 1250
stage training uv run python -I stages/training.py $RUN 15000 -- \
  --data $W/ns --output-dir $W/runs --experiment-name hd-full --timestamp main \
  --vis viewer+tensorboard --viewer.quit-on-train-completion True --viewer.websocket-port 7007 \
  --pipeline.model.camera-optimizer.mode SO3xR3 \
  --pipeline.model.use-bilateral-grid True --pipeline.model.use-scale-regularization True \
  --pipeline.model.cull-alpha-thresh 0.005 --pipeline.model.densify-grad-thresh 0.0005 \
  --pipeline.model.stop-split-at 10000 --optimizers.bilateral-grid.optimizer.lr 0.005
stage exporting uv run python -I stages/exporting.py gaussian-splat \
  --load-config $RUN/config.yml --output-dir $W/export
say "all done -> $W/export/splat.ply"
