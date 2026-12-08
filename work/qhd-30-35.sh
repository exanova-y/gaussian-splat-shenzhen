#!/usr/bin/env bash
# 30-35 s of the 1440p walking-street video, hd-full's stages and training flags.
# (0-5 s fails the solve: fade-in, burned-in caption, crowded crossing, little parallax.)
# Focal sweep is hd-full's (750-1250 px at 1920 wide) scaled to 2560 wide, widened
# both ways because this camera's lens is unknown. Resumable like hd-full.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
V="/home/adiabaticgarden/Downloads/videoplayback (1).webm"
W=work/qhd-30-35
RUN=$W/runs/qhd-30-35/splatfacto/main
mkdir -p $W
exec 9>$W/.lock
flock -n 9 || { echo "already running"; exit 1; }
exec >>$W/progress.log 2>&1
say() { echo "[$(date '+%F %T')] $*"; }
stage() {
  local name=$1; shift
  if [[ -e $W/.done-$name ]]; then say "$name: done earlier, skipping"; return; fi
  say "$name: start"
  "$@" >>$W/$name.log 2>&1
  touch $W/.done-$name
  say "$name: done"
}
[[ -e $W/.done-sampling ]] || rm -rf $W/images
stage sampling uv run python -I stages/sampling.py "$V" $W/images --start 30 --seconds 5 --fps 10
stage registration uv run python -I stages/registration.py $W --focals 900 1200 1500 1900 2400
stage training uv run python -I stages/training.py $RUN 15000 -- \
  --data $W/ns --output-dir $W/runs --experiment-name qhd-30-35 --timestamp main \
  --vis tensorboard \
  --pipeline.model.camera-optimizer.mode SO3xR3 \
  --pipeline.model.use-bilateral-grid True --pipeline.model.use-scale-regularization True \
  --pipeline.model.cull-alpha-thresh 0.005 --pipeline.model.densify-grad-thresh 0.0005 \
  --pipeline.model.stop-split-at 10000 --optimizers.bilateral-grid.optimizer.lr 0.005
stage exporting uv run python -I stages/exporting.py gaussian-splat \
  --load-config $RUN/config.yml --output-dir $W/export
say "all done -> $W/export/splat.ply"
