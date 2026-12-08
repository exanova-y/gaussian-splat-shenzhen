#!/usr/bin/env bash
# qhd-30-35 with VGGT camera poses (feedforward_registration.py) instead of COLMAP;
# same frames (hardlinked from qhd-30-35) and training flags, for a side-by-side.
set -euo pipefail
cd "$(dirname "$0")/.."
V="/home/adiabaticgarden/Downloads/videoplayback (1).webm"
W=work/qhd-30-35-vggt
RUN=$W/runs/qhd-30-35-vggt/splatfacto/main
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
[[ -e $W/.done-sampling ]] || ln -f work/qhd-30-35/images/*.png $W/images/
touch $W/.done-sampling
stage registration uv run --with einops --with safetensors --with huggingface_hub \
  python -I stages/feedforward_registration.py $W $HOME/opt/src/vggt
stage training uv run python -I stages/training.py $RUN 15000 -- \
  --data $W/ns --output-dir $W/runs --experiment-name qhd-30-35-vggt --timestamp main \
  --vis tensorboard \
  --pipeline.model.camera-optimizer.mode SO3xR3 \
  --pipeline.model.use-bilateral-grid True --pipeline.model.use-scale-regularization True \
  --pipeline.model.cull-alpha-thresh 0.005 --pipeline.model.densify-grad-thresh 0.0005 \
  --pipeline.model.stop-split-at 10000 --optimizers.bilateral-grid.optimizer.lr 0.005
stage exporting uv run python -I stages/exporting.py gaussian-splat \
  --load-config $RUN/config.yml --output-dir $W/export
say "all done -> $W/export/splat.ply"
