#!/usr/bin/env bash
# 0-5 s crosswalk clip (COLMAP finds no initial pair) with VGG-T³ poses (vs qhd-0-5-vggt). Frames 0-21 are the
# fade from black (mean brightness still rising; it levels at 103-110 from frame 22), so only
# frames 22-49 are used.
set -euo pipefail
cd "$(dirname "$0")/.."
V="/home/adiabaticgarden/Downloads/videoplayback (1).webm"
W=work/qhd-0-5-vggttt
RUN=$W/runs/qhd-0-5-vggttt/splatfacto/main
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
if [[ ! -e $W/.done-sampling ]]; then
  mkdir -p $W/images $W/ns/images; i=1
  for n in $(seq 22 49); do
    f=$(printf "frame_%05d.png" $n); ln -f work/qhd-0-5/images/$f $W/images/$f
    ln -f work/qhd-0-5/images/$f $W/ns/images/$(printf "frame_%05d.png" $i); i=$((i+1))
  done
fi
touch $W/.done-sampling
stage registration uv run --with einops --with safetensors --with huggingface_hub --with hydra-core --with roma \
  python -I stages/feedforward_registration.py $W $HOME/opt/src/vgg-ttt --model vggttt
stage training uv run python -I stages/training.py $RUN 15000 -- \
  --data $W/ns --output-dir $W/runs --experiment-name qhd-0-5-vggttt --timestamp main \
  --vis tensorboard \
  --pipeline.model.camera-optimizer.mode SO3xR3 \
  --pipeline.model.use-bilateral-grid True --pipeline.model.use-scale-regularization True \
  --pipeline.model.cull-alpha-thresh 0.005 --pipeline.model.densify-grad-thresh 0.0005 \
  --pipeline.model.stop-split-at 10000 --optimizers.bilateral-grid.optimizer.lr 0.005
stage exporting uv run python -I stages/exporting.py gaussian-splat \
  --load-config $RUN/config.yml --output-dir $W/export
say "all done -> $W/export/splat.ply"
