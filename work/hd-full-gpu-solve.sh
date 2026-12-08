#!/usr/bin/env bash
# GPU race against the CPU f750 mapper: COLMAP's global mapper (GLOMAP), built from
# source with CUDA + cuDSS in ~/opt/gpu-sfm, on a copy of the cached matches.
# Same camera prior as registration.py: one SIMPLE_RADIAL camera at f = 724 px
# (where every prior in the 5 s sweep converged). Log: $OUT/solve.log.
set -euo pipefail
cd "$(dirname "$0")/.."
W=work/hd-full
OUT=$W/gpu-solve
COLMAP=$HOME/opt/gpu-sfm/bin/colmap
mkdir -p $OUT
cp $W/matched.db $OUT/db.db
uv run python -I - $OUT/db.db <<'EOF'
import sqlite3, sys
import numpy as np
with sqlite3.connect(sys.argv[1]) as con:
    w, h = con.execute("select width, height from cameras").fetchone()
    params = np.array([724.0, w / 2, h / 2, 0.0], dtype=np.float64)
    con.execute("update cameras set model=2, params=?, prior_focal_length=1", (params.tobytes(),))
EOF
# GB10 shares RAM with the GPU, and CUDA counts only truly free memory: with tens of
# GB of page cache (the 9.7 GB db copies), cudaSetDevice failed with "out of memory".
uv run python -I -c "
import os, sys
for p in sys.argv[1:]:
    fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
" $W/matched.db $OUT/db.db $W/sweep/*/db.db
echo "[$(date '+%F %T')] global_mapper start" >> $OUT/solve.log
$COLMAP global_mapper --database_path $OUT/db.db --image_path $W/ns/images \
  --output_path $OUT >> $OUT/solve.log 2>&1
echo "[$(date '+%F %T')] global_mapper done" >> $OUT/solve.log
touch $OUT/mapped
