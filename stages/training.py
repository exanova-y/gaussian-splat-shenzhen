"""Stage 3a: splatfacto training that resumes from its own latest checkpoint.

Usage: uv run python -I stages/training.py RUN_DIR TOTAL_STEPS -- [ns-train splatfacto args]

RUN_DIR is the fixed run folder (OUTPUT/EXPERIMENT/splatfacto/TIMESTAMP). If it
holds a checkpoint, training continues from it. nerfstudio counts
--max-num-iterations from the resumed step, not from zero, so we pass only the
steps still missing; otherwise a resume at 8k of 15k would train to 23k.
"""

import re
import sys
import types
from pathlib import Path

sys.modules.setdefault("pymeshlab", types.ModuleType("pymeshlab"))

import torch

# Same shim as exporting.py: nerfstudio 1.1.5 checkpoints pickle numpy scalars,
# which torch >= 2.6 refuses under weights_only. Only our own runs load here.
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{"weights_only": False, **k})

from nerfstudio.scripts.train import entrypoint


def latest_step(models: Path) -> int | None:
    steps = [
        int(m[1])
        for p in models.glob("step-*.ckpt")
        if (m := re.search(r"step-(\d+)", p.name))
    ]
    return max(steps, default=None)


if __name__ == "__main__":
    run_dir, total, rest = (
        Path(sys.argv[1]),
        int(sys.argv[2]),
        sys.argv[sys.argv.index("--") + 1 :],
    )
    models = run_dir / "nerfstudio_models"
    done = latest_step(models)
    remaining = total if done is None else total - (done + 1)
    if remaining <= 0:
        print(f"already trained to step {done}")
        sys.exit(0)
    resume = [] if done is None else ["--load-dir", str(models)]
    print(
        f"resuming after step {done}, {remaining} steps left"
        if done is not None
        else f"fresh run, {total} steps"
    )
    sys.argv = [
        "ns-train",
        "splatfacto",
        *rest,
        "--max-num-iterations",
        str(remaining),
        *resume,
    ]
    entrypoint()
