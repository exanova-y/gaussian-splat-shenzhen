"""Stage 3b: export a trained splatfacto run to a standard 3DGS .ply.

Usage: uv run python -I stages/exporting.py gaussian-splat --load-config CONFIG --output-dir OUT

Same arguments as ns-export. nerfstudio imports pymeshlab at module load for its
mesh exporters; pymeshlab has no aarch64 wheel, and the gaussian-splat path
never calls it, so an empty stand-in module is enough.
"""

import sys
import types

sys.modules.setdefault("pymeshlab", types.ModuleType("pymeshlab"))

import torch

# torch >= 2.6 loads weights_only by default; nerfstudio 1.1.5 checkpoints pickle
# numpy scalars. Only our own training runs pass through here, so full unpickling is safe.
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{"weights_only": False, **k})

from nerfstudio.scripts.exporter import entrypoint

if __name__ == "__main__":
    entrypoint()
