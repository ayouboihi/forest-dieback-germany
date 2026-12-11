"""Step 4: stratified pixel sample per region for model training.

For every region, up to N_PER_CLASS forest pixels are drawn per class (no loss, loss 2018, ..., loss 2025).
Saved to data/training/<region>.npz with
  X       (n, T=9, F=14)  Sentinel-2 time series
  y       (n,)            class 0..8
  rc      (n, 2)          row / column in the region grid
  Xpop, ypop              random sample with the true class frequencies (validation)
  counts  (9,)            number of usable forest pixels per class (class priors)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src import config as C
from src.features import CLASSES, load_cube, load_reference, masks_and_labels, reference_path

N_PER_CLASS = 3000
N_POP = 20000
SEED = 42


def build(region: str):
    cube = load_cube(region)
    forest, label = masks_and_labels(load_reference(region))
    complete = np.isfinite(cube).all(axis=(0, 1))       # no missing year
    ok = forest & complete
    rng = np.random.default_rng(SEED)
    picks = []
    counts = {}
    for k in range(len(CLASSES)):
        idx = np.flatnonzero(ok & (label == k))
        counts[CLASSES[k]] = len(idx)
        picks.append(rng.choice(idx, size=min(N_PER_CLASS, len(idx)), replace=False))
    sel = np.concatenate(picks)
    r, c = np.unravel_index(sel, label.shape)
    X = cube[:, :, r, c].transpose(2, 0, 1).astype("float32")
    y = label[r, c].astype("int8")
    # representative random sample (true class frequencies) for honest, population-level validation
    pop = rng.choice(np.flatnonzero(ok), size=min(N_POP, int(ok.sum())), replace=False)
    pr, pc = np.unravel_index(pop, label.shape)
    Xpop = cube[:, :, pr, pc].transpose(2, 0, 1).astype("float32")
    ypop = label[pr, pc].astype("int8")
    out = C.DATA / "training"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{region}.npz", X=X, y=y, rc=np.stack([r, c], 1).astype("int32"),
                        Xpop=Xpop, ypop=ypop, counts=np.array(list(counts.values()), dtype="int64"))
    print(f"{region}: {ok.sum():,} usable forest pixels; per class " +
          ", ".join(f"{k}={v:,}" for k, v in counts.items()) + f" -> sampled {len(y):,}", flush=True)


if __name__ == "__main__":
    for region in sys.argv[1:] or list(C.REGIONS):
        if not C.composite_path(region, C.YEARS[-1]).exists() or not reference_path(region).exists():
            print(f"{region}: inputs missing, skipped")
            continue
        build(region)
