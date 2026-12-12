"""Hand-made tomogram store entries for Gate 11: five particle classes and a filament class, very uneven counts,
two levels of one tomogram (10 A/px and 12.5 A/px) with the same objects in the same order."""
from pathlib import Path

import numpy as np

DIAM = np.array([80.0, 120.0, 160.0, 240.0, 120.0, 250.0])  # A; class 5 = filament
COUNTS = (200, 60, 20, 5, 40)
HELDOUT = 4
C = len(DIAM)


class Row:
    def __init__(self, number, kind="particle"):
        self.number, self.name, self.kind, self.diameter_ang = number, f"c{number}", kind, float(DIAM[number - 1])


TABLE = [Row(i + 1, "filament" if i == 5 else "particle") for i in range(C)]


def write_entry(root: Path, tomo: str, level: int, apix: float, pts_ang, cls, shape, available, segs=None, seed=0):
    from tomocpt.dataManager.metadata import ChunkMeta
    from tomocpt.dataManager.tomostore import open_store_dir, write_store_entry

    rng = np.random.default_rng(seed)
    vol = rng.normal(size=shape).astype(np.float32)
    d = DIAM / apix
    pts = np.concatenate([pts_ang / apix, cls[:, None], d[cls][:, None]], axis=1).astype(np.float32)
    meta = ChunkMeta(tomo_name=f"{tomo}.mrc", dataset_id=0, level=level, scale_index=0, apix_native=10.0, apix_work=apix,
                     class_available=[bool(a) for a in available], class_d_vox=d.tolist())
    return open_store_dir(write_store_entry(Path(root) / f"{tomo}__L{level}s0", vol, pts,
                                            segs if segs is not None else np.zeros((0, 8), np.float32), None, meta,
                                            drop_p=0.0, chunk_size=64, chunk_stride=32))


def write_stores(root: Path, n_tomos: int = 2, seed: int = 0):
    """``n_tomos`` tomograms x 2 levels; class 0 is not available at the coarse level."""
    rng = np.random.default_rng(seed)
    out = []
    for t in range(n_tomos):
        cls = np.concatenate([np.full(n, c) for c, n in enumerate(COUNTS)]).astype(np.int64)
        cls = cls[rng.permutation(len(cls))]
        ext = np.array([960.0, 1600.0, 1600.0])
        pts = rng.uniform(0, 1, (len(cls), 3)) * (ext - 1)
        for level, apix in enumerate((10.0, 12.5)):
            shape = tuple(int(e / apix) for e in ext)
            out.append(write_entry(root, f"T{t}", level, apix, pts, cls, shape,
                                   [level == 0] + [True] * (C - 1), seed=10 * t + level))
    return out
