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


# ------------------------------------------------------------------------------------------ 11b
def write_layout(root: Path, n_train: int = 2, n_val: int = 2):
    """A picking-style tomogram store directory (manifest, done file) and a held-out JSON. Returns the JSON path."""
    import json

    from tomocpt.dataManager.chunking import get_chunking_name_done
    from tomocpt.dataManager.metadata import write_chunk_layout
    from tomocpt.labels.multiclass import ClassSpec, class_table_to_json

    root = Path(root)
    write_stores(root / "train", n_train, seed=0)
    write_stores(root / "val", n_val, seed=5)
    table = [ClassSpec(r.number, r.name, r.diameter_ang, r.kind) for r in TABLE]
    write_chunk_layout(root, {"pipeline_version": 2, "storage": "tomogram", "chunk_size": 64, "chunk_stride": 32,
                              "class_table": class_table_to_json(table)})
    Path(get_chunking_name_done(str(root), require_labels=True)).write_text("done")
    held = root / "heldout.json"
    held.write_text(json.dumps({"heldout": [HELDOUT + 1]}))
    return held


def config(tmp_path, held, mode="embedding"):
    """Tiny CPU config of an embedding (or picking) run on the store of :func:`write_layout`."""
    from tomocpt.defaultConfigs.train_config import RotationMode, TrainingModes
    from utils.tiny import tiny_main_config

    cfg = tiny_main_config(tmp_path)
    cfg.prepData.multiclass = True
    cfg.prepData.class_diameters = ",".join(f"{r.number}:{r.diameter_ang}" for r in TABLE)
    cfg.prepData.class_names = ",".join(f"{r.number}:{r.name}" for r in TABLE)
    cfg.prepData.filament_coords = "6:/nowhere"
    t = cfg.train
    t.mode = TrainingModes(mode)
    t.data_pipeline_version = 2
    t.network.scale_conditioning = True
    t.augmentation.rotation_mode = RotationMode.flips
    t.augmentation.flip_p = 0.5
    t.weight_averaging = "none"
    t.otf.samples_per_epoch = 4
    t.embedding.heldout_species = str(held)
    t.embedding.val_samples = 4
    t.embedding.bank_size = 32
    return cfg


def batch(points, B=2, n=64, segments=None, seed=0):
    """A hand-made batch as ``EmbeddingData`` gives it, at 10 A/px with every class available."""
    import torch

    g = torch.Generator().manual_seed(seed)
    return {"input_data": torch.randn(B, 1, n, n, n, generator=g), "points": torch.as_tensor(points, dtype=torch.float32).reshape(-1, 6),
            "segments": torch.zeros(0, 9) if segments is None else segments,
            "class_available": torch.ones(B, C, dtype=torch.bool),
            "class_d_vox": torch.tensor(DIAM / 10.0, dtype=torch.float32).repeat(B, 1),
            "apix_work": torch.full((B, 1), 10.0), "dataset_id": torch.zeros(B, dtype=torch.long),
            "tomogram": torch.arange(B)}
