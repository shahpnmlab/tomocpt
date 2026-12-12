"""G11-C17: eight shapes of similar size in noise, two held out. The trained embedding must separate the held-out
shapes better than random init, without collapse. Measured for seeds 0 and 1: README.md."""
import json

import numpy as np
import pytest
import torch

from utils.tiny import applied_main_config, tiny_main_config

N_SHAPES, HELD, D = 8, (3, 6), 14.0


def _shape(k, rot):
    """Density of shape ``k`` on a 17^3 grid, rotated by ``rot``."""
    ax = np.arange(17) - 8.0
    g = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1) @ rot
    z, y, x = np.abs(g[..., 0]), np.abs(g[..., 1]), np.abs(g[..., 2])
    r, rho = np.linalg.norm(g, axis=-1), np.hypot(g[..., 1], g[..., 2])
    blob = lambda c: np.linalg.norm(g - np.array(c), axis=-1)  # noqa: E731
    return [r < 6, (r < 7) & (r > 4.5), (rho < 2.5) & (z < 7), (np.abs(rho - 5) < 1.7) & (z < 2.2),
            np.minimum(blob([4.5, 0, 0]), blob([-4.5, 0, 0])) < 3, np.maximum(np.maximum(z, y), x) < 4.2,
            (rho < 7) & (z < 2), (np.minimum(np.minimum(np.hypot(z, y), np.hypot(y, x)), np.hypot(z, x)) < 1.6) & (r < 7),
            ][k].astype(np.float32)


def _write(root, tomo, seed):
    from scipy.ndimage import gaussian_filter
    from scipy.spatial.transform import Rotation

    from tomocpt.dataManager.metadata import ChunkMeta
    from tomocpt.dataManager.tomostore import write_store_entry

    rng = np.random.default_rng(seed)
    shape = np.array([72, 144, 144])
    vol, pts = np.zeros(shape, np.float32), []
    for i in range(4000):
        p = rng.integers(9, shape - 9)
        if all(np.linalg.norm(p - q[:3]) > 17 for q in pts):
            k = len(pts) % N_SHAPES
            vol[tuple(slice(a - 8, a + 9) for a in p)] += _shape(k, Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix())
            pts.append([*p, k, D])
    vol = gaussian_filter(vol, 0.7) + rng.normal(0, 0.25, shape)
    vol = ((vol - vol.mean()) / vol.std()).astype(np.float32)
    meta = ChunkMeta(tomo_name=f"{tomo}.mrc", dataset_id=0, level=0, scale_index=0, apix_native=10.0, apix_work=10.0,
                     class_available=[True] * N_SHAPES, class_d_vox=[D] * N_SHAPES)
    write_store_entry(root / f"{tomo}__L0s0", vol, np.array(pts, np.float32), np.zeros((0, 8), np.float32), None, meta,
                      drop_p=0.0, chunk_size=64, chunk_stride=32)


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("seed", [0])
def test_G11_C17_held_out_shapes_separate(tmp_path, seed):
    from tomocpt.dataManager.instance_sampler import EmbeddingData
    from tomocpt.dataManager.metadata import write_chunk_layout
    from tomocpt.defaultConfigs.train_config import RotationMode, TrainingModes
    from tomocpt.labels.multiclass import ClassSpec, class_table_to_json
    from tomocpt.networks.embeddingModel import EmbeddingPretrainModel

    for i in range(8):
        _write(tmp_path / "chunks" / "train", f"T{i}", 100 * seed + i)
    for i in range(3):
        _write(tmp_path / "chunks" / "val", f"V{i}", 100 * seed + 50 + i)
    table = [ClassSpec(k + 1, f"s{k}", 10 * D) for k in range(N_SHAPES)]
    write_chunk_layout(tmp_path / "chunks", {"pipeline_version": 2, "storage": "tomogram", "chunk_size": 64,
                                             "chunk_stride": 32, "class_table": class_table_to_json(table)})
    held = tmp_path / "h.json"
    held.write_text(json.dumps({"heldout": [k + 1 for k in HELD]}))
    cfg = tiny_main_config(tmp_path)
    cfg.prepData.multiclass = True
    cfg.prepData.class_diameters = ",".join(f"{k + 1}:{10 * D}" for k in range(N_SHAPES))
    cfg.prepData.class_names = ",".join(f"{k + 1}:s{k}" for k in range(N_SHAPES))
    t = cfg.train
    t.mode, t.data_pipeline_version, t.network.scale_conditioning = TrainingModes.embedding, 2, True
    t.augmentation.rotation_mode, t.augmentation.flip_p = RotationMode.flips, 0.5
    t.embedding.heldout_species, t.embedding.val_samples, t.embedding.max_instance_repeats = str(held), 96, 1e9
    t.otf.samples_per_epoch = 8 * 600
    with applied_main_config(cfg) as g:
        torch.manual_seed(seed)
        m = EmbeddingPretrainModel(lr=1e-3).cuda()
        data = EmbeddingData(str(tmp_path / "chunks"), batch_size=8, workers_for_data=0, augmentation=g.train.augmentation,
                             scale_cfg=g.train.scale, embedding=g.train.embedding, otf=g.train.otf)
        data.setup()
        cuda = lambda b: data.on_after_batch_transfer({k: v.cuda() for k, v in b.items()}, 0)  # noqa: E731

        def evaluate():
            m.eval()
            with torch.no_grad():
                for i, b in enumerate(data.val_dataloader()):
                    m.collect(cuda(b), i)
            return m.validation_metrics()

        before = evaluate()
        m.train()
        opt = torch.optim.RAdam(m.parameters(), lr=1e-3)
        ratio = []
        for b in data.train_dataloader():
            out = m.compute(cuda(b), torch.default_generator)
            opt.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            m.after_step(out, len(ratio))
            ratio.append(float(out["supcon"] / out["chance"]))
        after = evaluate()
    print("before", before, "after", after, "supcon/chance", np.mean(ratio[-50:]))
    assert np.mean(ratio[-50:]) < 0.85
    assert after["cos"] < 0.8 and after["rank"] > 3
    assert after["knn_heldout"] > before["knn_heldout"] + 0.15
    assert after["knn_trained"] > before["knn_trained"] + 0.15
