import json

import numpy as np
import pytest

from gate11 import g11_helpers as H

TRAIN = np.array([True, True, True, True, False, False])


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    return H.write_stores(tmp_path_factory.mktemp("stores"))


def _draw(stores, n=4000, paired_p=0.0, probs=None, **kw):
    from tomocpt.dataManager.instance_sampler import draw_instance_crops, instance_index

    index = instance_index(stores, TRAIN)
    if probs is None:
        probs = TRAIN / TRAIN.sum()
    a = dict(seed=1, epoch=0, rank=0, world_size=1, size=64)
    a.update(kw)
    return index, draw_instance_crops(stores, index, probs, n, paired_p, **a)


def test_G11_C1_read_heldout(tmp_path):
    from tomocpt.dataManager.instance_sampler import read_heldout

    p = tmp_path / "h.json"
    p.write_text(json.dumps({"heldout": [2, 5]}))
    assert read_heldout(p, H.TABLE).tolist() == [False, True, False, False, True, False]
    assert not read_heldout(None, H.TABLE).any()
    p.write_text(json.dumps({"heldout": [77]}))
    with pytest.raises(ValueError):
        read_heldout(p, H.TABLE)


def test_G11_C1_index_excludes_heldout_and_unavailable(stores):
    from tomocpt.dataManager.instance_sampler import instance_index

    idx = instance_index(stores, TRAIN)
    assert set(np.unique(idx[:, 2])) == {0, 1, 2, 3}
    for s, p, c in idx:
        assert stores[s].meta.class_available[c] and int(stores[s].points[p, 3]) == c
    assert not any(stores[s].meta.level == 1 for s in idx[idx[:, 2] == 0, 0])


def test_G11_C2_species_uniform_is_flat():
    from scipy.stats import chisquare

    from tomocpt.dataManager.instance_sampler import class_draw_probabilities

    counts = np.array([5000, 500, 50, 5, 0])
    p = class_draw_probabilities(counts, "species_uniform", 10000, 1e9)
    assert np.allclose(p, [0.25, 0.25, 0.25, 0.25, 0])
    draws = np.bincount(np.random.default_rng(0).choice(5, 10000, p=p), minlength=5)
    assert chisquare(draws[:4]).pvalue > 1e-3


def test_G11_C2_drawn_crops_are_class_balanced(stores):
    """Count the drawn species through the crops themselves: the rarest class (5 per tomogram) must be
    inside about a quarter of the crops or more (its own draws), not 2 % of them."""
    _, crops = _draw(stores)
    has = 0
    for s, z, y, x in crops:
        q = stores[s].points
        loc = q[q[:, 3] == 3, :3] - np.array([z, y, x])
        has += bool(np.all((loc >= 0) & (loc < 64), axis=1).any())
    assert has / len(crops) > 0.24


def test_G11_C2_repeat_cap_and_sqrt():
    from tomocpt.dataManager.instance_sampler import class_draw_probabilities

    counts = np.array([5000, 500, 50, 5, 0])
    n, cap = 1000, 4
    p = class_draw_probabilities(counts, "species_uniform", n, cap)
    assert p.sum() == pytest.approx(1.0) and np.all(p * n <= counts * cap + 1e-6)
    assert p[3] * n == pytest.approx(20)
    assert p[0] == pytest.approx(p[1])  # the surplus is shared by the uncapped classes
    q = class_draw_probabilities(counts, "sqrt", n, 1e9)
    assert q[0] / q[1] == pytest.approx(10 ** 0.5) and q[4] == 0
    with pytest.raises(ValueError):
        class_draw_probabilities(counts, "nonsense", n, cap)


def test_G11_C3_crops_hold_an_instance_with_margin(stores):
    index, crops = _draw(stores, n=1500)
    for s, z, y, x in crops:
        st = stores[s]
        corner = np.array([z, y, x])
        assert np.all(corner >= 0) and np.all(corner + 64 <= np.array(st.shape))
        mine = st.points[index[index[:, 0] == s, 1]]
        loc = mine[:, :3] - corner
        m = np.minimum(mine[:, 4] / 2, 16)[:, None]
        # the margin may be smaller only where the volume ends
        lo = np.minimum(m, mine[:, :3])
        hi = np.minimum(m, np.array(st.shape) - 1 - mine[:, :3])
        ok = np.all((loc >= lo - 1e-3) & (loc <= 63 - hi + 1e-3), axis=1)
        assert ok.any()


def test_G11_C4_pairs_hold_the_same_instance(stores):
    _, crops = _draw(stores, n=2000, paired_p=1.0)
    assert len(crops) == 2000
    cross = moved = 0
    for a, b in zip(crops[::2], crops[1::2]):
        sa, sb = stores[a[0]], stores[b[0]]
        assert sa.meta.tomo_name == sb.meta.tomo_name
        def inside(st, c):
            loc = st.points[:, :3] - c[1:]
            return np.all((loc >= 0) & (loc <= 63), axis=1) & TRAIN[st.points[:, 3].astype(int)]
        both = inside(sa, a) & inside(sb, b)  # same objects in the same order at both levels
        assert both.any()
        pa, pb = (st.points[both, :3] * st.meta.apix_work for st in (sa, sb))
        assert np.abs(pa - pb).max() < 0.5 * 12.5
        cross += a[0] != b[0]
        moved += tuple(a) != tuple(b)
    assert cross > 200 and moved > 950


def test_G11_C5_deterministic(stores):
    a = _draw(stores, n=300, paired_p=0.5)[1]
    assert np.array_equal(a, _draw(stores, n=300, paired_p=0.5)[1])
    assert not np.array_equal(a, _draw(stores, n=300, paired_p=0.5, epoch=1)[1])
    r0 = _draw(stores, n=300, paired_p=0.5, world_size=2, rank=0)[1]
    r1 = _draw(stores, n=300, paired_p=0.5, world_size=2, rank=1)[1]
    assert len(r0) == len(r1) == 150 and not np.array_equal(r0, r1)


def test_G11_C9_embedding_data(tmp_path):
    import torch

    from tomocpt.dataManager.instance_sampler import EmbeddingData
    from tomocpt.dataManager.metadata import write_chunk_layout
    from tomocpt.defaultConfigs.embedding_config import EmbeddingPretrainConfig
    from tomocpt.defaultConfigs.otf_config import OnTheFlyConfig
    from tomocpt.labels.multiclass import ClassSpec, class_table_to_json

    H.write_stores(tmp_path / "train", 2, seed=0)
    H.write_stores(tmp_path / "val", 1, seed=5)
    table = [ClassSpec(r.number, r.name, r.diameter_ang, r.kind) for r in H.TABLE]
    write_chunk_layout(tmp_path, {"pipeline_version": 2, "storage": "tomogram", "chunk_size": 64, "chunk_stride": 32,
                                  "class_table": class_table_to_json(table)})
    (tmp_path / "h.json").write_text(json.dumps({"heldout": [H.HELDOUT + 1]}))
    data = EmbeddingData(str(tmp_path), batch_size=4, workers_for_data=0,
                         embedding=EmbeddingPretrainConfig(heldout_species=str(tmp_path / "h.json"), val_samples=12),
                         otf=OnTheFlyConfig(samples_per_epoch=16))
    data.setup()
    assert data.heldout.tolist() == [False] * 4 + [True, False]
    train = [data.on_after_batch_transfer(b, 0) for b in data.train_dataloader()]
    assert len(train) == 4
    b = train[0]
    assert b["input_data"].shape == (4, 1, 64, 64, 64) and b["points"].shape[1] == 6 and "target_data" not in b
    v1 = [data.on_after_batch_transfer(b, 0) for b in data.val_dataloader()]
    v2 = [data.on_after_batch_transfer(b, 0) for b in data.val_dataloader()]
    assert len(v1) == 3 and all(torch.equal(x["input_data"], y["input_data"]) for x, y in zip(v1, v2))
