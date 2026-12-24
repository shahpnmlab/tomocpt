"""TODO 11h: pre-training on several datasets that share species."""
import dataclasses

import numpy as np
import pytest

from gate11 import g11_helpers as H

TRAIN = np.array([True, True, True, True, False, False])


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    return H.write_stores(tmp_path_factory.mktemp("stores"), n_tomos=3)


def _second_dataset(stores, classes):
    """The last tomogram becomes dataset 1, where only ``classes`` are available."""
    last = stores[-1].meta.tomo_name
    out = []
    for st in stores:
        if st.meta.tomo_name == last:
            available = [bool(a) and c in classes for c, a in enumerate(st.meta.class_available)]
            st = dataclasses.replace(st, meta=dataclasses.replace(st.meta, dataset_id=1, class_available=available))
        out.append(st)
    return out


def _share(stores, max_repeats=float("inf"), n=4000):
    """Share of crops on dataset 1 when only class 1 is drawn."""
    from tomocpt.dataManager.instance_sampler import draw_instance_crops, instance_index

    probs = np.array([0, 1.0, 0, 0, 0, 0])
    crops = draw_instance_crops(stores, instance_index(stores, TRAIN), probs, n, 0.0, seed=1, max_repeats=max_repeats)
    return np.mean([stores[s].meta.dataset_id == 1 for s in crops[:, 0]])


def test_G11_H1_shared_species_is_balanced_over_datasets(stores):
    # one of three tomograms: a third of the instances, but half of the draws
    assert abs(_share(_second_dataset(stores, {1})) - 0.5) < 0.04


def test_G11_H2_repeat_cap_limits_the_small_dataset(stores):
    joint = _second_dataset(stores, {1})
    small = sum(int((np.round(s.points[:, 3]) == 1).sum()) for s in joint if s.meta.dataset_id == 1)
    n = 20 * small  # with 8 repeats the small dataset fills 0.4 of the draws, the other one can hold the rest
    assert abs(_share(joint, max_repeats=8.0, n=n) - 0.4) < 0.04


def test_G11_H3_one_dataset_draws_as_before(stores):
    from tomocpt.dataManager.instance_sampler import draw_instance_crops, instance_index

    index, probs = instance_index(stores, TRAIN), TRAIN / TRAIN.sum()
    a = draw_instance_crops(stores, index, probs, 500, 0.5, seed=3)
    assert np.array_equal(a, draw_instance_crops(stores, index, probs, 500, 0.5, seed=3, max_repeats=8.0))
    # datasets that share no species do not change the draw either
    split = _second_dataset(stores, set())
    index2 = instance_index(split, TRAIN)
    b = draw_instance_crops(split, index2, probs, 500, 0.5, seed=3)
    assert len(b) == 500 and all(split[s].meta.dataset_id == 0 for s in b[:, 0])


@pytest.mark.parametrize("n,sizes", [(7, (4, 2, 1)), (4, (2, 1, 1)), (3, (1, 1, 1))])
def test_G11_H4_czii_rotations(tmp_path, monkeypatch, n, sizes):
    from types import SimpleNamespace

    from benchmarks import embed_probe

    names = [f"T{i}" for i in range(n)]
    for t in names:
        (tmp_path / f"{t}.mrc").touch()
    monkeypatch.setattr(embed_probe, "read_coords", lambda *a: {t: {} for t in names})
    args = SimpleNamespace(dataset="czii", star=None, tomo_dir=tmp_path)
    splits = embed_probe.load_dataset(args)[3]
    assert len(splits) == n
    for ref, cal, test in splits:
        assert (len(ref), len(cal), len(test)) == sizes
        assert sorted(ref + cal + test) == names
