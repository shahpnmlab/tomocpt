"""Two-step picking of the embedding probe (``benchmarks/embed_probe.Probe.two_step``): objectness peaks find
particles, the nearest reference embedding names them."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

ep = pytest.importorskip("benchmarks.embed_probe")


def _probe(swap_test: bool):
    species = [ep.Species(1, "small", 100.0), ep.Species(2, "big", 200.0)]
    e = torch.eye(4)
    coords = {1: np.array([[10.0, 10, 10], [10, 40, 40]]), 2: np.array([[40.0, 10, 40], [40, 40, 10]])}
    runs = {n: ep.Run(n, None, coords) for n in ("ref", "cal", "test")}
    probe = ep.Probe(species, runs, [SimpleNamespace(apix_work=10.0, assigned=[0, 1])], "cpu", 0, [1], draws=2)
    probe.cache, probe.centres = {}, {"head": {}}
    for n in runs:
        m = torch.zeros(4, 32, 32, 32)
        m[2] = 1.0  # background direction
        paint = {1: [e[0], e[0]], 2: [e[1], e[0] if swap_test and n == "test" else e[1]]}
        for c, pts in coords.items():
            for p, v in zip(pts, paint[c]):
                i, j, k = (p // 2).astype(int)
                m[:, i - 2:i + 3, j - 2:j + 3, k - 2:k + 3] = v[:, None, None, None]
        # true particles score 0.9, one background peak 0.2
        xyz = np.concatenate([coords[1], coords[2], [[25.0, 25, 25]]]) + 0.5
        score = np.array([0.9, 0.9, 0.9, 0.9, 0.2], np.float32)
        probe.cache[n] = [ep.LevelMap(10.0, np.ones(3), np.zeros(3), {"head": m.half()}, (xyz, score))]
        probe.centres["head"][n] = {c: np.stack([v.numpy() for v in paint[c]]) for c in coords}
    return probe


def test_perfect_maps_pick_everything():
    out = _probe(False).two_step("head", [(["ref"], ["cal"], ["test"])], k=1)
    for c in (1, 2):
        r = out["per_species"][c]
        assert r["find_recall"] == 1 and r["name_acc"] == 1 and r["f1"] == pytest.approx(1.0)
    assert out["find"]["precision"] == 1 and out["find"]["recall"] == 1


def test_a_misnamed_particle_counts_against_naming_not_finding():
    out = _probe(True).two_step("head", [(["ref"], ["cal"], ["test"])], k=1)
    big, small = out["per_species"][2], out["per_species"][1]
    assert big["find_recall"] == 1 and big["name_acc"] == 0.5 and big["recall"] == 0.5
    assert small["name_acc"] == 1 and small["precision"] < 1  # the misnamed particle is a wrong pick for 'small'
